#!/usr/bin/env python3
"""Fetch post-May-12-2025 pure-C memory-vulnerability CVE context pairs (PKCO-26) from NVD + GitHub/Linux mirror."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import difflib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data/data_original/pkco_test.json"
METADATA_PATH = ROOT / "data/pkco26_metadata.json"

NVD_ENDPOINT = "https://services.nvd.nist.gov/rest/json/cves/2.0"
PAPER_CWES = (
    "CWE-416",
    "CWE-125",
    "CWE-787",
    "CWE-190",
    "CWE-415",
    "CWE-119",
    "CWE-120",
    "CWE-121",
    "CWE-122",
)
GITHUB_COMMIT_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/commit/([0-9a-fA-F]{7,40})(?:[/?#].*)?$"
)
KERNEL_LINUS_RE = re.compile(
    r"^https?://git\.kernel\.org/linus/([0-9a-fA-F]{7,40})(?:[/?#].*)?$"
)
KERNEL_TORVALDS_CGIT_RE = re.compile(
    r"^https?://git\.kernel\.org/pub/scm/linux/kernel/git/torvalds/linux\.git/commit/?[^#]*[?&]id=([0-9a-fA-F]{7,40})(?:[&#].*)?$"
)
KERNEL_STABLE_SHORT_RE = re.compile(
    r"^https?://git\.kernel\.org/stable/c/([0-9a-fA-F]{7,40})(?:[/?#].*)?$"
)
KERNEL_STABLE_CGIT_RE = re.compile(
    r"^https?://git\.kernel\.org/pub/scm/linux/kernel/git/stable/linux\.git/commit/?[^#]*[?&]id=([0-9a-fA-F]{7,40})(?:[&#].*)?$"
)
CPP_EXTENSIONS = (".c",)
MAX_RAW_FILE_BYTES = 400_000
MAX_SNIPPET_LINES = 250
MAX_SNIPPET_CHARS = 10_000
USER_AGENT = "llmxcpg-pkco26-fetcher/3.0"


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    """Fetch URL bytes with exponential backoff on rate limits / transient errors."""
    delay = 2.0
    for attempt in range(retries + 1):
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code in (403, 429, 500, 502, 503, 504) and attempt < retries:
                sleep_time = max(delay, 5.0 * (2 ** attempt)) if exc.code == 429 else delay
                time.sleep(sleep_time)
                delay *= 2.0
                continue
            raise
        except URLError:
            if attempt < retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def _fetch_nvd_window(
    cwe_id: str,
    start: datetime,
    end: datetime,
    results_per_page: int = 200,
    max_pages: int = 4,
) -> list[dict]:
    """Query NVD API v2.0 for a single CWE within a <=120-day publication window."""
    cves: list[dict] = []
    start_idx = 0
    page = 0
    while page < max_pages:
        params = urlencode({
            "cweId": cwe_id,
            "pubStartDate": start.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "pubEndDate": end.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "resultsPerPage": results_per_page,
            "startIndex": start_idx,
        })
        url = f"{NVD_ENDPOINT}?{params}"
        try:
            payload = json.loads(_http_get_bytes(url, timeout=30, retries=4).decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 404:
                return cves
            raise
        vulns = payload.get("vulnerabilities") or []
        cves.extend(vulns)
        total = int(payload.get("totalResults") or 0)
        start_idx += len(vulns)
        page += 1
        if not vulns or start_idx >= total:
            break
        time.sleep(1.8)
    return cves


def _extract_commits(cve_obj: dict) -> list[tuple[str, str, str]]:
    """Return prioritized (owner, repo, sha) tuples from GitHub and git.kernel.org mirror URLs."""
    primary: list[tuple[str, str, str]] = []
    stable: list[tuple[str, str, str]] = []
    for ref in cve_obj.get("references") or []:
        url = (ref.get("url") or "").strip()
        if not url:
            continue
        match = GITHUB_COMMIT_RE.match(url)
        if match:
            primary.append((match.group(1), match.group(2), match.group(3)))
            continue
        match = KERNEL_LINUS_RE.match(url) or KERNEL_TORVALDS_CGIT_RE.match(url)
        if match:
            primary.append(("torvalds", "linux", match.group(1)))
            continue
        match = KERNEL_STABLE_SHORT_RE.match(url) or KERNEL_STABLE_CGIT_RE.match(url)
        if match:
            stable.append(("torvalds", "linux", match.group(1)))

    # Mainline Linux commit is typically listed last after stable backports on NVD.
    ordered = primary + list(reversed(stable))
    seen: set[tuple[str, str, str]] = set()
    commits: list[tuple[str, str, str]] = []
    for owner, repo, sha in ordered:
        key = (owner.lower(), repo.lower(), sha.lower())
        if key in seen:
            continue
        seen.add(key)
        commits.append((owner, repo, sha))
        if len(commits) >= 4:
            break
    return commits


def _fetch_commit_json(owner: str, repo: str, sha: str) -> dict | None:
    """Query GitHub commit metadata via gh CLI first, then fallback to REST API."""
    endpoint = f"repos/{owner}/{repo}/commits/{sha}"
    try:
        proc = subprocess.run(
            ["gh", "api", endpoint],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    try:
        raw = _http_get_bytes(f"https://api.github.com/{endpoint}", timeout=25, retries=1)
        return json.loads(raw.decode("utf-8"))
    except (HTTPError, URLError, ValueError):
        return None


def _iter_c_files(files: list[dict]) -> list[dict]:
    """Return modified pure-.c files from a commit sorted by smallest diff first."""
    candidates = []
    for f in files or []:
        if f.get("status") != "modified":
            continue
        filename = f.get("filename") or ""
        lower = filename.lower()
        if not lower.endswith(CPP_EXTENSIONS):
            continue
        if any(part in lower for part in ("test/", "tests/", "fuzz", "benchmark")):
            continue
        changes = int(f.get("changes") or 999999)
        candidates.append((changes, f))
    candidates.sort(key=lambda item: item[0])
    return [item[1] for item in candidates]


def _fetch_raw_github_file(owner: str, repo: str, ref: str, file_path: str) -> str | None:
    """Download raw source file from GitHub at a given commit SHA."""
    encoded_path = "/".join(quote(part, safe="") for part in file_path.split("/"))
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{encoded_path}"
    try:
        raw = _http_get_bytes(url, timeout=25, retries=2)
        if len(raw) > MAX_RAW_FILE_BYTES:
            return None
        return raw.decode("utf-8")
    except (HTTPError, URLError, UnicodeDecodeError):
        return None


def _strip_c_comments(code: str) -> str:
    """Replace C comments with spaces while preserving line structure and string/char literals."""
    out: list[str] = []
    n = len(code)
    i = 0
    state = "code"
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if state == "code":
            if ch == "/" and nxt == "/":
                out.append("  ")
                i += 2
                state = "line_comment"
            elif ch == "/" and nxt == "*":
                out.append("  ")
                i += 2
                state = "block_comment"
            elif ch == '"':
                out.append(ch)
                i += 1
                state = "string"
            elif ch == "'":
                out.append(ch)
                i += 1
                state = "char"
            else:
                out.append(ch)
                i += 1
        elif state == "line_comment":
            if ch == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                out.append("  ")
                i += 2
                state = "code"
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        elif state == "string":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
            else:
                if ch == '"':
                    state = "code"
                i += 1
        elif state == "char":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
            else:
                if ch == "'":
                    state = "code"
                i += 1
    return "".join(out)


def _extract_func_header_info(header: str) -> str | None:
    """Return function name if the text immediately preceding '{' is a C function signature."""
    compact = re.sub(r"\s+", " ", header).strip()
    if not compact or compact.startswith("#"):
        return None
    if re.match(r"^(?:typedef|extern\s+\"C\"|struct|union|enum)\b", compact) and "(" not in compact:
        return None
    if re.search(r"\b(?:if|for|while|switch|else|do)\b", compact) and not compact.endswith(")"):
        return None
    # Strip trailing attributes / qualifiers after parameter list closing paren
    pos = compact.rfind(")")
    if pos == -1:
        return None
    tail = compact[pos + 1:].strip()
    if tail and not re.match(r"^(?:__attribute__\s*\(.*\)|const|noexcept|UNUSED|[A-Z_][A-Z0-9_]*)$", tail):
        return None
    # Find matching '(' for the parameter list ')'
    depth = 0
    open_pos = -1
    for j in range(pos, -1, -1):
        if compact[j] == ")":
            depth += 1
        elif compact[j] == "(":
            depth -= 1
            if depth == 0:
                open_pos = j
                break
    if open_pos <= 0:
        return None
    before_paren = compact[:open_pos].rstrip()
    # Reject assignments/initializers such as `int (*fp)(int) = ...` or `struct s x = {`
    if "=" in before_paren:
        return None
    name_match = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", before_paren)
    if not name_match:
        return None
    func_name = name_match.group(1)
    if func_name in ("if", "for", "while", "switch", "sizeof", "typeof", "return", "else", "do"):
        return None
    prefix = before_paren[:name_match.start()].strip()
    # Function definitions normally have a return type / qualifier or macro prefix before the name
    if not prefix and not re.match(r"^[A-Z_][A-Z0-9_]*$", func_name):
        return None
    return func_name


def _find_c_functions(code: str) -> list[tuple[int, int, str]]:
    """Locate top-level C function definitions as (start_line, end_line, func_name) 0-based inclusive."""
    stripped = _strip_c_comments(code)
    lines = stripped.splitlines()
    functions: list[tuple[int, int, str]] = []

    depth = 0
    in_string = False
    in_char = False
    in_preproc = False
    cand_start_line: int | None = None
    cand_name: str | None = None
    header_anchor_line = 0

    for line_idx, line in enumerate(lines):
        if not in_preproc and line.lstrip().startswith("#"):
            in_preproc = True
        if in_preproc:
            if not line.rstrip().endswith("\\"):
                in_preproc = False
                if depth == 0:
                    header_anchor_line = line_idx + 1
            continue

        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if in_string:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_string = False
                i += 1
                continue
            if in_char:
                if ch == "\\":
                    i += 2
                    continue
                if ch == "'":
                    in_char = False
                i += 1
                continue
            if ch == '"':
                in_string = True
                i += 1
                continue
            if ch == "'":
                in_char = True
                i += 1
                continue
            if ch == ";" and depth == 0:
                header_anchor_line = line_idx + 1
            elif ch == "{":
                if depth == 0:
                    sig_start = max(header_anchor_line, line_idx - 10)
                    # Trim leading blank lines in header slice
                    while sig_start < line_idx and not lines[sig_start].strip():
                        sig_start += 1
                    header_parts = lines[sig_start:line_idx] + [line[:i]]
                    header_text = "\n".join(header_parts)
                    fname = _extract_func_header_info(header_text)
                    if fname:
                        cand_start_line = sig_start
                        cand_name = fname
                    else:
                        cand_start_line = None
                        cand_name = None
                depth += 1
            elif ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0:
                        if cand_start_line is not None and cand_name is not None:
                            functions.append((cand_start_line, line_idx, cand_name))
                        cand_start_line = None
                        cand_name = None
                        header_anchor_line = line_idx + 1
            i += 1
    return functions


def _passes_size_filter(
    code: str,
    min_lines: int = 12,
    max_lines: int = MAX_SNIPPET_LINES,
    min_chars: int = 200,
    max_chars: int = MAX_SNIPPET_CHARS,
) -> bool:
    lines = len(code.splitlines())
    return min_lines <= lines <= max_lines and min_chars <= len(code) <= max_chars


def _within_limits(code: str, max_lines: int = MAX_SNIPPET_LINES, max_chars: int = MAX_SNIPPET_CHARS) -> bool:
    return len(code.splitlines()) <= max_lines and len(code) <= max_chars


def _unique_func_map(funcs: list[tuple[int, int, str]]) -> dict[str, tuple[int, int]]:
    counts: Counter[str] = Counter(name for _, _, name in funcs)
    return {name: (s, e) for s, e, name in funcs if counts[name] == 1}


def extract_modified_c_context(pre_code: str, post_code: str) -> tuple[str, str, str, list[str]] | None:
    """Extract the smallest modified C function plus direct same-file caller/callee context."""
    pre_lines = pre_code.splitlines()
    post_lines = post_code.splitlines()
    pre_funcs = _find_c_functions(pre_code)
    post_funcs = _find_c_functions(post_code)
    if not pre_funcs or not post_funcs:
        return None

    pre_unique = _unique_func_map(pre_funcs)
    post_unique = _unique_func_map(post_funcs)

    matcher = difflib.SequenceMatcher(None, pre_lines, post_lines)
    changed_pre: set[int] = set()
    changed_post: set[int] = set()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed_pre.update(range(i1, max(i2, i1 + 1)))
        changed_post.update(range(j1, max(j2, j1 + 1)))

    candidates: list[tuple[int, str]] = []
    for name, (ps, pe) in pre_unique.items():
        if name not in post_unique:
            continue
        qs, qe = post_unique[name]
        if not any(ps <= ln <= pe for ln in changed_pre):
            continue
        if not any(qs <= ln <= qe for ln in changed_post):
            continue
        pre_fn = "\n".join(pre_lines[ps:pe + 1]) + "\n"
        post_fn = "\n".join(post_lines[qs:qe + 1]) + "\n"
        if _strip_c_comments(pre_fn).strip() == _strip_c_comments(post_fn).strip():
            continue
        pre_len = pe - ps + 1
        post_len = qe - qs + 1
        if not (10 <= pre_len <= 220 and 10 <= post_len <= 220):
            continue
        if len(pre_fn) > MAX_SNIPPET_CHARS or len(post_fn) > MAX_SNIPPET_CHARS:
            continue
        candidates.append((pre_len + post_len, name))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])

    common_names = [name for name in pre_unique if name in post_unique]
    stripped_cache: dict[str, tuple[str, str, int, int]] = {}
    for name in common_names:
        ps, pe = pre_unique[name]
        qs, qe = post_unique[name]
        pre_text = "\n".join(pre_lines[ps:pe + 1])
        post_text = "\n".join(post_lines[qs:qe + 1])
        stripped_cache[name] = (
            _strip_c_comments(pre_text),
            _strip_c_comments(post_text),
            pe - ps + 1,
            qe - qs + 1,
        )

    def _assemble(selected_names: list[str]) -> tuple[str, str, list[str]]:
        pre_ordered = sorted(selected_names, key=lambda n: pre_unique[n][0])
        post_ordered = sorted(selected_names, key=lambda n: post_unique[n][0])
        pre_joined = "\n\n".join("\n".join(pre_lines[pre_unique[n][0]:pre_unique[n][1] + 1]) for n in pre_ordered) + "\n"
        post_joined = "\n\n".join("\n".join(post_lines[post_unique[n][0]:post_unique[n][1] + 1]) for n in post_ordered) + "\n"
        return pre_joined, post_joined, pre_ordered

    for _, target_name in candidates:
        target_pre_stripped, target_post_stripped, _, _ = stripped_cache[target_name]
        target_call_re = re.compile(rf"\b{re.escape(target_name)}\s*\(")

        callers: list[tuple[int, int, str]] = []
        for other in common_names:
            if other == target_name:
                continue
            o_pre_s, o_post_s, o_pre_l, o_post_l = stripped_cache[other]
            if o_pre_l > 140 or o_post_l > 140:
                continue
            if target_call_re.search(o_pre_s) or target_call_re.search(o_post_s):
                callers.append((max(o_pre_l, o_post_l), pre_unique[other][0], other))
        callers.sort()

        caller_set = {item[2] for item in callers}
        callees: list[tuple[int, int, str]] = []
        for other in common_names:
            if other == target_name or other in caller_set:
                continue
            _, _, o_pre_l, o_post_l = stripped_cache[other]
            if o_pre_l > 120 or o_post_l > 120:
                continue
            callee_re = re.compile(rf"\b{re.escape(other)}\s*\(")
            if callee_re.search(target_pre_stripped) or callee_re.search(target_post_stripped):
                callees.append((max(o_pre_l, o_post_l), pre_unique[other][0], other))
        callees.sort()

        # Prioritize 1 direct caller, then 1 direct callee, then 2nd caller, then 2nd callee.
        prioritized_helpers: list[str] = []
        if callers:
            prioritized_helpers.append(callers[0][2])
        if callees:
            prioritized_helpers.append(callees[0][2])
        if len(callers) > 1:
            prioritized_helpers.append(callers[1][2])
        if len(callees) > 1:
            prioritized_helpers.append(callees[1][2])

        selected = [target_name]
        helpers_added = 0
        for helper in prioritized_helpers:
            if helpers_added >= 2:
                break
            trial_pre, trial_post, _ = _assemble(selected + [helper])
            if _within_limits(trial_pre) and _within_limits(trial_post):
                selected.append(helper)
                helpers_added += 1

        final_pre, final_post, ordered_names = _assemble(selected)
        if _passes_size_filter(final_pre) and _passes_size_filter(final_post):
            return final_pre, final_post, target_name, ordered_names

    return None


def extract_modified_c_function(pre_code: str, post_code: str) -> tuple[str, str, str] | None:
    """Backward-compatible wrapper returning (pre_snippet, post_snippet, target_func_name)."""
    res = extract_modified_c_context(pre_code, post_code)
    if res is None:
        return None
    return res[0], res[1], res[2]


def _build_windows(start_date: datetime, end_date: datetime) -> list[tuple[datetime, datetime]]:
    """Split date range into <=119-day windows accepted by NVD API v2.0."""
    windows: list[tuple[datetime, datetime]] = []
    cur = start_date
    step = timedelta(days=119)
    while cur < end_date:
        nxt = min(cur + step, end_date)
        windows.append((cur, nxt))
        cur = nxt + timedelta(seconds=1)
    return windows


def collect_pkco26(
    target_pairs: int = 40,
    per_cwe_cap: int = 15,
    max_linux_pairs: int = 22,
    max_other_project_pairs: int = 3,
) -> tuple[list[dict], dict]:
    """Collect balanced pre-patch/post-patch C CVE context pairs published after 2025-05-12."""
    start_date = datetime(2025, 5, 13, 0, 0, 0, tzinfo=timezone.utc)
    end_date = min(datetime.now(timezone.utc), datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc))
    windows = _build_windows(start_date, end_date)
    candidates_by_cwe: dict[str, list[dict]] = {cwe: [] for cwe in PAPER_CWES}
    seen_cves: set[str] = set()
    total_nvd_cves = 0
    total_with_commits = 0
    total_linux_candidates = 0

    print(f"Querying NVD API v2.0 across {len(windows)} windows ({start_date.date()} -> {end_date.date()})...", flush=True)
    for cwe in PAPER_CWES:
        for w_start, w_end in windows:
            if len(candidates_by_cwe[cwe]) >= 90:
                break
            try:
                vulns = _fetch_nvd_window(cwe, w_start, w_end)
            except Exception as exc:
                print(f"  [warn] NVD {cwe} {w_start.date()}..{w_end.date()} failed: {exc}", flush=True)
                time.sleep(2.0)
                continue
            total_nvd_cves += len(vulns)
            for item in vulns:
                cve = item.get("cve") or {}
                cve_id = cve.get("id") or ""
                if not cve_id or cve_id in seen_cves:
                    continue
                commits = _extract_commits(cve)
                if not commits:
                    continue
                seen_cves.add(cve_id)
                total_with_commits += 1
                is_linux = any(o.lower() == "torvalds" and r.lower() == "linux" for o, r, _ in commits)
                if is_linux:
                    total_linux_candidates += 1
                candidates_by_cwe[cwe].append({
                    "cve_id": cve_id,
                    "cwe": cwe,
                    "published": cve.get("published", ""),
                    "commits": commits,
                    "is_linux": is_linux,
                })
            time.sleep(1.8)
        linux_cnt = sum(1 for c in candidates_by_cwe[cwe] if c["is_linux"])
        print(
            f"  NVD {cwe}: {len(candidates_by_cwe[cwe])} CVEs with GitHub/kernel.org commits "
            f"(linux={linux_cnt})",
            flush=True,
        )

    # Interleave Linux and non-Linux candidates inside each CWE bucket so both get fairly sampled.
    for cwe, bucket in candidates_by_cwe.items():
        linux_items = [c for c in bucket if c["is_linux"]]
        other_items = [c for c in bucket if not c["is_linux"]]
        interleaved: list[dict] = []
        for i in range(max(len(linux_items), len(other_items))):
            if i < len(linux_items):
                interleaved.append(linux_items[i])
            if i < len(other_items):
                interleaved.append(other_items[i])
        candidates_by_cwe[cwe] = interleaved

    records: list[dict] = []
    seen_commits: set[tuple[str, str, str]] = set()
    collected_cves: set[str] = set()
    seen_hashes: set[str] = set()
    cwe_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()
    pair_details: list[dict] = []

    def _try_collect(enforce_cap: bool) -> None:
        max_len = max((len(v) for v in candidates_by_cwe.values()), default=0)
        for idx in range(max_len):
            for cwe in PAPER_CWES:
                if len(pair_details) >= target_pairs:
                    return
                if enforce_cap and cwe_counts[cwe] >= per_cwe_cap:
                    continue
                bucket = candidates_by_cwe[cwe]
                if idx >= len(bucket):
                    continue
                cand = bucket[idx]
                if cand["cve_id"] in collected_cves:
                    continue
                for owner, repo, sha in cand["commits"]:
                    project = f"{owner}/{repo}".lower()
                    if enforce_cap:
                        cap = max_linux_pairs if project == "torvalds/linux" else max_other_project_pairs
                        if project_counts[project] >= cap:
                            continue
                    commit_key = (owner.lower(), repo.lower(), sha.lower())
                    if commit_key in seen_commits:
                        continue
                    commit_data = _fetch_commit_json(owner, repo, sha)
                    if not commit_data:
                        continue
                    parents = commit_data.get("parents") or []
                    if not parents or not parents[0].get("sha"):
                        continue
                    parent_sha = parents[0]["sha"]
                    c_files = _iter_c_files(commit_data.get("files") or [])
                    if not c_files:
                        continue
                    extracted = None
                    chosen_path = None
                    file_pre_lines = 0
                    for file_entry in c_files:
                        rel_path = file_entry["filename"]
                        pre_raw = _fetch_raw_github_file(owner, repo, parent_sha, rel_path)
                        post_raw = _fetch_raw_github_file(owner, repo, sha, rel_path)
                        if not pre_raw or not post_raw or pre_raw == post_raw:
                            continue
                        extracted = extract_modified_c_context(pre_raw, post_raw)
                        if extracted is not None:
                            chosen_path = rel_path
                            file_pre_lines = len(pre_raw.splitlines())
                            break
                    if extracted is None or chosen_path is None:
                        continue
                    pre_code, post_code, func_name, context_funcs = extracted
                    pre_hash = hashlib.sha256(pre_code.encode("utf-8")).hexdigest()
                    post_hash = hashlib.sha256(post_code.encode("utf-8")).hexdigest()
                    if pre_hash in seen_hashes or post_hash in seen_hashes:
                        continue

                    seen_commits.add(commit_key)
                    collected_cves.add(cand["cve_id"])
                    seen_hashes.update((pre_hash, post_hash))
                    cwe_counts[cwe] += 1
                    project_counts[project] += 1
                    commit_url = f"https://github.com/{owner}/{repo}/commit/{sha}"
                    slug = cand["cve_id"].replace("-", "_").lower()
                    is_interp = len(context_funcs) > 1
                    common_meta = {
                        "dataset": "PKCO-26",
                        "cwe": cwe,
                        "cve": cand["cve_id"],
                        "cve_id": cand["cve_id"],
                        "function_name": func_name,
                        "context_functions": context_funcs,
                        "interprocedural": is_interp,
                        "published": cand["published"],
                        "project": project,
                        "url": commit_url,
                    }
                    records.append({
                        "input": pre_code,
                        "output": "VULNERABLE",
                        "file_name": f"pkco26_vul_{slug}.c",
                        **common_meta,
                    })
                    records.append({
                        "input": post_code,
                        "output": "BENIGN",
                        "file_name": f"pkco26_safe_{slug}.c",
                        **common_meta,
                    })
                    pair_details.append({
                        "cve": cand["cve_id"],
                        "cve_id": cand["cve_id"],
                        "cwe": cwe,
                        "published": cand["published"],
                        "project": project,
                        "file": chosen_path,
                        "function_name": func_name,
                        "context_functions": context_funcs,
                        "interprocedural": is_interp,
                        "file_pre_lines": file_pre_lines,
                        "func_pre_lines": len(pre_code.splitlines()),
                        "func_post_lines": len(post_code.splitlines()),
                        "url": commit_url,
                    })
                    ctx_tag = f"+{len(context_funcs) - 1}ctx" if is_interp else "1fn"
                    print(
                        f"  [{len(pair_details)}/{target_pairs}] {cand['cve_id']} ({cwe}) | {project} | {chosen_path}::{func_name}() "
                        f"[{ctx_tag}] ({len(pre_code.splitlines())}L -> {len(post_code.splitlines())}L, file={file_pre_lines}L)",
                        flush=True,
                    )
                    break

    _try_collect(enforce_cap=True)
    if len(pair_details) < target_pairs:
        _try_collect(enforce_cap=False)

    locs = [len(r["input"].splitlines()) for r in records]
    chars = [len(r["input"]) for r in records]
    linux_pairs = sum(1 for p in pair_details if p["project"] == "torvalds/linux")
    interprocedural_pairs = sum(1 for p in pair_details if p["interprocedural"])
    metadata = {
        "dataset": "PKCO-26",
        "scope": "post_knowledge_cutoff_after_2025_05_12",
        "target_pairs": target_pairs,
        "collected_pairs": len(pair_details),
        "total_records": len(records),
        "vulnerable_records": sum(1 for r in records if r["output"] == "VULNERABLE"),
        "benign_records": sum(1 for r in records if r["output"] == "BENIGN"),
        "linux_pairs": linux_pairs,
        "non_linux_pairs": len(pair_details) - linux_pairs,
        "interprocedural_pairs": interprocedural_pairs,
        "nvd_cves_scanned": total_nvd_cves,
        "nvd_cves_with_commits": total_with_commits,
        "nvd_linux_candidates": total_linux_candidates,
        "cwe_distribution_pairs": dict(cwe_counts),
        "project_distribution_pairs": dict(project_counts.most_common()),
        "unique_projects": len({p["project"] for p in pair_details}),
        "published_range": {
            "min": min((p["published"] for p in pair_details if p["published"]), default=None),
            "max": max((p["published"] for p in pair_details if p["published"]), default=None),
        },
        "loc_stats": {
            "min": min(locs, default=0),
            "avg": round(sum(locs) / len(locs), 2) if locs else 0,
            "max": max(locs, default=0),
        },
        "char_stats": {
            "min": min(chars, default=0),
            "avg": round(sum(chars) / len(chars), 2) if chars else 0,
            "max": max(chars, default=0),
        },
        "pairs": pair_details,
    }
    return records, metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-pairs", type=int, default=40, help="Number of CVE pairs (2 records per pair)")
    parser.add_argument("--per-cwe-cap", type=int, default=15, help="Initial cap per CWE for diversity")
    parser.add_argument("--max-linux-pairs", type=int, default=22, help="Initial cap for torvalds/linux pairs")
    parser.add_argument("--max-other-project-pairs", type=int, default=3, help="Initial cap per non-Linux repository")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()

    records, metadata = collect_pkco26(
        target_pairs=args.target_pairs,
        per_cwe_cap=args.per_cwe_cap,
        max_linux_pairs=args.max_linux_pairs,
        max_other_project_pairs=args.max_other_project_pairs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nSaved {len(records)} records ({metadata['collected_pairs']} CVE pairs: "
        f"linux={metadata['linux_pairs']}, interprocedural={metadata['interprocedural_pairs']}) to {args.output}\n"
        f"Metadata saved to {args.metadata}",
        flush=True,
    )
    return 0 if metadata["collected_pairs"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
