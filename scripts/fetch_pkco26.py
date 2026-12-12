#!/usr/bin/env python3
"""Fetch post-May-12-2025 C/C++ memory-vulnerability CVE pairs (PKCO-26) from NVD + GitHub."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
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
CPP_EXTENSIONS = (".c", ".cc", ".cpp", ".cxx")
USER_AGENT = "llmxcpg-pkco26-fetcher/1.0"


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    """Fetch URL bytes with exponential backoff on rate limits / transient errors."""
    delay = 2.0
    for attempt in range(retries + 1):
        req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            if exc.code in (403, 429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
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


def _fetch_nvd_window(cwe_id: str, start: datetime, end: datetime, results_per_page: int = 200) -> list[dict]:
    """Query NVD API v2.0 for a single CWE within a <=120-day publication window."""
    cves: list[dict] = []
    start_idx = 0
    while True:
        params = urlencode({
            "cweId": cwe_id,
            "pubStartDate": start.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "pubEndDate": end.strftime("%Y-%m-%dT%H:%M:%S.000"),
            "resultsPerPage": results_per_page,
            "startIndex": start_idx,
        })
        url = f"{NVD_ENDPOINT}?{params}"
        try:
            payload = json.loads(_http_get_bytes(url, timeout=30, retries=3).decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 404:
                return cves
            raise
        vulns = payload.get("vulnerabilities") or []
        cves.extend(vulns)
        total = int(payload.get("totalResults") or 0)
        start_idx += len(vulns)
        if not vulns or start_idx >= total:
            break
        time.sleep(1.2)
    return cves


def _extract_github_commits(cve_obj: dict) -> list[tuple[str, str, str]]:
    """Return unique (owner, repo, sha) tuples from CVE reference URLs."""
    seen: set[tuple[str, str, str]] = set()
    commits: list[tuple[str, str, str]] = []
    for ref in cve_obj.get("references") or []:
        url = (ref.get("url") or "").strip()
        match = GITHUB_COMMIT_RE.match(url)
        if not match:
            continue
        owner, repo, sha = match.group(1), match.group(2), match.group(3)
        key = (owner, repo, sha)
        if key not in seen:
            seen.add(key)
            commits.append(key)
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


def _pick_cpp_file(files: list[dict]) -> dict | None:
    """Select the best modified C/C++ source file from a commit, preferring .c files."""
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
        ext_rank = 0 if lower.endswith(".c") else 1
        changes = int(f.get("changes") or 999999)
        candidates.append((ext_rank, changes, f))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _fetch_raw_github_file(owner: str, repo: str, ref: str, file_path: str) -> str | None:
    """Download raw source file from GitHub at a given commit SHA."""
    encoded_path = "/".join(quote(part, safe="") for part in file_path.split("/"))
    url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{encoded_path}"
    try:
        raw = _http_get_bytes(url, timeout=25, retries=2)
        return raw.decode("utf-8")
    except (HTTPError, URLError, UnicodeDecodeError):
        return None


def _passes_size_filter(code: str, min_lines: int = 15, max_lines: int = 1800, min_chars: int = 250, max_chars: int = 55000) -> bool:
    lines = len(code.splitlines())
    return min_lines <= lines <= max_lines and min_chars <= len(code) <= max_chars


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


def collect_pkco26(target_pairs: int = 40, per_cwe_cap: int = 15) -> tuple[list[dict], dict]:
    """Collect balanced pre-patch/post-patch C/C++ CVE pairs published after 2025-05-12."""
    start_date = datetime(2025, 5, 13, 0, 0, 0, tzinfo=timezone.utc)
    end_date = min(datetime.now(timezone.utc), datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc))
    windows = _build_windows(start_date, end_date)
    # Process recent-to-older or chronological; start chronological from 2025-05-13
    candidates_by_cwe: dict[str, list[dict]] = {cwe: [] for cwe in PAPER_CWES}
    seen_cves: set[str] = set()
    total_nvd_cves = 0
    total_with_github = 0

    print(f"Querying NVD API v2.0 across {len(windows)} windows ({start_date.date()} -> {end_date.date()})...", flush=True)
    for cwe in PAPER_CWES:
        for w_start, w_end in windows:
            try:
                vulns = _fetch_nvd_window(cwe, w_start, w_end)
            except Exception as exc:
                print(f"  [warn] NVD {cwe} {w_start.date()}..{w_end.date()} failed: {exc}", flush=True)
                time.sleep(1.5)
                continue
            total_nvd_cves += len(vulns)
            for item in vulns:
                cve = item.get("cve") or {}
                cve_id = cve.get("id") or ""
                if not cve_id or cve_id in seen_cves:
                    continue
                commits = _extract_github_commits(cve)
                if not commits:
                    continue
                seen_cves.add(cve_id)
                total_with_github += 1
                candidates_by_cwe[cwe].append({
                    "cve_id": cve_id,
                    "cwe": cwe,
                    "published": cve.get("published", ""),
                    "commits": commits,
                })
            time.sleep(1.2)
        print(f"  NVD {cwe}: {len(candidates_by_cwe[cwe])} CVEs with GitHub commit links", flush=True)

    # Interleave across CWEs round-robin for diverse CWE coverage
    records: list[dict] = []
    seen_commits: set[tuple[str, str, str]] = set()
    collected_cves: set[str] = set()
    seen_hashes: set[str] = set()
    cwe_counts: Counter[str] = Counter()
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
                    if (owner, repo, sha) in seen_commits:
                        continue
                    commit_data = _fetch_commit_json(owner, repo, sha)
                    if not commit_data:
                        continue
                    parents = commit_data.get("parents") or []
                    if not parents or not parents[0].get("sha"):
                        continue
                    parent_sha = parents[0]["sha"]
                    file_entry = _pick_cpp_file(commit_data.get("files") or [])
                    if not file_entry:
                        continue
                    rel_path = file_entry["filename"]
                    ext = Path(rel_path).suffix.lower() or ".c"
                    pre_code = _fetch_raw_github_file(owner, repo, parent_sha, rel_path)
                    post_code = _fetch_raw_github_file(owner, repo, sha, rel_path)
                    if not pre_code or not post_code or pre_code == post_code:
                        continue
                    if not (_passes_size_filter(pre_code) and _passes_size_filter(post_code)):
                        continue
                    pre_hash = hashlib.sha256(pre_code.encode("utf-8")).hexdigest()
                    post_hash = hashlib.sha256(post_code.encode("utf-8")).hexdigest()
                    if pre_hash in seen_hashes or post_hash in seen_hashes:
                        continue

                    seen_commits.add((owner, repo, sha))
                    collected_cves.add(cand["cve_id"])
                    seen_hashes.update((pre_hash, post_hash))
                    cwe_counts[cwe] += 1
                    project = f"{owner}/{repo}".lower()
                    commit_url = f"https://github.com/{owner}/{repo}/commit/{sha}"
                    slug = cand["cve_id"].replace("-", "_").lower()
                    records.append({
                        "input": pre_code,
                        "output": "VULNERABLE",
                        "file_name": f"pkco26_vul_{slug}{ext}",
                        "dataset": "PKCO-26",
                        "cwe": cwe,
                        "cve_id": cand["cve_id"],
                        "published": cand["published"],
                        "project": project,
                        "url": commit_url,
                    })
                    records.append({
                        "input": post_code,
                        "output": "BENIGN",
                        "file_name": f"pkco26_safe_{slug}{ext}",
                        "dataset": "PKCO-26",
                        "cwe": cwe,
                        "cve_id": cand["cve_id"],
                        "published": cand["published"],
                        "project": project,
                        "url": commit_url,
                    })
                    pair_details.append({
                        "cve_id": cand["cve_id"],
                        "cwe": cwe,
                        "published": cand["published"],
                        "project": project,
                        "file": rel_path,
                        "pre_lines": len(pre_code.splitlines()),
                        "post_lines": len(post_code.splitlines()),
                        "url": commit_url,
                    })
                    print(
                        f"  [{len(pair_details)}/{target_pairs}] {cand['cve_id']} ({cwe}) | {project} | {rel_path} "
                        f"({len(pre_code.splitlines())}L -> {len(post_code.splitlines())}L)",
                        flush=True,
                    )
                    break

    _try_collect(enforce_cap=True)
    if len(pair_details) < target_pairs:
        _try_collect(enforce_cap=False)

    locs = [len(r["input"].splitlines()) for r in records]
    chars = [len(r["input"]) for r in records]
    metadata = {
        "dataset": "PKCO-26",
        "scope": "post_knowledge_cutoff_after_2025_05_12",
        "target_pairs": target_pairs,
        "collected_pairs": len(pair_details),
        "total_records": len(records),
        "vulnerable_records": sum(1 for r in records if r["output"] == "VULNERABLE"),
        "benign_records": sum(1 for r in records if r["output"] == "BENIGN"),
        "nvd_cves_scanned": total_nvd_cves,
        "nvd_cves_with_github_commit": total_with_github,
        "cwe_distribution_pairs": dict(cwe_counts),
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
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()

    records, metadata = collect_pkco26(target_pairs=args.target_pairs, per_cwe_cap=args.per_cwe_cap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nSaved {len(records)} records ({metadata['collected_pairs']} CVE pairs) to {args.output}\n"
        f"Metadata saved to {args.metadata}",
        flush=True,
    )
    return 0 if metadata["collected_pairs"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
