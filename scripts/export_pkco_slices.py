#!/usr/bin/env python3
"""Export Joern slice outputs from a PKCO original run into data/data_slice/pkco_test.json."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproduction.evaluation_data import default_d_instruction  # noqa: E402

DEFAULT_ORIGINAL_JSON = ROOT / "data/data_original/pkco_test.json"
DEFAULT_OUTPUT_JSON = ROOT / "data/data_slice/pkco_test.json"


def _resolve_pkco_run_dir(run_dir: Path) -> Path:
    """Resolve either <suite_run_dir> or <suite_run_dir>/pkco to the directory containing samples/."""
    run_dir = run_dir.resolve()
    if (run_dir / "samples").is_dir():
        return run_dir
    if (run_dir / "pkco" / "samples").is_dir():
        return run_dir / "pkco"
    raise FileNotFoundError(f"Could not find samples/ directory in {run_dir} or {run_dir / 'pkco'}.")


def _format_slice_input(raw_slice: str) -> str:
    stripped = raw_slice.strip("\n")
    if stripped.startswith("### Source Code:"):
        return stripped
    return f"### Source Code:\n```{stripped}\n```"


def _label_to_output(label_value) -> str:
    if label_value in (1, "1", "VULNERABLE", "YES", "Yes"):
        return "VULNERABLE"
    if label_value in (0, "0", "BENIGN", "SAFE", "NO", "No"):
        return "BENIGN"
    raise ValueError(f"Unsupported label value: {label_value!r}")


def _load_original_meta(original_json: Path) -> dict[str, dict]:
    if not original_json.is_file():
        return {}
    rows = json.loads(original_json.read_text(encoding="utf-8-sig"))
    by_file: dict[str, dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        fname = row.get("file_name")
        if isinstance(fname, str) and fname.strip():
            by_file[fname.strip()] = row
    return by_file


def _load_source_map(pkco_run_dir: Path) -> dict[str, dict]:
    """Build source_id -> source metadata map from pkco_raw_test.json."""
    raw_candidates = [
        pkco_run_dir / "data" / "pkco_raw_test.json",
        pkco_run_dir / "pkco_raw_test.json",
    ]
    raw_path = next((p for p in raw_candidates if p.is_file()), None)
    if raw_path is None:
        return {}
    records = json.loads(raw_path.read_text(encoding="utf-8-sig"))
    mapping: dict[str, dict] = {}
    for index, rec in enumerate(records):
        code = rec.get("code")
        if not isinstance(code, str):
            continue
        code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()
        source_id = f"source-{index:06d}-{code_hash[:12]}"
        mapping[source_id] = rec
    return mapping


def _merge_sample_slices(slice_list: list[dict], source_code: str | None) -> str:
    """Merge all Joern backward-slice paths of one sample into a single deduplicated snippet."""
    if isinstance(source_code, str) and source_code.strip():
        code_lines = source_code.splitlines()
        max_line = len(code_lines)
        selected_lines: set[int] = set()
        for sl in slice_list:
            for ln in sl.get("context_lines") or []:
                if isinstance(ln, int) and 1 <= ln <= max_line:
                    selected_lines.add(ln)
        if selected_lines:
            return "\n".join(code_lines[ln - 1] for ln in sorted(selected_lines)) + "\n"

    candidates = [str(sl.get("input") or "") for sl in slice_list if str(sl.get("input") or "").strip()]
    return max(candidates, key=len) if candidates else ""


def export_pkco_slices(
    run_dir: Path,
    original_json: Path = DEFAULT_ORIGINAL_JSON,
    output_path: Path = DEFAULT_OUTPUT_JSON,
    dataset_name: str = "PKCO-26",
    balance: bool = False,
    seed: int = 42,
    one_per_file: bool = True,
) -> tuple[list[dict], dict]:
    """Export Joern slices into the exact schema used by official QCRI PKCO test sets."""
    pkco_run_dir = _resolve_pkco_run_dir(run_dir)
    samples_dir = pkco_run_dir / "samples"
    source_map = _load_source_map(pkco_run_dir)
    orig_by_file = _load_original_meta(original_json)
    instruction = default_d_instruction(ROOT / "data").rstrip("\n") + "\n"

    seen_exact: set[tuple[str, str]] = set()
    seen_file_records: set[tuple[str, str, str]] = set()
    seen_inputs: set[str] = set()
    inputs_labels: dict[str, set[str]] = defaultdict(set)
    exported: list[dict] = []
    skipped_duplicates = 0
    identical_inputs_across_samples = 0

    for sample_dir in sorted(samples_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        slices_path = sample_dir / "slices.json"
        if not slices_path.is_file():
            continue
        slices_data = json.loads(slices_path.read_text(encoding="utf-8-sig"))
        if slices_data.get("status") != "sliced":
            continue
        slice_list = slices_data.get("slices") or []
        if not slice_list:
            continue

        source_id = sample_dir.name
        src_meta = source_map.get(source_id, {})
        file_name = src_meta.get("file_name") or f"{source_id}.c"
        orig_meta = orig_by_file.get(file_name, {})

        cve = orig_meta.get("cve") or orig_meta.get("cve_id") or ""
        cwe = orig_meta.get("cwe") or src_meta.get("cwe") or ""
        project = orig_meta.get("project") or src_meta.get("project") or ""

        if one_per_file:
            merged_code = _merge_sample_slices(slice_list, src_meta.get("code"))
            if not merged_code.strip():
                continue
            formatted_input = _format_slice_input(merged_code)
            output_label = _label_to_output(slice_list[0].get("true_label", src_meta.get("label")))
            inputs_labels[formatted_input].add(output_label)

            file_key = (file_name, formatted_input, output_label)
            if file_key in seen_file_records:
                skipped_duplicates += 1
                continue
            seen_file_records.add(file_key)
            if formatted_input in seen_inputs:
                identical_inputs_across_samples += 1
            seen_inputs.add(formatted_input)

            exported.append({
                "instruction": instruction,
                "input": formatted_input,
                "output": output_label,
                "cve": cve,
                "cwe": cwe,
                "dataset": dataset_name,
                "project": project,
                "file_name": file_name,
            })
        else:
            for sl in slice_list:
                raw_code = sl.get("input") or ""
                if not raw_code.strip():
                    continue
                formatted_input = _format_slice_input(raw_code)
                output_label = _label_to_output(sl.get("true_label", src_meta.get("label")))
                inputs_labels[formatted_input].add(output_label)

                dedup_key = (formatted_input, output_label)
                if dedup_key in seen_exact:
                    skipped_duplicates += 1
                    continue
                seen_exact.add(dedup_key)

                exported.append({
                    "instruction": instruction,
                    "input": formatted_input,
                    "output": output_label,
                    "cve": cve,
                    "cwe": cwe,
                    "dataset": dataset_name,
                    "project": project,
                    "file_name": file_name,
                })

    raw_counts = Counter(row["output"] for row in exported)
    conflicts = sum(1 for labels in inputs_labels.values() if len(labels) > 1)

    if balance and exported:
        rng = random.Random(seed)
        vulns = [row for row in exported if row["output"] == "VULNERABLE"]
        benigns = [row for row in exported if row["output"] == "BENIGN"]
        target = min(len(vulns), len(benigns))
        if target > 0:
            if len(vulns) > target:
                vulns = rng.sample(vulns, target)
            if len(benigns) > target:
                benigns = rng.sample(benigns, target)
            exported = vulns + benigns
            rng.shuffle(exported)

    final_counts = Counter(row["output"] for row in exported)
    line_counts = [len(row["input"].splitlines()) for row in exported]
    projects = Counter(row["project"] for row in exported if row["project"])
    cves = {row["cve"] for row in exported if row["cve"]}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(exported, ensure_ascii=False, indent=4), encoding="utf-8")

    summary = {
        "mode": "one_per_file" if one_per_file else "all_paths",
        "pkco_run_dir": str(pkco_run_dir),
        "output_path": str(output_path),
        "raw_unique_slices": sum(raw_counts.values()),
        "raw_label_counts": dict(raw_counts),
        "skipped_exact_duplicates": skipped_duplicates,
        "identical_inputs_across_samples": identical_inputs_across_samples,
        "cross_label_collisions": conflicts,
        "balanced": balance,
        "exported_slices": len(exported),
        "unique_files": len({row["file_name"] for row in exported}),
        "exported_label_counts": dict(final_counts),
        "unique_cves": len(cves),
        "unique_projects": len(projects),
        "linux_slices": projects.get("torvalds/linux", 0),
        "line_stats": {
            "min": min(line_counts, default=0),
            "avg": round(sum(line_counts) / len(line_counts), 2) if line_counts else 0,
            "max": max(line_counts, default=0),
        },
    }
    return exported, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to PKCO run directory (containing samples/ or pkco/samples/)")
    parser.add_argument("--original-json", type=Path, default=DEFAULT_ORIGINAL_JSON, help="Original PKCO dataset JSON for CVE/CWE/project metadata")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON, help="Output sliced dataset JSON path")
    parser.add_argument("--dataset-name", type=str, default="PKCO-26", help="Value for the 'dataset' field")
    parser.add_argument("--all-paths", action="store_true", help="Export every Joern path as a separate slice instead of merging 1 slice per file")
    parser.add_argument("--balance", action="store_true", help="Downsample majority class (seed=42) for exact 50/50 VULNERABLE/BENIGN balance")
    parser.add_argument("--no-balance", action="store_true", help="Keep all unique slices without downsampling (default)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    balance = bool(args.balance and not args.no_balance)
    _, summary = export_pkco_slices(
        run_dir=args.run_dir,
        original_json=args.original_json,
        output_path=args.output,
        dataset_name=args.dataset_name,
        balance=balance,
        seed=args.seed,
        one_per_file=not args.all_paths,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["exported_slices"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
