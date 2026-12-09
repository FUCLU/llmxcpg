"""Prepare a reproducible TEST run from data_original (full source) or data_slice (pre-sliced)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from reproduction.artifact_io import atomic_bytes, write_json
from reproduction.bundle_io import RELEASE, SCOPE, file_inventory_id
from reproduction.evaluation_data import DATA_TYPES, default_d_instruction, discover_data_catalog
from reproduction.pipeline import ROOT, artifact_dir, digest, label_number, load_sources, read_json
from reproduction.session import run_lock


def _normalize_original_code(raw_code: str) -> str:
    return re.sub(r"(?m)^(File number \d+:)[ \t]*$", r"// \1", raw_code)


def _record_metadata(rows: list[tuple[int, dict]]) -> dict:
    cwes = sorted({str(row["cwe"]) for _, row in rows if row.get("cwe") not in (None, "", "N/A")})
    first = rows[0][1]
    return {
        "cwe": ";".join(cwes) or None,
        "project": first.get("project"),
        "url": first.get("url"),
    }


def _build_original_sources(references: list[dict], dataset: str, rel_path: str) -> list[dict]:
    output = []
    for index, record in enumerate(references):
        raw_code = record.get("code") if isinstance(record.get("code"), str) else record.get("input")
        if not isinstance(raw_code, str) or not raw_code.strip():
            raise ValueError(f"Original record {index} in {rel_path} is missing source code.")
        code = _normalize_original_code(raw_code)
        name = record.get("file_name")
        if not isinstance(name, str) or not name.strip():
            name = f"{dataset}_{index}.c"
        label = label_number(record.get("output", record.get("gold", record.get("label"))))
        if label is None:
            raise ValueError(f"Missing ground-truth label for {name} in {rel_path}")
        code_sha = digest(code.encode("utf-8"))
        output.append({
            "file_name": name.strip(),
            "code": code,
            "label": label,
            "dataset": f"{dataset}_original",
            "split": "test",
            "reference_row_indices": [index],
            "source_location": f"{rel_path}[{index}]",
            "source_sha256": code_sha,
            **_record_metadata([(index, record)]),
        })
    labels = defaultdict(set)
    for row in output:
        labels[row["source_sha256"]].add(row["label"])
    for row in output:
        row["label_conflict"] = len(labels[row["source_sha256"]]) > 1
    return output


def _build_slice_sources(references: list[dict], dataset: str, rel_path: str) -> list[dict]:
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, record in enumerate(references):
        name = record.get("file_name")
        key = name.strip() if isinstance(name, str) and name.strip() else f"{dataset}_slice_{index}.c"
        groups[key].append((index, record))

    output = []
    for name, rows in groups.items():
        slice_inputs = []
        labels_set = set()
        for index, record in rows:
            raw_slice = record.get("input") if isinstance(record.get("input"), str) else record.get("code")
            if not isinstance(raw_slice, str) or not raw_slice.strip():
                raise ValueError(f"Slice record {index} in {rel_path} is missing 'input'.")
            label = label_number(record.get("output", record.get("gold", record.get("label"))))
            if label is None:
                raise ValueError(f"Missing ground-truth label for slice {index} ({name}) in {rel_path}")
            labels_set.add(label)
            slice_inputs.append(raw_slice)
        if len(labels_set) != 1:
            raise ValueError(f"Conflicting labels across slices for {name} in {rel_path}: {sorted(labels_set)}")
        combined = "\n\n".join(slice_inputs)
        code_sha = digest(combined.encode("utf-8"))
        output.append({
            "file_name": name,
            "code": combined,
            "label": next(iter(labels_set)),
            "dataset": f"{dataset}_slice",
            "split": "test",
            "pre_sliced": True,
            "slice_inputs": slice_inputs,
            "reference_row_indices": [index for index, _ in rows],
            "source_location": rel_path,
            "source_sha256": code_sha,
            **_record_metadata(rows),
        })
    labels = defaultdict(set)
    for row in output:
        labels[row["source_sha256"]].add(row["label"])
    for row in output:
        row["label_conflict"] = len(labels[row["source_sha256"]]) > 1
    return output


def prepare_run(code_dir, run_dir, dataset="primevul", limit=None, threshold_override=None, data_type="original"):
    code_dir, run_dir = Path(code_dir).resolve(), Path(run_dir).resolve()
    if data_type not in DATA_TYPES:
        raise ValueError(f"data_type must be one of {DATA_TYPES}; got {data_type!r}")
    manifest = read_json(code_dir / "bundle_manifest.json")
    if manifest.get("release") != RELEASE or manifest.get("scope") != SCOPE:
        raise ValueError(f"This run requires the complete {RELEASE} bundle.")
    if manifest["bundle_id"] != file_inventory_id(manifest["files"]):
        raise ValueError("Invalid bundle inventory.")

    catalog = discover_data_catalog(code_dir / "data")
    cat_entry = catalog.get(data_type)
    if not cat_entry or not cat_entry["exists"]:
        raise ValueError(f"No datasets found in {code_dir / 'data' / ('data_' + data_type)}.")
    if dataset not in cat_entry["datasets"]:
        raise ValueError(f"Dataset '{dataset}' not found in data_{data_type}. Available: {cat_entry['dataset_order']}")

    entry = cat_entry["datasets"][dataset]
    reference_path = code_dir / entry["rel_path"]
    reference_raw = reference_path.read_bytes()
    expected_sha = manifest["files"].get(entry["rel_path"])
    if expected_sha and digest(reference_raw) != expected_sha:
        raise ValueError(f"Dataset checksum mismatch for {entry['rel_path']}.")
    references = json.loads(reference_raw.decode("utf-8-sig"))

    sources = (
        _build_slice_sources(references, dataset, entry["rel_path"])
        if data_type == "slice"
        else _build_original_sources(references, dataset, entry["rel_path"])
    )
    instructions = {
        row["instruction"] for row in references
        if isinstance(row.get("instruction"), str) and row["instruction"].strip()
    }
    instruction_text = next(iter(sorted(instructions))) if instructions else default_d_instruction(code_dir / "data")
    instruction = {"instruction": instruction_text}

    threshold = entry["threshold"] if threshold_override is None else float(threshold_override)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1].")

    input_path = run_dir / "data" / f"{dataset}_raw_test.json"
    input_raw = json.dumps(sources, ensure_ascii=False, indent=2).encode("utf-8")
    test_manifest = {
        "scope": "full_pipeline_test_only",
        "data_type": data_type,
        "release": RELEASE,
        "bundle_id": manifest["bundle_id"],
        "dataset": dataset,
        "reference_rel_path": entry["rel_path"],
        "prepared_test_records": len(references),
        "reference_sha256": digest(reference_raw),
        "mapped_source_sha256": {row["file_name"]: row["source_sha256"] for row in sources},
        "mapped_test_source_programs": len(sources),
        "input_role": "pre-sliced inputs (Stage 3+)" if data_type == "slice" else "original test source programs (Stage 1+)",
        "evaluation_unit": "source program (max probability across slices)" if data_type == "slice" else "source program; separate from original prepared-slice counts",
        "label_conflict_sources": sum(1 for row in sources if row["label_conflict"]),
        "raw_test_sha256": digest(input_raw),
    }

    manifest_path = run_dir / "test_input_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != test_manifest:
        raise ValueError("This directory belongs to a different test input/bundle/data_type. Choose a new RUN_LABEL.")
    template_path = run_dir / "d_instruction.json"
    if template_path.exists() and read_json(template_path) != instruction:
        raise ValueError("Existing run uses a different D instruction. Choose a new RUN_LABEL.")

    write_json(input_path, sources)
    if digest(input_path.read_bytes()) != test_manifest["raw_test_sha256"]:
        raise RuntimeError("Internal raw-test serialization mismatch.")
    write_json(template_path, instruction)
    write_json(manifest_path, test_manifest)

    selected, _ = load_sources(input_path, limit)
    if data_type == "slice":
        for sample, src_record in zip(selected, sources):
            folder = artifact_dir(run_dir, sample)
            slices_file = folder / "slices.json"
            if slices_file.exists():
                continue
            slices = []
            for path_index, slice_code in enumerate(src_record["slice_inputs"]):
                slice_id = f"{sample['sample_id']}:path-{path_index}"
                atomic_bytes(folder / f"slice-{path_index}.c", slice_code.encode("utf-8"))
                slices.append({
                    "sample_id": slice_id,
                    "source_id": sample["sample_id"],
                    "path_index": path_index,
                    "input": slice_code,
                    "context_lines": [],
                    "pre_sliced": True,
                    "input_sha256": digest(slice_code.encode("utf-8")),
                    "true_label": sample["true_label"],
                })
            write_json(slices_file, {"status": "sliced", "pre_sliced": True, "slices": slices})

    info = {
        "input_path": str(input_path),
        "run_dir": str(run_dir),
        "dataset": dataset,
        "data_type": data_type,
        "threshold": threshold,
        "limit": limit,
        "selected_source_programs": len(selected),
        "prepared_test_records": len(references),
        "bundle_id": manifest["bundle_id"],
        "evaluation_unit": test_manifest["evaluation_unit"],
    }
    info_path = run_dir / "run_info.json"
    if info_path.exists() and read_json(info_path) != info:
        raise ValueError("Existing run configuration differs. Choose a new RUN_LABEL.")
    write_json(info_path, info)

    if data_type == "slice":
        sel_slices = sum(len(sources[s["row_index"]]["slice_inputs"]) for s in selected)
        print(f"TEST {dataset} [data_slice]: {len(selected)}/{len(sources)} source files ({sel_slices} pre-sliced inputs). Flow: Slice -> D -> Export", flush=True)
    else:
        print(f"TEST {dataset} [data_original]: {len(selected)}/{len(sources)} original source programs. Flow: Code -> Q -> Joern -> Path -> Slice -> D -> Export", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-dir", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="primevul")
    parser.add_argument("--data-type", choices=DATA_TYPES, default="original")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    with run_lock(args.run_dir):
        prepare_run(args.code_dir, args.run_dir, args.dataset, args.limit, args.threshold, data_type=args.data_type)


if __name__ == "__main__":
    main()
