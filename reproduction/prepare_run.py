"""Prepare a reproducible TEST-only full run from the bundled original test sources."""
import argparse
from pathlib import Path

from reproduction.bundle_io import RELEASE, SCOPE, file_inventory_id
from reproduction.evaluation_data import TEST_DATASETS
from reproduction.pipeline import ROOT, digest, load_sources, read_json, write_json
from reproduction.prepare_test_sources import prepare, prepare_embedded, reference_code_lines
from reproduction.session import run_lock


def prepare_run(code_dir, run_dir, dataset="primevul", limit=None, threshold_override=None):
    code_dir, run_dir = Path(code_dir).resolve(), Path(run_dir).resolve()
    manifest = read_json(code_dir / "bundle_manifest.json")
    if manifest.get("release") != RELEASE or manifest.get("scope") != SCOPE:
        raise ValueError(f"This run requires the complete {RELEASE} bundle.")
    if manifest["bundle_id"] != file_inventory_id(manifest["files"]):
        raise ValueError("Invalid bundle inventory.")
    provenance_path = code_dir / "test_source_manifest.json"
    if digest(provenance_path.read_bytes()) != manifest["files"]["test_source_manifest.json"]:
        raise ValueError("Source provenance checksum mismatch.")
    provenance = read_json(provenance_path)
    if dataset not in TEST_DATASETS:
        raise ValueError(f"Unknown test dataset: {dataset}")
    if dataset not in provenance["datasets"]:
        raise ValueError(f"{dataset} cannot run the full pipeline: no original-source mapping in this four-dataset release.")
    entry = provenance["datasets"][dataset]
    if not entry["full_pipeline_ready"]:
        raise ValueError(f"{dataset} cannot run the full pipeline: {entry['reason']}.")
    spec = TEST_DATASETS[dataset]
    reference_path = code_dir / "data" / spec["file"]
    reference_raw = reference_path.read_bytes()
    if digest(reference_raw) != entry["reference_sha256"]:
        raise ValueError("Prepared TEST reference checksum mismatch.")
    references = read_json(reference_path)
    for item in entry["sources"]:
        source_path = code_dir / item["bundle_path"]
        if digest(source_path.read_bytes()) != item["sha256"]:
            raise ValueError(f"Original test source checksum mismatch: {item['file_name']}")
    sources = (prepare_embedded(references, dataset=dataset) if entry.get("source_origin") == "embedded_record_code"
               else prepare(references, code_dir / "data/test_sources" / dataset, dataset=dataset))
    by_name = {item["file_name"]: item for item in entry["sources"]}
    for source in sources:
        proof = by_name[source["file_name"]]
        if source["reference_row_indices"] != proof["reference_row_indices"] or source["source_sha256"] != proof["sha256"]:
            raise ValueError("Test-to-source mapping differs from the published bundle provenance.")
        source["source_location"] = proof["upstream_member"]
        for index in source["reference_row_indices"]:
            if any(line not in source["code"] for line in reference_code_lines(references[index])):
                raise ValueError(f"Prepared slice {index} does not match its original test source.")
    input_path = run_dir / "data" / f"{dataset}_raw_test.json"
    instructions = {row["instruction"] for row in references}
    if len(instructions) != 1:
        raise ValueError("Per-record D instruction mapping is required for this dataset.")
    instruction = {"instruction": next(iter(instructions))}
    threshold = spec["threshold"] if threshold_override is None else float(threshold_override)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0,1].")
    # Serialize in the same stable format as write_json, without changing an existing run.
    import json
    input_raw = json.dumps(sources, ensure_ascii=False, indent=2).encode("utf-8")
    test_manifest = {
        "scope": "full_pipeline_test_only", "release": RELEASE, "bundle_id": manifest["bundle_id"],
        "dataset": dataset, "prepared_test_records": len(references),
        "reference_sha256": digest(reference_raw), "upstream": provenance["upstream"],
        "mapped_source_sha256": {row["file_name"]: row["source_sha256"] for row in sources},
        "mapped_test_source_programs": len(sources), "input_role": "original test source programs",
        "evaluation_unit": "source program; separate from original prepared-slice counts",
        "all_reference_slice_lines_found_in_original_source": True,
        "source_origin": entry.get("source_origin", "upstream_source_archive"),
        "label_conflict_sources": entry.get("label_conflict_sources", 0),
        "label_policy": "preserve supplied labels per source record; also report metrics excluding conflicting code",
        "raw_test_sha256": digest(input_raw),
    }
    manifest_path = run_dir / "test_input_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != test_manifest:
        raise ValueError("This directory belongs to a different test input/bundle. Choose a new RUN_LABEL.")
    template_path = run_dir / "d_instruction.json"
    if template_path.exists() and read_json(template_path) != instruction:
        raise ValueError("Existing run uses a different D instruction. Choose a new RUN_LABEL.")
    write_json(input_path, sources)
    if digest(input_path.read_bytes()) != test_manifest["raw_test_sha256"]:
        raise RuntimeError("Internal raw-test serialization mismatch.")
    write_json(template_path, instruction)
    write_json(manifest_path, test_manifest)
    selected, _ = load_sources(input_path, limit)
    info = {"input_path": str(input_path), "run_dir": str(run_dir), "dataset": dataset,
            "threshold": threshold, "limit": limit, "selected_source_programs": len(selected),
            "prepared_test_records": len(references), "bundle_id": manifest["bundle_id"],
            "evaluation_unit": "source program; not a prepared slice"}
    info_path = run_dir / "run_info.json"
    if info_path.exists() and read_json(info_path) != info:
        raise ValueError("Existing run configuration differs. Choose a new RUN_LABEL.")
    write_json(info_path, info)
    print(f"TEST {dataset}: {len(selected)}/{len(sources)} original source programs; {len(references)} reference slices.", flush=True)
    print("Flow: Code -> Q -> Joern -> Path -> Slice -> D -> Class", flush=True)
    print("No training; no query-generation pool. Artifacts:", run_dir, flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-dir", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="primevul")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    with run_lock(args.run_dir):
        prepare_run(args.code_dir, args.run_dir, args.dataset, args.limit, args.threshold)


if __name__ == "__main__":
    main()
