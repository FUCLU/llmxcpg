"""Build a ready-to-upload notebook and TEST-source bundle, without network/model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from reproduction.bundle_io import RELEASE, SCOPE, file_inventory_id
from reproduction.evaluation_data import TEST_DATASETS, inventory
from reproduction.prepare_test_sources import prepare, prepare_embedded, reference_code_lines

FULL_TEST_DATASETS = ("sven", "reposvul", "formai", "primevul")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")


def collect_test_sources(source_zip, metadata_path):
    """Copy exact upstream bytes only for sources named in the prepared TEST sets."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    source_zip = Path(source_zip)
    if hashlib.sha256(source_zip.read_bytes()).hexdigest() != metadata["sha256"]:
        raise ValueError("Original-source archive checksum differs from its pinned provenance.")
    if metadata["repo_id"] != "QCRI/LLMxCPG-Code" or len(metadata["revision"]) != 40:
        raise ValueError("Expected pinned QCRI/LLMxCPG-Code provenance.")
    files = {}
    provenance = {"release": RELEASE, "upstream": metadata, "datasets": {}}
    with zipfile.ZipFile(source_zip) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt original-source ZIP member: {bad}")
        for name in FULL_TEST_DATASETS:
            spec = TEST_DATASETS[name]
            reference_raw = (ROOT / "data" / spec["file"]).read_bytes()
            reference = json.loads(reference_raw)
            entry = {"reference_file": spec["file"], "reference_sha256": hashlib.sha256(reference_raw).hexdigest(),
                     "prepared_test_records": len(reference), "threshold": spec["threshold"]}
            try:
                sources = (prepare_embedded(reference, dataset=name) if name == "reposvul"
                           else prepare(reference, source_zip, dataset=name))
            except ValueError as error:
                if name in ("primevul", "formai", "sven", "reposvul"):
                    raise
                entry.update(full_pipeline_ready=False, mapped_test_source_programs=0, reason=str(error), sources=[])
            else:
                entries = []
                for row in sources:
                    for index in row["reference_row_indices"]:
                        if any(line not in row["code"] for line in reference_code_lines(reference[index])):
                            raise ValueError(f"{name} test slice {index} does not match {row['file_name']}.")
                    bundle_path = f"data/test_sources/{name}/{row['file_name']}"
                    files[bundle_path] = (row["code"].encode("utf-8") if name == "reposvul"
                                          else archive.read(row["source_location"]))
                    entries.append({"file_name": row["file_name"], "bundle_path": bundle_path,
                                    "upstream_member": row["source_location"], "sha256": row["source_sha256"],
                                    "reference_row_indices": row["reference_row_indices"], "label": row["label"],
                                    "label_conflict": row.get("label_conflict", False),
                                    "embedded_original_sha256": row.get("embedded_original_sha256")})
                entry.update(full_pipeline_ready=True, mapped_test_source_programs=len(sources), sources=entries,
                             all_reference_slice_lines_found_in_original_source=True,
                             source_origin="embedded_record_code" if name == "reposvul" else "upstream_source_archive",
                             label_conflict_sources=sum(row.get("label_conflict", False) for row in sources))
            provenance["datasets"][name] = entry
    files["test_source_manifest.json"] = json_bytes(provenance)
    return files, provenance


def build_notebook():
    script = HERE / "llmxcpg_full_pipeline.py"
    parts = re.split(r"^# %%\s*(.*?)\r?\n", script.read_text(encoding="utf-8"), flags=re.M)
    cells = []
    for index in range(1, len(parts), 2):
        tag, source = parts[index], parts[index + 1].strip() + "\n"
        if tag == "bundle":
            source = (ROOT / "reproduction/bundle_io.py").read_text(encoding="utf-8") + "\n" + source
        kind = "markdown" if tag == "[markdown]" else "code"
        if kind == "markdown":
            source = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line for line in source.splitlines()) + "\n"
        else:
            compile(source, str(script), "exec")
        cell = {"cell_type": kind, "id": f"full-{len(cells):02}", "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[], metadata={"tags": [tag]})
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    published_sources = ROOT / "data/upstream/all_source_code.zip"
    parser.add_argument("--source-zip", type=Path,
                        default=published_sources if published_sources.is_file() else ROOT / "tmp/all_source_code.zip")
    parser.add_argument("--source-metadata", type=Path,
                        help="Defaults to the selected archive's .metadata.json sidecar")
    parser.add_argument("--output-dir", type=Path, default=HERE / "READY_TO_UPLOAD")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_metadata = args.source_metadata or args.source_zip.with_suffix(".metadata.json")
    source_files, provenance = collect_test_sources(args.source_zip, source_metadata)
    runtime_files = [p for p in sorted((ROOT / "reproduction").glob("*.py")) if not p.name.startswith("test_")]
    paths = [*runtime_files, ROOT / "reproduction/requirements.txt", ROOT / "reproduction/README.md",
             ROOT / "queries/generate_and_run_queries.py", ROOT / "queries/Components/enhancer.py",
             ROOT / "queries/Components/c_parser.py", ROOT / "prompts/query_system_prompt.txt",
             ROOT / "prompts/detect_system_prompt.txt", ROOT / "LICENSE",
             *(ROOT / "data" / TEST_DATASETS[name]["file"] for name in FULL_TEST_DATASETS)]
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
    files.update(source_files)
    template = json.loads((ROOT / "data/primevul_test.json").read_text(encoding="utf-8"))[0]["instruction"]
    files["data/d_instruction.json"] = json_bytes({"instruction": template})
    test_inventory = inventory(ROOT / "data")
    test_inventory["datasets"] = {name: test_inventory["datasets"][name] for name in FULL_TEST_DATASETS}
    files["test_dataset_inventory.json"] = json_bytes(test_inventory)
    evaluation_dir = ROOT / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    (evaluation_dir / "test_manifest.json").write_bytes(files["test_dataset_inventory.json"] + b"\n")
    (evaluation_dir / "test_source_manifest.json").write_bytes(files["test_source_manifest.json"] + b"\n")
    manifest = {"release": RELEASE, "scope": SCOPE,
                "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(files.items())}}
    manifest["bundle_id"] = file_inventory_id(manifest["files"])
    bundle = args.output_dir / "llmxcpg_full_pipeline_bundle.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 18, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw)
        info = zipfile.ZipInfo("bundle_manifest.json", date_time=(2026, 11, 18, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, json_bytes(manifest))
    notebook = build_notebook()
    target = args.output_dir / "llmxcpg_full_pipeline.ipynb"
    target.write_bytes(json_bytes(notebook) + b"\n")
    shutil.copyfile(HERE / "START_HERE.md", args.output_dir / "START_HERE.md")
    print(f"Built {target.name}: {len(notebook['cells'])} cells")
    print(f"Built {bundle.name}: {bundle.stat().st_size:,} bytes; bundle {manifest['bundle_id'][:12]}")
    for name, entry in provenance["datasets"].items():
        print(f"  {name}: {entry['mapped_test_source_programs']} raw TEST programs / {entry['prepared_test_records']} reference slices; ready={entry['full_pipeline_ready']}")
    print("Full pipeline upload files:", args.output_dir)


if __name__ == "__main__":
    main()
