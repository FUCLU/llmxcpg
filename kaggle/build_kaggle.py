"""Build the optional D-only release; full pipeline is in READY_TO_UPLOAD."""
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
from inference.bundle_io import BUNDLE_NAME, RELEASE, inventory_id
from reproduction.evaluation_data import TEST_DATASETS, inventory


def build_notebook():
    script = HERE / "llmxcpg_inference.py"
    parts = re.split(r"^# %%\s*(.*?)\r?\n", script.read_text(encoding="utf-8"), flags=re.M)
    cells = []
    for index in range(1, len(parts), 2):
        tag, source = parts[index], parts[index + 1].strip() + "\n"
        if tag == "prepare":
            source = (ROOT / "inference/bundle_io.py").read_text(encoding="utf-8") + "\n" + source
        kind = "markdown" if tag == "[markdown]" else "code"
        if kind == "markdown":
            source = "\n".join(line[2:] if line.startswith("# ") else "" if line == "#" else line for line in source.splitlines()) + "\n"
        else:
            compile(source, f"{script.name}:{tag}", "exec")
        cell = {"cell_type": kind, "id": f"inference-{len(cells):02d}", "source": source.splitlines(keepends=True), "metadata": {}}
        if kind == "code":
            cell.update(execution_count=None, outputs=[], metadata={"tags": [tag]})
        cells.append(cell)
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


def main(output_dir=None):
    output_dir = Path(output_dir) if output_dir is not None else HERE / "D_ONLY"
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / name for name in (
        "inference/evaluate.py", "inference/bundle_io.py", "inference/requirements.txt",
        "reproduction/__init__.py", "reproduction/evaluation_data.py", "reproduction/pipeline.py",
        "reproduction/runtime_models.py", "reproduction/session.py", "reproduction/artifact_io.py",
        "prompts/detect_system_prompt.txt", "LICENSE")]
    paths += [ROOT / "data" / spec["file"] for spec in TEST_DATASETS.values()]
    files = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in paths}
    files["inference/__init__.py"] = b'"""Published-checkpoint evaluation."""\n'
    files["test_dataset_inventory.json"] = json.dumps(inventory(ROOT / "data"), ensure_ascii=False, indent=2).encode()
    manifest = {"release": RELEASE, "scope": "prepared_test_D_inference",
                "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in sorted(files.items())}}
    manifest["bundle_id"] = inventory_id(manifest["files"])
    with zipfile.ZipFile(output_dir / BUNDLE_NAME, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, raw in sorted({**files, "inference_manifest.json": json.dumps(manifest, indent=2).encode()}.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 17, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, raw)
    notebook = build_notebook()
    (output_dir / "llmxcpg_inference.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(HERE / "D_ONLY.md", output_dir / "START_HERE.md")
    print("Ready:", output_dir)
    print("Bundle:", manifest["bundle_id"][:12], "| inference only; no model/training files")
    for dataset, spec in TEST_DATASETS.items():
        print(dataset, len(json.loads(files["data/" + spec["file"]])), "test rows")
    return manifest


if __name__ == "__main__":
    main()
