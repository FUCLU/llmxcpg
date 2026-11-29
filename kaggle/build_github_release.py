"""Create a minimal GitHub handoff from the already-built Kaggle release."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
READY = "kaggle/READY_TO_UPLOAD/"
SOURCES = {
    "README.md": "kaggle/GITHUB_README.md",
    "LICENSE": "LICENSE",
    "cli.py": "cli.py",
    "reproduction/artifact_io.py": "reproduction/artifact_io.py",
    "reproduction/kaggle_pull.py": "reproduction/kaggle_pull.py",
    "reproduction/result_report.py": "reproduction/result_report.py",
    "kaggle/requirements-local.txt": "kaggle/requirements-local.txt",
    READY + "llmxcpg_full_pipeline.ipynb": READY + "llmxcpg_full_pipeline.ipynb",
    READY + "llmxcpg_full_pipeline_bundle.zip": READY + "llmxcpg_full_pipeline_bundle.zip",
    READY + "START_HERE.md": "kaggle/START_HERE.md",
}
GENERATED = {
    "reproduction/__init__.py": b'"""Local Kaggle output download helpers."""\n',
    ".gitignore": (".venv/\nvenv/\n__pycache__/\n*.py[cod]\nresults/\n.env\n.env.*\n"
                   ".kaggle/\nkaggle.json\naccess_token\noauth_access_token.json\n").encode(),
}


def verify_ready(root=ROOT):
    root = Path(root)
    notebook = json.loads((root / READY / "llmxcpg_full_pipeline.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            if cell.get("outputs") or cell.get("execution_count") is not None:
                raise ValueError("Notebook upload must not contain saved execution outputs.")
            compile("".join(cell["source"]), "github-notebook-cell", "exec")
    with zipfile.ZipFile(root / READY / "llmxcpg_full_pipeline_bundle.zip") as archive:
        manifest = json.loads(archive.read("bundle_manifest.json"))
        if manifest.get("release") != "full-test-v7" or manifest.get("scope") != "full_pipeline_test_ready":
            raise ValueError("Expected the full-test-v7 Input bundle.")
        files = manifest["files"]
        identity = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if identity != manifest["bundle_id"] or set(archive.namelist()) != set(files) | {"bundle_manifest.json"}:
            raise ValueError("Invalid Input inventory.")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate Input ZIP members.")
        for name, expected in files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f"Input checksum mismatch: {name}")
        sources = json.loads(archive.read("test_source_manifest.json"))["datasets"]
        counts = {name: value["mapped_test_source_programs"] for name, value in sources.items()}
        if counts != {"sven": 41, "reposvul": 120, "formai": 96, "primevul": 12}:
            raise ValueError("Input does not contain all 269 expected source records.")
    return manifest["bundle_id"]


def build(output_dir, zip_path, root=ROOT):
    root, output_dir, zip_path = Path(root), Path(output_dir), Path(zip_path)
    bundle_id = verify_ready(root)
    files = {target: (root / source).read_bytes() for target, source in SOURCES.items()}
    files.update(GENERATED)
    extras = {p.relative_to(output_dir).as_posix() for p in output_dir.rglob("*") if p.is_file()} - set(files)
    if extras:
        raise ValueError(f"Output has extra files; use a new --output-dir: {sorted(extras)}")
    for name, raw in sorted(files.items()):
        target = output_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(output_dir / name, name)
    print(f"GitHub handoff: {output_dir.resolve()}")
    print(f"Files: {len(files)}; Input bundle: {bundle_id[:12]}")
    print(f"ZIP: {zip_path.resolve()} ({zip_path.stat().st_size:,} bytes)")
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "GITHUB_UPLOAD")
    parser.add_argument("--zip-path", type=Path, default=ROOT / "llmxcpg_github_upload.zip")
    args = parser.parse_args(argv)
    build(args.output_dir, args.zip_path)


if __name__ == "__main__":
    main()
