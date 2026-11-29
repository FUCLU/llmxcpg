"""Standard-library validation for the single Kaggle D-inference release."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

RELEASE = "d-inference-v1"
BUNDLE_NAME = "llmxcpg_inference_bundle.zip"


def inventory_id(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def safe_target(root, name):
    relative = PurePosixPath(name)
    root = Path(root).resolve()
    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe bundle path: {name}")
    destination = (root / name).resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError(f"Unsafe bundle destination: {name}")
    return destination


def unpack_bundle(input_root, code_dir):
    input_root, code_dir = Path(input_root), Path(code_dir)
    candidates = []
    archives = [input_root] if input_root.is_file() and input_root.name == BUNDLE_NAME else sorted(input_root.rglob(BUNDLE_NAME))
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            candidates.append((path, json.loads(archive.read("inference_manifest.json")), True))
    for path in sorted(input_root.rglob("inference_manifest.json")):
        candidates.append((path.parent, json.loads(path.read_text(encoding="utf-8")), False))
    candidates = [item for item in candidates if item[1].get("release") == RELEASE]
    if not candidates:
        raise FileNotFoundError(f"Add Input the {BUNDLE_NAME} from kaggle/D_ONLY, then rerun this cell.")
    if len({item[1]["bundle_id"] for item in candidates}) != 1:
        raise ValueError("Multiple different inference bundles attached. Keep one intended Input version.")
    path, manifest, zipped = candidates[0]
    if manifest.get("scope") != "prepared_test_D_inference" or manifest["bundle_id"] != inventory_id(manifest["files"]):
        raise ValueError("Invalid inference manifest.")
    files = {}
    archive = zipfile.ZipFile(path) if zipped else None
    try:
        for name, expected in manifest["files"].items():
            safe_target(code_dir, name)
            raw = archive.read(name) if archive else safe_target(path, name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Bundle checksum mismatch: {name}")
            files[name] = raw
    finally:
        if archive:
            archive.close()
    for name, raw in files.items():
        target = safe_target(code_dir, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return manifest


def restore_saved_run(source, destination):
    """Restore a full result export before --stage prepare; never merge different rows."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    elif source.is_dir():
        files = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    else:
        raise FileNotFoundError(f"Saved result export not found: {source}")
    if "run_config.json" not in files or "identity" not in json.loads(files["run_config.json"]):
        raise ValueError("RESUME_FROM must be a full export from this D-inference runner, including run_config.json and samples/.")
    for name, raw in files.items():
        target = safe_target(destination, name)
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"Restore would overwrite a different existing artifact: {target}")
    for name, raw in files.items():
        if name == "run.lock" or name.endswith(".tmp"):
            continue
        target = safe_target(destination, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
