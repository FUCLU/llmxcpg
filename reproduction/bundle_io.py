"""Validate and unpack the ready-to-upload release, using only the standard library."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

RELEASE = "full-test-v7"
SCOPE = "full_pipeline_test_ready"


def file_inventory_id(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def unpack_bundle(input_root, code_dir):
    input_root, code_dir = Path(input_root), Path(code_dir)
    candidates = []
    archives = [input_root] if input_root.is_file() and input_root.name == "llmxcpg_full_pipeline_bundle.zip" else sorted(input_root.rglob("llmxcpg_full_pipeline_bundle.zip"))
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            manifest = json.loads(archive.read("bundle_manifest.json"))
        if manifest.get("release") == RELEASE and manifest.get("scope") == SCOPE:
            candidates.append((path, manifest, True))
    for path in sorted(input_root.rglob("bundle_manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("release") == RELEASE and manifest.get("scope") == SCOPE:
            candidates.append((path.parent, manifest, False))
    if not candidates:
        raise FileNotFoundError(
            "Add Input the NEW llmxcpg_full_pipeline_bundle.zip from kaggle/READY_TO_UPLOAD. "
            f"This notebook requires {RELEASE}; an old bundle or the D-only dataset is insufficient.")
    for _, manifest, _ in candidates:
        if manifest.get("bundle_id") != file_inventory_id(manifest["files"]):
            raise ValueError("Invalid bundle inventory ID. Upload the original release ZIP again.")
    if len({manifest["bundle_id"] for _, manifest, _ in candidates}) != 1:
        raise ValueError(f"Different versions of {RELEASE} are attached. Keep only the intended new Input.")
    path, manifest, is_zip = candidates[0]
    payload = {}
    archive = zipfile.ZipFile(path) if is_zip else None
    try:
        if archive and len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("Duplicate ZIP members in Input.")
        for name, expected in manifest["files"].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe bundle path: {name}")
            destination = (code_dir / name).resolve()
            if not destination.is_relative_to(code_dir.resolve()):
                raise ValueError(f"Unsafe destination: {name}")
            raw = archive.read(name) if archive else (path / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Bundle checksum mismatch: {name}. Upload the original ZIP again.")
            payload[name] = raw
    finally:
        if archive:
            archive.close()
    # Validate every file before writing any runtime code.
    for name, raw in payload.items():
        destination = code_dir / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    (code_dir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
