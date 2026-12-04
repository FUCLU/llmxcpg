#!/usr/bin/env python3
"""Sync local reproduction/, prompts/, queries/, and manifests into data/llmxcpg_full_pipeline_bundle.zip."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "data/llmxcpg_full_pipeline_bundle.zip"
SYNC_PREFIXES = ("reproduction/", "prompts/", "queries/")
SYNC_FILES = ("test_dataset_inventory.json", "test_source_manifest.json")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_inventory_id(files: dict[str, str]) -> str:
    return sha256_bytes(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def _is_sync_member(name: str) -> bool:
    return name in SYNC_FILES or name.startswith(SYNC_PREFIXES)


def _iter_local_sync_files() -> dict[str, bytes]:
    payload: dict[str, bytes] = {}
    for rel in SYNC_FILES:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing required manifest: {path}")
        payload[rel] = path.read_bytes()
    for folder_name in ("reproduction", "prompts", "queries"):
        folder = ROOT / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing required directory: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            payload[rel] = path.read_bytes()
    return payload


def check_bundle() -> dict:
    """Verify bundle_manifest.json checksums and confirm workspace code matches the bundle."""
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"Missing bundle ZIP: {BUNDLE_PATH}")
    local_files = _iter_local_sync_files()
    with zipfile.ZipFile(BUNDLE_PATH, "r") as zin:
        manifest = json.loads(zin.read("bundle_manifest.json"))
        if manifest.get("bundle_id") != file_inventory_id(manifest["files"]):
            raise ValueError("bundle_manifest.json has an invalid bundle_id")
        for name, expected in manifest["files"].items():
            if sha256_bytes(zin.read(name)) != expected:
                raise ValueError(f"Checksum mismatch inside ZIP: {name}")
        bundle_sync = {name: sha256_bytes(zin.read(name)) for name in manifest["files"] if _is_sync_member(name)}
    local_hashes = {name: sha256_bytes(raw) for name, raw in local_files.items()}
    in_sync = bundle_sync == local_hashes
    return {
        "bundle_path": str(BUNDLE_PATH),
        "bundle_id": manifest["bundle_id"],
        "total_manifest_files": len(manifest["files"]),
        "workspace_in_sync": in_sync,
    }


def rebuild_bundle() -> dict:
    """Rebuild data/llmxcpg_full_pipeline_bundle.zip from local code + preserved data/ files."""
    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(f"Missing base bundle ZIP: {BUNDLE_PATH}")
    local_files = _iter_local_sync_files()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        new_zip = tmp_path / "bundle.zip"
        files_manifest: dict[str, str] = {}
        with zipfile.ZipFile(BUNDLE_PATH, "r") as zin:
            old_manifest = json.loads(zin.read("bundle_manifest.json"))
            preserved = [
                name for name in sorted(zin.namelist())
                if name != "bundle_manifest.json" and not _is_sync_member(name) and not name.endswith("/")
            ]
            with zipfile.ZipFile(new_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for name in preserved:
                    raw = zin.read(name)
                    zout.writestr(name, raw)
                    files_manifest[name] = sha256_bytes(raw)
                for name in sorted(local_files):
                    raw = local_files[name]
                    zout.writestr(name, raw)
                    files_manifest[name] = sha256_bytes(raw)
                new_manifest = {
                    "release": old_manifest["release"],
                    "scope": old_manifest["scope"],
                    "files": files_manifest,
                    "bundle_id": file_inventory_id(files_manifest),
                }
                zout.writestr("bundle_manifest.json", json.dumps(new_manifest, indent=2))
        shutil.copyfile(new_zip, BUNDLE_PATH)
    return {
        "bundle_path": str(BUNDLE_PATH),
        "bundle_id": new_manifest["bundle_id"],
        "total_manifest_files": len(files_manifest),
        "workspace_in_sync": True,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify bundle and workspace sync without writing")
    args = parser.parse_args(argv)
    info = check_bundle() if args.check else rebuild_bundle()
    print(json.dumps(info, indent=2))
    return 0 if info["workspace_in_sync"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
