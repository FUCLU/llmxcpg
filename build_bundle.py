#!/usr/bin/env python3
"""Pack reproduction/, prompts/, queries/, data_original/, and data_slice/ into data/llmxcpg_full_pipeline_bundle.zip."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from reproduction.bundle_io import RELEASE, SCOPE
from reproduction.evaluation_data import DATA_TYPE_DIRS, discover_data_catalog

ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "data/llmxcpg_full_pipeline_bundle.zip"
SYNC_FOLDERS = ("reproduction", "prompts", "queries")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_inventory_id(files: dict[str, str]) -> str:
    return sha256_bytes(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def _iter_local_bundle_files() -> dict[str, bytes]:
    payload: dict[str, bytes] = {}
    for folder_name in SYNC_FOLDERS:
        folder = ROOT / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing required directory: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            payload[path.relative_to(ROOT).as_posix()] = path.read_bytes()

    found_data = 0
    for folder_name in DATA_TYPE_DIRS.values():
        folder = ROOT / "data" / folder_name
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            if path.is_file():
                payload[path.relative_to(ROOT).as_posix()] = path.read_bytes()
                found_data += 1
    if not found_data:
        raise FileNotFoundError("Không tìm thấy file JSON nào trong data/data_original/ hoặc data/data_slice/.")
    return payload


def check_bundle() -> dict:
    """Verify bundle_manifest.json checksums and confirm workspace code + data match the bundle."""
    if not BUNDLE_PATH.is_file():
        return {
            "bundle_path": str(BUNDLE_PATH),
            "bundle_id": "",
            "total_manifest_files": 0,
            "exists": False,
            "workspace_in_sync": False,
        }
    local_files = _iter_local_bundle_files()
    try:
        with zipfile.ZipFile(BUNDLE_PATH, "r") as zin:
            if "bundle_manifest.json" not in zin.namelist():
                raise ValueError("Missing bundle_manifest.json")
            manifest = json.loads(zin.read("bundle_manifest.json"))
            if manifest.get("bundle_id") != file_inventory_id(manifest["files"]):
                raise ValueError("bundle_manifest.json has an invalid bundle_id")
            for name, expected in manifest["files"].items():
                if sha256_bytes(zin.read(name)) != expected:
                    raise ValueError(f"Checksum mismatch inside ZIP: {name}")
            bundle_hashes = dict(manifest["files"])
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        return {
            "bundle_path": str(BUNDLE_PATH),
            "bundle_id": "",
            "total_manifest_files": 0,
            "exists": True,
            "workspace_in_sync": False,
            "error": str(exc),
        }
    local_hashes = {name: sha256_bytes(raw) for name, raw in local_files.items()}
    in_sync = bundle_hashes == local_hashes
    return {
        "bundle_path": str(BUNDLE_PATH),
        "bundle_id": manifest["bundle_id"],
        "total_manifest_files": len(manifest["files"]),
        "exists": True,
        "workspace_in_sync": in_sync,
    }


def rebuild_bundle() -> dict:
    """Build data/llmxcpg_full_pipeline_bundle.zip directly from current workspace code and data folders."""
    local_files = _iter_local_bundle_files()
    catalog = discover_data_catalog(ROOT / "data")
    data_types_summary = {
        dt: {
            "folder": entry["folder"],
            "datasets": entry["dataset_order"],
            "allowed_stages": entry["allowed_stages"],
            "total_records": entry["total_records"],
            "total_unique_sources": entry["total_unique_sources"],
        }
        for dt, entry in catalog.items()
        if entry["exists"]
    }
    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        new_zip = Path(tmp) / "bundle.zip"
        files_manifest: dict[str, str] = {}
        with zipfile.ZipFile(new_zip, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name in sorted(local_files):
                raw = local_files[name]
                zout.writestr(name, raw)
                files_manifest[name] = sha256_bytes(raw)
            new_manifest = {
                "release": RELEASE,
                "scope": SCOPE,
                "data_types": data_types_summary,
                "files": files_manifest,
                "bundle_id": file_inventory_id(files_manifest),
            }
            zout.writestr("bundle_manifest.json", json.dumps(new_manifest, indent=2))
        shutil.copyfile(new_zip, BUNDLE_PATH)
    return {
        "bundle_path": str(BUNDLE_PATH),
        "bundle_id": new_manifest["bundle_id"],
        "total_manifest_files": len(files_manifest),
        "data_types": list(data_types_summary.keys()),
        "exists": True,
        "workspace_in_sync": True,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify bundle and workspace sync without writing")
    args = parser.parse_args(argv)
    info = check_bundle() if args.check else rebuild_bundle()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0 if info["workspace_in_sync"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
