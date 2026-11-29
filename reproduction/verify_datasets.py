"""Verify committed JSON datasets and the pinned upstream source ZIP offline."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = {
    "sven_test.json", "reposvul_test.json", "formai_test.json", "primevul_test.json", "pkco_test.json",
    "formai_query_generation.json", "primevul_query_generation.json",
    "llmxcpg_query_train.json", "llmxcpg_detect_train.json",
}


def verify(data_dir):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scope") != "upstream_json_datasets" or set(manifest["files"]) != DATA_FILES:
        raise ValueError("Expected the complete nine-file dataset inventory.")
    for name, expected in manifest["files"].items():
        raw = (data_dir / name).read_bytes()
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"Dataset checksum/size mismatch: {name}")
        if len(json.loads(raw)) != expected["records"]:
            raise ValueError(f"Dataset record count mismatch: {name}")
        print(f"OK {name}: {expected['records']} records")
    metadata = json.loads((data_dir / "upstream/all_source_code.metadata.json").read_text(encoding="utf-8"))
    if metadata != manifest["source_archive"]:
        raise ValueError("Source archive metadata differs from the dataset inventory.")
    raw = (data_dir / "upstream/all_source_code.zip").read_bytes()
    if len(raw) != metadata["bytes"] or hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError("Upstream source archive checksum/size mismatch.")
    with zipfile.ZipFile(data_dir / "upstream/all_source_code.zip") as archive:
        if len(archive.infolist()) != metadata["zip_members"] or archive.testzip() is not None:
            raise ValueError("Upstream source archive member count/CRC mismatch.")
    print(f"OK original sources: {metadata['zip_members']} ZIP members at revision {metadata['revision']}")
    print("Verified all nine JSON datasets and the pinned source archive without network access.")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args(argv)
    verify(args.data_dir)


if __name__ == "__main__":
    main()
