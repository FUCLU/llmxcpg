"""Fetch the author's public original-source archive, pin revision and verify ZIP CRC."""
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "QCRI/LLMxCPG-Code"


def fetch():
    target = ROOT / "tmp/all_source_code.zip"
    metadata_path = target.with_suffix(".metadata.json")
    if target.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if hashlib.sha256(target.read_bytes()).hexdigest() == metadata["sha256"]:
            with zipfile.ZipFile(target) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Cached source ZIP failed CRC validation.")
            print(json.dumps(metadata, indent=2))
            return target
    headers = {"User-Agent": "LLMxCPG-test-reproduction"}
    api_url = f"https://huggingface.co/api/datasets/{REPOSITORY}"
    with urllib.request.urlopen(urllib.request.Request(api_url, headers=headers), timeout=60) as response:
        info = json.load(response)
    revision = info["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Unexpected dataset revision format.")
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{revision}/all_source_code.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".zip.part")
    print("Downloading original source archive at revision", revision, flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
        with temporary.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
    with zipfile.ZipFile(temporary) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"Source ZIP CRC error: {failed}")
        member_count = len(archive.infolist())
    metadata = {"repo_id": REPOSITORY, "repo_type": "dataset", "revision": revision, "url": url,
                "sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
                "bytes": temporary.stat().st_size, "zip_members": member_count}
    temporary.replace(target)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return target


if __name__ == "__main__":
    fetch()
