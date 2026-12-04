"""Small atomic artifacts and bounded archives; no model cache is included."""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import uuid
import zipfile


def atomic_bytes(path, raw):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == len(raw) and path.read_bytes() == raw:
        return False
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers/virus scanners can briefly deny replacement of an open file.
        # Checkpoint readers run alongside workers; keep the atomic write and retry briefly.
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 5:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def write_json(path, value):
    return atomic_bytes(path, json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))


def storage_error(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", 122)):
            return True
        error = error.__cause__ or error.__context__
    return False


def output_capacity(path, reserve_bytes=64 * 1024**2):
    """Inspect the output mount as well as the host disk used for HF cache."""
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    result = {"path": str(path), "disk_free_bytes": usage.free}
    working = Path("/kaggle/working").resolve()
    if path.is_relative_to(working):
        used = sum(p.stat().st_size for p in working.rglob("*") if p.is_file() and not p.is_symlink())
        budget = int(float(os.environ.get("LLMXCPG_OUTPUT_BUDGET_GIB", "18")) * 1024**3)
        result.update(working_file_bytes=used, working_budget_bytes=budget)
        if used + reserve_bytes > budget:
            raise OSError(errno.ENOSPC, "Kaggle working-file budget reached; preserve the latest checkpoint before freeing old output", str(path))
    if usage.free < reserve_bytes:
        raise OSError(errno.ENOSPC, "Not enough space on the output filesystem", str(path))
    return result


def artifact_files(root, checkpoint=False):
    """Finished sources resume from slices/predictions, not large path diagnostics."""
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or path.is_symlink() or path.name in ("run.lock", "checkpoint_manifest.json")
                or path.suffix in (".tmp", ".zip", ".bin")):
            continue
        if path.name in ("execution_paths.json", "validated_paths.json"):
            source_folder = path.parent
            while source_folder != root and not source_folder.name.startswith("source-"):
                source_folder = source_folder.parent
            if (source_folder / "slices.json").is_file():
                continue
        # Partial legacy query attempts are expendable diagnostics. Keep their prompts/logs.
        if (checkpoint and "query_attempts" in path.parts and path.name == "execution_paths.json"
                and (source_folder / "queries.json").exists()):
            continue
        yield path


def archive_artifacts(root, destination, checkpoint=False):
    """Stream to ZIP and hash the exact snapshot bytes, without a second tree copy."""
    root, destination = Path(root), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    inventory = {}
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for path in artifact_files(root, checkpoint):
                relative = path.relative_to(root).as_posix()
                if checkpoint and path.stat().st_size > 64 * 1024**2:
                    raise ValueError(f"Legacy large artifact requires import/compaction first: {relative}")
                checksum, count = hashlib.sha256(), 0
                try:
                    with path.open("rb") as source, archive.open(relative, "w", force_zip64=True) as target:
                        if checkpoint and path.suffix == ".log":
                            source.seek(max(0, path.stat().st_size - 65536))
                        for block in iter(lambda: source.read(1024**2), b""):
                            target.write(block)
                            checksum.update(block)
                            count += len(block)
                except FileNotFoundError:
                    # A consolidating worker may remove an expendable attempt diagnostic.
                    continue
                inventory[relative] = {"sha256": checksum.hexdigest(), "bytes": count}
            if checkpoint:
                from datetime import datetime, timezone
                manifest = {"scope": "llmxcpg_progress_checkpoint", "format": 1,
                            "created_utc": datetime.now(timezone.utc).isoformat(), "files": inventory,
                            "log_policy": "last 64 KiB per log; full logs stay in the run directory"}
                archive.writestr("checkpoint_manifest.json", json.dumps(manifest, indent=2))
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return inventory


def verify_checkpoint(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate checkpoint ZIP members")
        manifest = json.loads(archive.read("checkpoint_manifest.json"))
        if manifest.get("scope") != "llmxcpg_progress_checkpoint":
            raise ValueError("Not an LLMxCPG progress checkpoint")
        if set(names) != set(manifest["files"]) | {"checkpoint_manifest.json"}:
            raise ValueError("Checkpoint inventory differs from its ZIP members")
        for name, expected in manifest["files"].items():
            checksum, count = hashlib.sha256(), 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    checksum.update(block)
                    count += len(block)
            if checksum.hexdigest() != expected["sha256"] or count != expected["bytes"]:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
    return manifest
