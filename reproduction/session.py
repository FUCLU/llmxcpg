"""CPU-only session locks, resource snapshots and full-run restoration."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import time
import zipfile


@contextmanager
def run_lock(run_dir):
    path = Path(run_dir) / "run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b" ")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("A full-pipeline worker is already using this run. Wait for it before starting another copy.") from error
        try:
            yield stream.fileno()
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def file_digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def resource_snapshot():
    from datetime import datetime, timezone
    cache = Path(os.environ.get("LLMXCPG_CACHE", "/tmp/llmxcpg_hf_cache"))
    target = cache if cache.exists() else Path.cwd()
    disk = shutil.disk_usage(target)
    result = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
              "monotonic_seconds": round(time.monotonic(), 3),
              "cache_path": str(cache), "disk_free_gib": disk.free / 1024**3,
              "disk_total_gib": disk.total / 1024**3}
    working = Path("/kaggle/working")
    if working.is_dir():
        working_disk = shutil.disk_usage(working)
        result["working_output"] = {"disk_free_gib": working_disk.free / 1024**3,
            "file_bytes": sum(path.stat().st_size for path in working.rglob("*") if path.is_file() and not path.is_symlink())}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        result["memory"] = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                            for line in meminfo.read_text().splitlines()
                            if line.startswith(("MemTotal:", "MemAvailable:", "SwapFree:"))}
    try:
        completed = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=15, check=False)
        result["nvidia_smi"] = completed.stdout.strip() or completed.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as error:
        result["nvidia_smi"] = str(error)
    return result


def _should_display_log_line(line):
    stripped = line.strip()
    if not stripped:
        return False
    noise_prefixes = (
        "[transformers]",
        "Loading weights:",
        "Fetching ",
        "Warning: You are sending unauthenticated",
        "Warning: Looks like you're using an outdated",
        "Suite: INCOMPLETE",
        "CHECKPOINT ",
    )
    if any(stripped.startswith(prefix) for prefix in noise_prefixes):
        return False
    if stripped.startswith("===") and stripped.endswith("==="):
        return False
    return True


def run_logged(command, cwd, log_path, *, quiet_console=False):
    """Keep full worker stdout/stderr on disk while showing only clean lines in notebook output."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[worker] command={' '.join(str(x) for x in command)}\n")
        log.flush()
        start = log.tell()
        worker = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        pending = ""
        with log_path.open(encoding="utf-8", errors="replace") as reader:
            reader.seek(start)
            while True:
                chunk = reader.read()
                if chunk:
                    pending += chunk.replace("\r\n", "\n")
                    lines = pending.split("\n")
                    pending = lines.pop()
                    if not quiet_console:
                        for raw_line in lines:
                            line = raw_line.rsplit("\r", 1)[-1]
                            if _should_display_log_line(line):
                                print(line, flush=True)
                if worker.poll() is not None:
                    tail = reader.read()
                    if tail:
                        pending += tail.replace("\r\n", "\n")
                    if not quiet_console and pending:
                        for raw_line in pending.splitlines():
                            line = raw_line.rsplit("\r", 1)[-1]
                            if _should_display_log_line(line):
                                print(line, flush=True)
                    break
                time.sleep(1)
    return worker.returncode


def restore_full_run(source, destination):
    """Restore full-pipeline exports; a D-only export cannot supply Q/Joern artifacts."""
    source, destination = Path(source), Path(destination).resolve()
    if source.resolve() == destination:
        return
    if source.is_file():
        with zipfile.ZipFile(source) as archive:
            names = [name for name in archive.namelist() if not name.endswith("/")]
            if len(names) != len(set(names)):
                raise ValueError("Duplicate members in result ZIP.")
            files = {name: archive.read(name) for name in names}
    elif source.is_dir():
        files = {path.relative_to(source).as_posix(): path.read_bytes() for path in source.rglob("*") if path.is_file()}
    else:
        raise FileNotFoundError(f"Full-pipeline export not found: {source}")
    for name in files:
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
            raise ValueError(f"Unsafe result path: {name}")
        target = (destination / name).resolve()
        if target == destination or not target.is_relative_to(destination):
            raise ValueError(f"Unsafe result destination: {name}")
    required = {"pipeline_config.json", "test_input_manifest.json", "run_info.json"}
    if not required.issubset(files):
        raise ValueError("RESUME_FROM requires a full-pipeline export including source data and samples/. D-only results cannot resume Q/Joern.")
    config = json.loads(files["pipeline_config.json"])
    info = json.loads(files["run_info.json"])
    manifest = json.loads(files["test_input_manifest.json"])
    if config.get("scope") != "full_pipeline" or manifest.get("scope") != "full_pipeline_test_only":
        raise ValueError("This is not a TEST full-pipeline export.")
    # Exported progress can move from Windows to Kaggle/Linux, or the reverse.
    raw_member = "data/" + PurePosixPath(info["input_path"].replace("\\", "/")).name
    if (raw_member not in files or hashlib.sha256(files[raw_member]).hexdigest() != manifest["raw_test_sha256"]
            or config["input_sha256"] != manifest["raw_test_sha256"]):
        raise ValueError("Saved raw source data does not match the full-run manifest.")
    # Directory names are operational paths; all data, code and checkpoint identities remain intact.
    config["input_path"] = str(destination / raw_member)
    info.update(input_path=str(destination / raw_member), run_dir=str(destination))
    files["pipeline_config.json"] = json.dumps(config, ensure_ascii=False, indent=2).encode()
    files["run_info.json"] = json.dumps(info, ensure_ascii=False, indent=2).encode()
    existing = destination / "pipeline_config.json"
    if existing.exists():
        if json.loads(existing.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing working run differs from the export. Choose a new RUN_LABEL.")
        print("Working run already exists; keeping its newer progress.")
        return
    for name, raw in files.items():
        target = destination / name
        if target.exists() and target.read_bytes() != raw:
            raise ValueError(f"Restore would overwrite an existing artifact: {name}")
    for name, raw in files.items():
        if name == "run.lock" or name.endswith(".tmp"):
            continue
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
