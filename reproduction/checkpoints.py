"""Periodic progress snapshots, optionally versioned to an existing Kaggle Dataset."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import threading
import tempfile

from reproduction.artifact_io import archive_artifacts, storage_error, verify_checkpoint, write_json


class KagglePublisher:
    """Use a dedicated Dataset created by the user; never change its visibility."""
    def __init__(self, dataset):
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", dataset):
            raise ValueError("Checkpoint Dataset must be owner/dataset-slug")
        from kaggle.api.kaggle_api_extended import KaggleApi
        self.dataset = dataset
        self.api = KaggleApi()
        self.api.authenticate()
        # Missing credentials, Dataset or permission must fail before loading 32B weights.
        self.api.dataset_status(dataset)

    def publish(self, checkpoint, stage):
        status = str(self.api.dataset_status(self.dataset)).lower()
        if status not in ("ready", "active"):
            raise RuntimeError(f"Checkpoint Dataset is still processing: {status}; local snapshot retained")
        stage = Path(stage)
        stage.mkdir(parents=True, exist_ok=True)
        target = stage / "checkpoint_latest.zip"
        shutil.copyfile(checkpoint, target)
        # Only update a user-selected existing Dataset. No license or visibility changes.
        write_json(stage / "dataset-metadata.json", {"id": self.dataset})
        result = self.api.dataset_create_version(str(stage),
                    version_notes="LLMxCPG progress " + datetime.now(timezone.utc).isoformat(),
                    quiet=True, convert_to_csv=False, delete_old_versions=False)
        error = result.get("error") if isinstance(result, dict) else getattr(result, "error", None)
        if error:
            raise RuntimeError(str(error))
        return {"dataset": self.dataset, "url": "https://www.kaggle.com/datasets/" + self.dataset,
                "state": "submitted", "note": "Wait for Kaggle Dataset processing before attaching the latest version"}


class ProgressCheckpointer:
    def __init__(self, run_dir, interval=600, dataset=None, checkpoint_dir=None, publisher=None, refresh=None):
        self.run_dir = Path(run_dir)
        self.interval = float(interval)
        if self.interval < 60:
            raise ValueError("Checkpoint interval must be at least 60 seconds")
        self.directory = (Path(checkpoint_dir) if checkpoint_dir else
                          Path(os.environ.get("LLMXCPG_CHECKPOINT_ROOT", str(Path(tempfile.gettempdir()) / "llmxcpg_checkpoints"))) / self.run_dir.name)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.publisher = publisher if publisher is not None else (KagglePublisher(dataset) if dataset else None)
        self.stop_event = threading.Event()
        self.mutex = threading.Lock()
        self.thread = None
        self.last_remote = None
        self.refresh = refresh

    def _record_state(self, state):
        try:
            write_json(self.run_dir / "checkpoint_state.json", state)
        except OSError as error:
            if not storage_error(error):
                raise
            # The verified ZIP is on /tmp. Full /kaggle/working must not prevent upload.
            print("CHECKPOINT state file could not be updated: output disk full; verified ZIP retained outside Output.", flush=True)

    def save(self):
        with self.mutex:
            if self.refresh is not None:
                try:
                    self.refresh()
                except OSError as error:
                    if not storage_error(error):
                        raise
                    print("CHECKPOINT preserving artifacts despite full output disk; reports will rebuild after restore.", flush=True)
            pending = self.directory / "checkpoint_next.zip"
            archive_artifacts(self.run_dir, pending, checkpoint=True)
            manifest = verify_checkpoint(pending)
            latest = self.directory / "checkpoint_latest.zip"
            previous = self.directory / "checkpoint_previous.zip"
            if latest.exists():
                latest.replace(previous)
            pending.replace(latest)
            state = {"local_state": "verified", "created_utc": manifest["created_utc"],
                     "checkpoint_path": str(latest), "bytes": latest.stat().st_size,
                     "remote_state": "disabled" if self.publisher is None else "pending",
                     "last_remote_submission": self.last_remote}
            self._record_state(state)
            print(f"CHECKPOINT local verified: {latest} ({latest.stat().st_size:,} bytes)", flush=True)
            if self.publisher:
                try:
                    self.last_remote = self.publisher.publish(latest, self.directory / "upload")
                    state.update(remote_state="submitted", last_remote_submission=self.last_remote)
                    print("CHECKPOINT remote submitted:", self.last_remote["url"], flush=True)
                except Exception as error:
                    # Do not expose credentials or SDK exception text in run artifacts.
                    state.update(remote_state="failed", remote_error_type=type(error).__name__)
                    print("CHECKPOINT remote failed; local checkpoint retained. Type:", type(error).__name__, flush=True)
                self._record_state(state)
            return latest

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.save()
            except Exception as error:
                print("CHECKPOINT failed; previous verified ZIP retained. Type:", type(error).__name__, flush=True)

    def start(self):
        self.save()
        self.thread = threading.Thread(target=self._loop, name="llmxcpg-checkpoint", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        return self.save()


def newest_checkpoint(input_root, bundle_id, datasets, data_type=None):
    """Find an attached checkpoint for exactly this bundle, data_type, and dataset order."""
    import zipfile
    candidates = []
    root = Path(input_root)
    for path in root.rglob("checkpoint_latest.zip"):
        with zipfile.ZipFile(path) as archive:
            if "checkpoint_manifest.json" not in archive.namelist():
                continue
            config = json.loads(archive.read("suite_config.json"))
            stamp = json.loads(archive.read("checkpoint_manifest.json"))["created_utc"]
        cfg_dt = config.get("data_type", "original")
        if config.get("bundle_id") == bundle_id and config.get("datasets") == datasets and (data_type is None or cfg_dt == data_type):
            candidates.append((stamp, str(path)))
    # Kaggle can extract uploaded ZIPs; accept the resulting checkpoint directory too.
    for path in root.rglob("checkpoint_manifest.json"):
        config_path = path.parent / "suite_config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        cfg_dt = config.get("data_type", "original")
        if config.get("bundle_id") == bundle_id and config.get("datasets") == datasets and (data_type is None or cfg_dt == data_type):
            stamp = json.loads(path.read_text(encoding="utf-8"))["created_utc"]
            candidates.append((stamp, str(path.parent)))
    return Path(max(candidates)[1]) if candidates else None
