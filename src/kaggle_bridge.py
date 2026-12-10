"""Kaggle credential, config, and notebook push helpers for LLMxCPG."""
import json
import os
from pathlib import Path
import re
import subprocess

from reproduction.evaluation_data import (
    ALLOWED_STAGES_BY_DATA_TYPE, DATA_TYPES, DEFAULT_STAGES_BY_DATA_TYPE,
    available_data_types, available_datasets, discover_data_catalog, validate_data_selection,
)
from src.artifact_io import atomic_bytes, write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
NOTEBOOKS_DIR = ROOT / "notebooks"
STAGING_DIR = NOTEBOOKS_DIR / ".kaggle_build"
NOTEBOOK_PATH = NOTEBOOKS_DIR / "llmxcpg_full_pipeline.ipynb"
METADATA_PATH = NOTEBOOKS_DIR / "kernel-metadata.json"
VALID_DATASETS = tuple(available_datasets()) or ("primevul", "sven", "reposvul")
VALID_STAGES = ("q", "joern", "d")


def load_config() -> dict:
    """Load local config.json if present."""
    if CONFIG_PATH.is_file():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def save_config(cfg: dict) -> None:
    """Persist local config.json atomically."""
    write_json(CONFIG_PATH, cfg)


def get_auto_sync_github(cfg: dict | None = None) -> bool:
    """Return whether automatic GitHub commit/push after key steps is enabled."""
    data = load_config() if cfg is None else cfg
    return bool(data.get("auto_sync_github", True))


def update_auto_sync_github(enabled: bool) -> dict:
    """Persist auto_sync_github toggle in config.json."""
    cfg = load_config()
    cfg["auto_sync_github"] = bool(enabled)
    save_config(cfg)
    return cfg


def kaggle_env(cfg: dict | None = None) -> dict:
    """Build subprocess env with Kaggle credentials and sync ~/.kaggle files."""
    cfg = load_config() if cfg is None else cfg
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    user = str(kcfg.get("username", "")).strip()
    key = str(kcfg.get("key", "")).strip()
    if key and not key.startswith("YOUR_"):
        env["KAGGLE_API_TOKEN"] = key
        env["KAGGLE_KEY"] = key
        if user and not user.startswith("YOUR_"):
            env["KAGGLE_USERNAME"] = user
        k_dir = Path.home() / ".kaggle"
        k_dir.mkdir(parents=True, exist_ok=True)
        k_file = k_dir / "kaggle.json"
        k_file.write_text(json.dumps({"username": user, "key": key}, indent=2), encoding="utf-8")
        try:
            os.chmod(k_file, 0o600)
        except OSError:
            pass
        (k_dir / "access_token").write_text(key, encoding="utf-8")
    return env


def _rebind_owner_if_default(current: str | None, old_user: str, new_user: str, default_slug: str) -> str:
    text = str(current or "").strip()
    if not text or text.startswith("YOUR_"):
        return f"{new_user}/{default_slug}"
    if "/" not in text:
        return f"{new_user}/{text}"
    owner, slug = text.split("/", 1)
    if old_user and owner == old_user:
        return f"{new_user}/{slug}"
    return text


def _qualify_kaggle_slug(value: str, username: str, field_name: str, allow_version: bool = False) -> str:
    text = value.strip()
    if not text:
        return ""
    if "/" not in text and re.fullmatch(r"[A-Za-z0-9_-]+", text):
        if username and not username.startswith("YOUR_"):
            text = f"{username}/{text}"
        else:
            raise ValueError(f"{field_name} chưa có owner; hãy đăng nhập Kaggle trước hoặc nhập dạng owner/slug.")
    pattern = r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[1-9][0-9]*)?" if allow_version else r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+"
    if not re.fullmatch(pattern, text):
        raise ValueError(f"{field_name} phải có dạng owner/slug (hoặc chỉ nhập slug khi đã đăng nhập Kaggle).")
    return text


def setup_auth(username: str, key: str) -> dict:
    """Save Kaggle username and API token, binding kernel & datasets to that owner."""
    username = username.strip()
    key = key.strip()
    if not username or not key:
        raise ValueError("Username và API token không được để trống.")
    cfg = load_config()
    kcfg = cfg.setdefault("kaggle", {})
    old_user = str(kcfg.get("username", "")).strip()
    if old_user.startswith("YOUR_"):
        old_user = ""
    kcfg["username"] = username
    kcfg["key"] = key
    kcfg["kernel"] = _rebind_owner_if_default(kcfg.get("kernel"), old_user, username, "llmxcpg-detector")
    kcfg["bundle_dataset"] = _rebind_owner_if_default(kcfg.get("bundle_dataset"), old_user, username, "llmxcpg-dataset")
    if kcfg.get("checkpoint_dataset") != "":
        kcfg["checkpoint_dataset"] = _rebind_owner_if_default(
            kcfg.get("checkpoint_dataset"), old_user, username, "llmxcpg-checkpoints"
        )
    save_config(cfg)
    kaggle_env(cfg)
    sync_kernel_metadata(cfg, reset_sources=True)
    return cfg


def reset_auth(clear_git_local: bool = False) -> dict:
    """Clear local credentials/config and staged Kaggle runtime artifacts without dirtying GitHub files."""
    import shutil

    removed = []
    for path in (CONFIG_PATH, ROOT / "results/kaggle/connection.json", METADATA_PATH):
        try:
            if path.is_file():
                path.unlink()
                removed.append(str(path))
        except OSError:
            pass
    if STAGING_DIR.is_dir():
        try:
            shutil.rmtree(STAGING_DIR)
            removed.append(str(STAGING_DIR))
        except OSError:
            pass
    conn_dir = ROOT / "results/kaggle"
    try:
        if conn_dir.is_dir() and not any(conn_dir.iterdir()):
            conn_dir.rmdir()
    except OSError:
        pass
    for name in ("kaggle.json", "access_token"):
        try:
            target = Path.home() / ".kaggle" / name
            if target.is_file():
                target.unlink()
                removed.append(str(target))
        except OSError:
            pass
    if clear_git_local:
        from src.git_identity import unset_repo_git_identity
        unset_repo_git_identity(repo_dir=ROOT, clear_cfg=True)
        removed.append("git config --local user.name/email")
    return {"removed": removed, "git_local_cleared": clear_git_local}


def update_kaggle_config(kernel: str | None = None, bundle_dataset: str | None = None,
                         checkpoint_dataset: str | None = None) -> dict:
    """Update saved kernel and dataset settings in config.json (auto-qualifying owner from username)."""
    cfg = load_config()
    kcfg = cfg.setdefault("kaggle", {})
    username = str(kcfg.get("username", "")).strip()
    if kernel is not None and kernel != "":
        kcfg["kernel"] = _qualify_kaggle_slug(kernel, username, "kernel", allow_version=True)
    if bundle_dataset is not None:
        kcfg["bundle_dataset"] = _qualify_kaggle_slug(bundle_dataset, username, "bundle-dataset")
    if checkpoint_dataset is not None:
        kcfg["checkpoint_dataset"] = _qualify_kaggle_slug(checkpoint_dataset, username, "checkpoint-dataset")
    save_config(cfg)
    sync_kernel_metadata(cfg, reset_sources=True)
    return cfg


def resolve_kernel(cli_kernel: str | None = None, connection_path: Path | None = None) -> str | None:
    """Resolve kernel slug from CLI arg, env, config.json, or legacy connection.json."""
    cfg = load_config()
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    saved_conn = {}
    if connection_path and connection_path.is_file():
        try:
            saved_conn = json.loads(connection_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    for candidate in (cli_kernel, os.environ.get("KAGGLE_KERNEL"), kcfg.get("kernel"), saved_conn.get("kernel")):
        if isinstance(candidate, str) and candidate.strip() and not candidate.strip().startswith("YOUR_"):
            return candidate.strip()
    return None


def sync_kernel_metadata(cfg: dict | None = None, kernel_override: str | None = None,
                         extra_datasets: list[str] | None = None, reset_sources: bool = False) -> dict:
    """Keep notebooks/kernel-metadata.json synchronized with config.json."""
    cfg = load_config() if cfg is None else cfg
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    user = str(kcfg.get("username", "")).strip()
    kernel = kernel_override or kcfg.get("kernel") or (f"{user}/llmxcpg-detector" if user and not user.startswith("YOUR_") else "YOUR_KAGGLE_USERNAME/llmxcpg-detector")
    slug = kernel.split("/")[1] if "/" in kernel else "llmxcpg-detector"

    meta = {
        "id": kernel,
        "title": slug,
        "code_file": NOTEBOOK_PATH.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    if METADATA_PATH.is_file():
        try:
            loaded = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta.update(loaded)
        except (OSError, ValueError):
            pass

    meta["id"] = kernel
    meta["title"] = slug
    meta["code_file"] = NOTEBOOK_PATH.name
    meta["enable_gpu"] = True
    meta["enable_internet"] = True

    sources = [] if reset_sources else list(meta.get("dataset_sources") or [])
    for ds in [kcfg.get("bundle_dataset"), *(extra_datasets or [])]:
        if isinstance(ds, str) and ds.strip() and not ds.strip().startswith("YOUR_") and ds.strip() not in sources:
            sources.append(ds.strip())
    meta["dataset_sources"] = sources
    write_json(METADATA_PATH, meta)
    return meta


def _read_notebook_cell_target() -> dict:
    """Fallback reader: extract default target variables from cell full-01 of the template notebook."""
    avail_dt = available_data_types(ROOT / "data")
    fallback_dt = "original" if "original" in avail_dt else (avail_dt[0] if avail_dt else "original")
    default = {
        "data_type": fallback_dt,
        "datasets": [],
        "stages": list(DEFAULT_STAGES_BY_DATA_TYPE[fallback_dt]),
        "run_label": "",
        "checkpoint_dataset": "",
        "limit": None,
        "auto_resume": False,
        "retry_q_errors": False,
    }
    if not NOTEBOOK_PATH.is_file():
        return default
    try:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cell = next((c for c in nb.get("cells", []) if c.get("id") == "full-01"), None)
        if not cell:
            return default
        src = "".join(cell.get("source", []))
        dt_match = re.search(r'^DATA_TYPE\s*=\s*["\']([^"\']+)["\']', src, re.M)
        ds_match = re.search(r'^DATASETS\s*=\s*(\[[^\]]*\])', src, re.M)
        st_match = re.search(r'^STAGES\s*=\s*(\[[^\]]*\])', src, re.M)
        lbl_match = re.search(r'^RUN_LABEL\s*=\s*["\']([^"\']+)["\']', src, re.M)
        ckpt_match = re.search(r'^CHECKPOINT_DATASET\s*=\s*(None|["\'][^"\']*["\'])', src, re.M)
        lim_match = re.search(r'^LIMIT\s*=\s*(None|\d+)', src, re.M)
        res_match = re.search(r'^AUTO_RESUME\s*=\s*(True|False)', src, re.M)
        ret_match = re.search(r'^RETRY_FAILED_QUERIES\s*=\s*(True|False)', src, re.M)
        dt_val = dt_match.group(1) if dt_match and dt_match.group(1) in DATA_TYPES else fallback_dt
        ckpt_raw = ckpt_match.group(1) if ckpt_match else "None"
        ckpt_val = "" if ckpt_raw == "None" else json.loads(ckpt_raw)
        return {
            "data_type": dt_val,
            "datasets": json.loads(ds_match.group(1)) if ds_match else [],
            "stages": json.loads(st_match.group(1)) if st_match else list(DEFAULT_STAGES_BY_DATA_TYPE[dt_val]),
            "run_label": lbl_match.group(1) if lbl_match else "",
            "checkpoint_dataset": ckpt_val,
            "limit": None if (not lim_match or lim_match.group(1) == "None") else int(lim_match.group(1)),
            "auto_resume": bool(res_match and res_match.group(1) == "True"),
            "retry_q_errors": bool(ret_match and ret_match.group(1) == "True"),
        }
    except (OSError, ValueError):
        return default


def current_notebook_target() -> dict:
    """Return active DATA_TYPE, DATASETS, STAGES, RUN_LABEL, LIMIT, AUTO_RESUME, and RETRY_FAILED_QUERIES from local config.json (fallback: template notebook)."""
    base = _read_notebook_cell_target()
    cfg = load_config()
    saved = cfg.get("notebook_target")
    if isinstance(saved, dict):
        dt = saved.get("data_type")
        if dt in DATA_TYPES:
            base["data_type"] = dt
        if isinstance(saved.get("datasets"), list):
            base["datasets"] = list(saved["datasets"])
        if isinstance(saved.get("stages"), list):
            base["stages"] = list(saved["stages"])
        if isinstance(saved.get("run_label"), str):
            base["run_label"] = saved["run_label"]
        if saved.get("checkpoint_dataset") is not None:
            base["checkpoint_dataset"] = str(saved.get("checkpoint_dataset") or "")
        if "limit" in saved:
            base["limit"] = saved["limit"]
        if "auto_resume" in saved:
            base["auto_resume"] = bool(saved["auto_resume"])
        if "retry_q_errors" in saved:
            base["retry_q_errors"] = bool(saved["retry_q_errors"])
    return base


def _replace_nb_assign(lines: list[str], var_name: str, py_value_repr: str) -> list[str]:
    pattern = re.compile(rf"^({re.escape(var_name)}\s*=\s*).*?(\s*(?:#.*)?)$")
    out = []
    replaced = False
    for line in lines:
        has_nl = line.endswith("\n")
        raw = line[:-1] if has_nl else line
        match = pattern.match(raw)
        if match and not replaced:
            raw = f"{match.group(1)}{py_value_repr}{match.group(2)}"
            replaced = True
        out.append(raw + ("\n" if has_nl else ""))
    if not replaced:
        raise ValueError(f"Không tìm thấy biến {var_name} trong cell cấu hình của notebook.")
    return out


def configure_notebook(data_type: str | None = None, datasets: list[str] | None = None,
                       stages: list[str] | None = None, run_label: str | None = None,
                       checkpoint_dataset: str | None = None, auto_resume: bool | None = None,
                       retry_q_errors: bool | None = None, limit: int | None = None,
                       clear_limit: bool = False) -> dict:
    """Save active notebook target configuration into local config.json without mutating tracked notebook files."""
    cur_target = current_notebook_target()
    eff_data_type = data_type or cur_target.get("data_type") or "original"
    eff_datasets = datasets
    if eff_datasets is None:
        cur_ds = cur_target.get("datasets") or []
        avail_for_dt = available_datasets(eff_data_type, ROOT / "data")
        if cur_ds and all(d in avail_for_dt for d in cur_ds):
            eff_datasets = cur_ds
        elif data_type is not None and avail_for_dt:
            kept = [d for d in cur_ds if d in avail_for_dt]
            eff_datasets = kept or (["primevul"] if "primevul" in avail_for_dt else [avail_for_dt[0]])
        else:
            eff_datasets = cur_ds or None
    eff_stages = stages
    if eff_stages is None:
        cur_stages = cur_target.get("stages") or []
        allowed = ALLOWED_STAGES_BY_DATA_TYPE.get(eff_data_type, VALID_STAGES)
        if data_type is not None or not cur_stages or any(s not in allowed for s in cur_stages):
            eff_stages = list(DEFAULT_STAGES_BY_DATA_TYPE[eff_data_type])
        else:
            eff_stages = list(cur_stages)

    validated = validate_data_selection(eff_data_type, eff_datasets, eff_stages, ROOT / "data")
    eff_datasets = validated["datasets"]

    should_update_datasets = datasets is not None or eff_datasets != cur_target.get("datasets")
    dt_changed = data_type is not None and eff_data_type != cur_target.get("data_type")
    if run_label is None and (should_update_datasets or dt_changed or not cur_target.get("run_label")):
        total_avail = len(validated["catalog_entry"]["dataset_order"])
        if len(eff_datasets) == total_avail and total_avail > 1:
            run_label = f"{eff_data_type}_all_{len(eff_datasets)}"
        else:
            run_label = f"{eff_data_type}_{'_'.join(eff_datasets)}"
    eff_run_label = run_label if run_label is not None else cur_target.get("run_label", "")
    if eff_run_label and not re.fullmatch(r"[A-Za-z0-9_-]+", eff_run_label):
        raise ValueError("run-label chỉ dùng chữ, số, dấu gạch dưới hoặc gạch ngang.")

    if limit is not None and not clear_limit and limit <= 0:
        raise ValueError("limit phải lớn hơn 0.")

    eff_ckpt = checkpoint_dataset if checkpoint_dataset is not None else str(cur_target.get("checkpoint_dataset") or "")
    eff_auto_res = bool(auto_resume) if auto_resume is not None else bool(cur_target.get("auto_resume", False))
    eff_retry_q = bool(retry_q_errors) if retry_q_errors is not None else bool(cur_target.get("retry_q_errors", False))
    eff_limit = None if clear_limit else (limit if limit is not None else cur_target.get("limit"))

    cfg = load_config()
    cfg["notebook_target"] = {
        "data_type": eff_data_type,
        "datasets": eff_datasets,
        "stages": eff_stages,
        "run_label": eff_run_label,
        "checkpoint_dataset": eff_ckpt,
        "auto_resume": eff_auto_res,
        "retry_q_errors": eff_retry_q,
        "limit": eff_limit,
    }
    save_config(cfg)
    return {
        "data_type": eff_data_type,
        "datasets": eff_datasets,
        "stages": eff_stages,
        "run_label": eff_run_label,
        "checkpoint_dataset": checkpoint_dataset,
        "auto_resume": auto_resume,
        "retry_q_errors": retry_q_errors,
        "limit": None if clear_limit else limit,
    }


def _render_staged_notebook(target: dict, token: str | None = None) -> bytes:
    """Render patched notebook bytes from template NOTEBOOK_PATH with active target & optional token."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell = next((c for c in nb.get("cells", []) if c.get("id") == "full-01"), None)
    if cell is None:
        raise ValueError("Không tìm thấy cell cấu hình 'full-01' trong notebook.")
    lines = list(cell["source"])
    lines = _replace_nb_assign(lines, "DATA_TYPE", json.dumps(target["data_type"]))
    lines = _replace_nb_assign(lines, "DATASETS", json.dumps(target["datasets"]))
    lines = _replace_nb_assign(lines, "STAGES", json.dumps(target["stages"]))
    lines = _replace_nb_assign(lines, "RUN_LABEL", json.dumps(target.get("run_label") or ""))
    ckpt = str(target.get("checkpoint_dataset") or "")
    lines = _replace_nb_assign(lines, "CHECKPOINT_DATASET", "None" if not ckpt else json.dumps(ckpt))
    lines = _replace_nb_assign(lines, "AUTO_RESUME", "True" if target.get("auto_resume") else "False")
    lines = _replace_nb_assign(lines, "RETRY_FAILED_QUERIES", "True" if target.get("retry_q_errors") else "False")
    lim = target.get("limit")
    lines = _replace_nb_assign(lines, "LIMIT", "None" if lim is None else str(int(lim)))

    lines = [line for line in lines if "__AUTO_TOKEN__" not in line]
    if token:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] = lines[-1] + "\n"
        lines.append(f'os.environ["KAGGLE_API_TOKEN"] = {json.dumps(token)}  # __AUTO_TOKEN__\n')
    cell["source"] = lines
    return (json.dumps(nb, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def stage_kaggle_push_bundle(cfg: dict | None = None, token: str | None = None) -> Path:
    """Stage kernel-metadata.json + rendered notebook into gitignored notebooks/.kaggle_build/."""
    import shutil

    cfg = load_config() if cfg is None else cfg
    if not METADATA_PATH.is_file():
        sync_kernel_metadata(cfg)
    target = current_notebook_target()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(METADATA_PATH, STAGING_DIR / "kernel-metadata.json")
    atomic_bytes(STAGING_DIR / NOTEBOOK_PATH.name, _render_staged_notebook(target, token=token))
    return STAGING_DIR


def set_notebook_token(token: str | None) -> None:
    """Compatibility helper: update token only inside staged notebook copy."""
    stage_kaggle_push_bundle(token=token)


def _run_with_spinner(description: str, cmd: list[str], env: dict) -> subprocess.CompletedProcess:
    """Run a Kaggle CLI command with a live Rich spinner and elapsed timer."""
    try:
        from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            TimeElapsedColumn(),
        ) as progress:
            progress.add_task(description, total=None)
            return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    except ImportError:
        print(description, flush=True)
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)


def push_notebook(command: list[str], cfg: dict | None = None, inject_token: bool = True) -> str:
    """Push rendered notebook & metadata from gitignored staging dir, keeping tracked files clean."""
    cfg = load_config() if cfg is None else cfg
    env = kaggle_env(cfg)
    token = str(cfg.get("kaggle", {}).get("key", "")).strip()
    use_token = inject_token and bool(token) and not token.startswith("YOUR_")
    push_dir = stage_kaggle_push_bundle(cfg, token=token if use_token else None)
    try:
        result = _run_with_spinner("Đang đẩy notebook lên Kaggle...", [*command, "kernels", "push", "-p", str(push_dir)], env)
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode:
            raise RuntimeError(f"Đẩy notebook thất bại:\n{output}")
        return output
    finally:
        if use_token:
            stage_kaggle_push_bundle(cfg, token=None)


def _dataset_exists(command: list[str], dataset: str, env: dict) -> bool:
    res = subprocess.run([*command, "datasets", "status", dataset],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    return res.returncode == 0


def _bundle_identity(bundle_zip: Path) -> dict:
    """Compute SHA-256 and manifest bundle_id of data/llmxcpg_full_pipeline_bundle.zip."""
    import hashlib
    import zipfile

    digest = hashlib.sha256(bundle_zip.read_bytes()).hexdigest()
    bundle_id = ""
    try:
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            manifest = json.loads(zf.read("bundle_manifest.json"))
            bundle_id = str(manifest.get("bundle_id", ""))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        pass
    return {"bundle_sha256": digest, "bundle_id": bundle_id}


def _ensure_local_bundle_synced() -> None:
    """Rebuild bundle ZIP automatically if workspace reproduction/prompts/queries changed."""
    try:
        from build_bundle import check_bundle, rebuild_bundle
        info = check_bundle()
        if not info.get("workspace_in_sync", True):
            rebuild_bundle()
    except ImportError:
        pass


def ensure_kaggle_datasets(command: list[str], cfg: dict | None = None, force_upload: bool = False) -> dict:
    """Create or update bundle and checkpoint Datasets on Kaggle when needed."""
    import shutil
    import tempfile

    _ensure_local_bundle_synced()
    cfg = load_config() if cfg is None else cfg
    kcfg = cfg.setdefault("kaggle", {})
    env = kaggle_env(cfg)
    user = str(kcfg.get("username", "")).strip()
    if user and not user.startswith("YOUR_"):
        changed = False
        if not kcfg.get("bundle_dataset") or str(kcfg.get("bundle_dataset")).startswith("YOUR_"):
            kcfg["bundle_dataset"] = f"{user}/llmxcpg-dataset"
            changed = True
        if not kcfg.get("checkpoint_dataset") or str(kcfg.get("checkpoint_dataset")).startswith("YOUR_"):
            kcfg["checkpoint_dataset"] = f"{user}/llmxcpg-checkpoints"
            changed = True
        if changed:
            save_config(cfg)
    bundle_ds = str(kcfg.get("bundle_dataset", "")).strip()
    ckpt_ds = str(kcfg.get("checkpoint_dataset", "")).strip()
    bundle_zip = ROOT / "data/llmxcpg_full_pipeline_bundle.zip"
    upload_state_path = ROOT / "results/kaggle/bundle_upload.json"
    report = {}

    if bundle_ds and not bundle_ds.startswith("YOUR_"):
        if not bundle_zip.is_file():
            raise FileNotFoundError(f"Không tìm thấy {bundle_zip}")
        ident = _bundle_identity(bundle_zip)
        saved_upload = {}
        if upload_state_path.is_file():
            try:
                saved_upload = json.loads(upload_state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved_upload = {}
        exists = _dataset_exists(command, bundle_ds, env)
        already_synced = (
            not force_upload
            and saved_upload.get("bundle_dataset") == bundle_ds
            and saved_upload.get("bundle_sha256") == ident["bundle_sha256"]
        )
        if exists and already_synced:
            report["bundle_dataset"] = f"Đã đồng bộ ({ident['bundle_id'][:12]}): {bundle_ds}"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                shutil.copyfile(bundle_zip, stage / bundle_zip.name)
                write_json(stage / "dataset-metadata.json", {
                    "title": bundle_ds.split("/")[1],
                    "id": bundle_ds,
                    "licenses": [{"name": "Apache-2.0"}],
                })
                if exists:
                    msg = f"Sync bundle {ident['bundle_id'][:12] or ident['bundle_sha256'][:12]}"
                    res = _run_with_spinner(
                        f"Đang cập nhật Bundle ZIP lên Kaggle ({bundle_ds})...",
                        [*command, "datasets", "version", "-p", str(stage), "-m", msg, "--dir-mode", "zip"],
                        env,
                    )
                    if res.returncode:
                        raise RuntimeError(f"Cập nhật Bundle Dataset thất bại:\n{(res.stdout + res.stderr).strip()}")
                    report["bundle_dataset"] = f"Đã cập nhật version mới ({ident['bundle_id'][:12]}): {bundle_ds}"
                else:
                    res = _run_with_spinner(
                        f"Đang tạo & upload Bundle ZIP lên Kaggle ({bundle_ds})...",
                        [*command, "datasets", "create", "-p", str(stage), "--dir-mode", "zip"],
                        env,
                    )
                    if res.returncode:
                        raise RuntimeError(f"Tạo Bundle Dataset thất bại:\n{(res.stdout + res.stderr).strip()}")
                    report["bundle_dataset"] = f"Đã tạo & upload ({ident['bundle_id'][:12]}): {bundle_ds}"
            write_json(upload_state_path, {"bundle_dataset": bundle_ds, **ident})

    if ckpt_ds and not ckpt_ds.startswith("YOUR_"):
        if _dataset_exists(command, ckpt_ds, env):
            report["checkpoint_dataset"] = f"Đã có sẵn: {ckpt_ds}"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                (stage / "README.txt").write_text("LLMxCPG Kaggle checkpoint storage.\n", encoding="utf-8")
                write_json(stage / "dataset-metadata.json", {
                    "title": ckpt_ds.split("/")[1],
                    "id": ckpt_ds,
                    "licenses": [{"name": "Apache-2.0"}],
                })
                res = subprocess.run([*command, "datasets", "create", "-p", str(stage)],
                                     capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
                if res.returncode:
                    raise RuntimeError(f"Tạo Checkpoint Dataset thất bại:\n{(res.stdout + res.stderr).strip()}")
            report["checkpoint_dataset"] = f"Đã tạo trống: {ckpt_ds}"

    sync_kernel_metadata(cfg)
    return report


def _check_hf_model_repo(model_id: str, timeout: int = 6) -> tuple[str, str]:
    """
    Probe HuggingFace Hub model metadata API (`https://huggingface.co/api/models/<id>`).
    Returns (status, detail) where status is 'ok', 'fail', or 'warn'.
    """
    import urllib.error
    import urllib.request

    url = f"https://huggingface.co/api/models/{model_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "llmxcpg-preflight/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return "ok", "Model tồn tại & public trên HuggingFace"
            return "warn", f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            return "fail", f"HTTP {exc.code}: Không tìm thấy hoặc không có quyền truy cập '{model_id}'"
        return "warn", f"HTTP {exc.code}"
    except Exception as exc:
        return "warn", f"Không kiểm tra được online ({exc})"


def preflight_kaggle_push(
    command: list[str] | None,
    cfg: dict | None = None,
    *,
    data_type: str | None = None,
    datasets: list[str] | None = None,
    stages: list[str] | None = None,
    check_hf_models: bool = True,
    q_model: str = "QCRI/LLMxCPG-Q",
    d_model: str = "QCRI/LLMxCPG-D",
) -> dict:
    """
    Run host-side preflight checks before syncing datasets or pushing to Kaggle:
      1. Notebook template & cell 'full-01'
      2. Bundle ZIP & workspace sync (`check_bundle`)
      3. Dataset files & stage selection (`validate_data_selection`)
      4. Kaggle credentials & API auth (`kernels list --mine`)
      5. HuggingFace model availability for active stages (fails fast on 401/403/404)
    """
    cfg = load_config() if cfg is None else cfg
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    target = current_notebook_target()
    eff_dt = data_type or target.get("data_type", "original")
    eff_ds = datasets if datasets is not None else (target.get("datasets") or [])
    eff_st = stages if stages is not None else (target.get("stages") or list(DEFAULT_STAGES_BY_DATA_TYPE.get(eff_dt, VALID_STAGES)))

    checks: list[dict] = []
    errors: list[str] = []
    warnings: list[str] = []

    def _add(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})
        if status == "fail":
            errors.append(f"{name}: {detail}")
        elif status == "warn":
            warnings.append(f"{name}: {detail}")

    # 1. Notebook template
    if not NOTEBOOK_PATH.is_file():
        _add("Notebook template", "fail", f"Thiếu {NOTEBOOK_PATH}")
    else:
        try:
            nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
            has_cell = any(c.get("id") == "full-01" for c in nb.get("cells", []))
            if has_cell:
                _add("Notebook template", "ok", f"{NOTEBOOK_PATH.name} (có cell full-01)")
            else:
                _add("Notebook template", "fail", f"{NOTEBOOK_PATH.name} thiếu cell 'full-01'")
        except (OSError, ValueError) as exc:
            _add("Notebook template", "fail", f"Lỗi đọc notebook: {exc}")

    # 2. Bundle ZIP & workspace sync
    bundle_zip = ROOT / "data/llmxcpg_full_pipeline_bundle.zip"
    try:
        from build_bundle import check_bundle
        b_info = check_bundle()
        if not bundle_zip.is_file():
            _add("Bundle ZIP", "fail", f"Thiếu {bundle_zip.name} — chạy 'build' trước")
        elif b_info.get("workspace_in_sync", False):
            _add("Bundle ZIP", "ok", f"Đồng bộ ({str(b_info.get('bundle_id', ''))[:12]})")
        else:
            _add("Bundle ZIP", "warn", "Code trên máy mới hơn ZIP (sẽ tự rebuild khi push)")
    except Exception as exc:
        if bundle_zip.is_file():
            _add("Bundle ZIP", "warn", f"Không đối chiếu được sync: {exc}")
        else:
            _add("Bundle ZIP", "fail", f"Thiếu {bundle_zip.name}: {exc}")

    # 3. Dataset & stage selection
    try:
        val = validate_data_selection(eff_dt, eff_ds or None, eff_st, ROOT / "data")
        _add(
            "Dataset & Stage",
            "ok",
            f"data_{val['data_type']} | {', '.join(val['datasets'])} | {' → '.join(s.upper() for s in val['stages'])}",
        )
    except Exception as exc:
        _add("Dataset & Stage", "fail", str(exc))

    # 4. Kaggle credentials & API auth
    user = str(kcfg.get("username", "")).strip()
    key = str(kcfg.get("key", "")).strip()
    if not user or user.startswith("YOUR_") or not key or key.startswith("YOUR_"):
        _add("Kaggle Auth", "fail", "Chưa cấu hình kaggle.username/key (chạy 'python cli.py auth')")
    elif not command:
        _add("Kaggle Auth", "fail", "Chưa tìm thấy Kaggle CLI")
    else:
        env = kaggle_env(cfg)
        try:
            probe = subprocess.run(
                [*command, "kernels", "list", "--mine", "--page-size", "1"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=15,
            )
            if probe.returncode == 0:
                _add("Kaggle Auth", "ok", f"Xác thực API thành công ({user})")
            else:
                err_txt = (probe.stderr or probe.stdout or f"exit {probe.returncode}").strip()
                _add("Kaggle Auth", "fail", err_txt[:200])
        except Exception as exc:
            _add("Kaggle Auth", "fail", str(exc))

    # 5. HuggingFace model repos for active stages
    if check_hf_models:
        if "q" in eff_st and eff_dt == "original":
            st_q, det_q = _check_hf_model_repo(q_model)
            _add(f"HF Model Q ({q_model})", st_q, det_q)
        if "d" in eff_st:
            st_d, det_d = _check_hf_model_repo(d_model)
            _add(f"HF Model D ({d_model})", st_d, det_d)

    return {
        "ok": len(errors) == 0,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
    }


def render_preflight_report(report: dict) -> None:
    """Display preflight check table using Rich when available, else plain text."""
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        tbl = Table(box=box.ROUNDED, header_style="bold cyan")
        tbl.add_column("Kiểm tra", style="bold white")
        tbl.add_column("Trạng thái", justify="center", width=12)
        tbl.add_column("Chi tiết", style="cyan")
        badges = {
            "ok": "[bold green]✔ OK[/]",
            "warn": "[bold yellow]⚠ WARN[/]",
            "fail": "[bold red]✘ FAIL[/]",
        }
        for c in report.get("checks", []):
            tbl.add_row(c["check"], badges.get(c["status"], c["status"]), c["detail"])
        border = "green" if report.get("ok") else "red"
        title = "[bold green]✔ LLMxCPG Preflight Passed[/]" if report.get("ok") else "[bold red]✘ LLMxCPG Preflight Failed[/]"
        Console().print(Panel(tbl, title=title, border_style=border, box=box.ROUNDED))
    except ImportError:
        print("=== LLMxCPG PREFLIGHT ===")
        for c in report.get("checks", []):
            print(f"[{c['status'].upper():4}] {c['check']}: {c['detail']}")
