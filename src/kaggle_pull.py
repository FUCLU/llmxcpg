"""Pull saved Kaggle outputs, push stage-by-stage runs, or resume interrupted runs."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.parse import urlparse
import zipfile

from reproduction.evaluation_data import (
    ALLOWED_STAGES_BY_DATA_TYPE, DATA_TYPES, DEFAULT_STAGES_BY_DATA_TYPE,
    available_data_types, available_datasets, validate_data_selection,
)
from src.artifact_io import atomic_bytes, write_json, verify_checkpoint
from src.git_identity import auto_sync_github
from src.kaggle_bridge import (
    VALID_DATASETS, VALID_STAGES, configure_notebook, current_notebook_target, ensure_kaggle_datasets,
    get_auto_sync_github, kaggle_env, load_config, preflight_kaggle_push, push_notebook,
    render_preflight_report, reset_auth, resolve_kernel, setup_auth, sync_kernel_metadata,
    update_auto_sync_github, update_kaggle_config,
)
from src.result_report import print_result_table, save_result_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATTERN = r"(^|/)([^/]+_(export|summary)\.zip|checkpoint_latest\.zip|llmxcpg_download\.json)$"
DATASETS = {"sven", "reposvul", "formai", "primevul", "pkco25", "pkco"}


def normalize_kernel(value):
    value = value.strip()
    if value.startswith("https://"):
        url = urlparse(value)
        if url.hostname not in ("www.kaggle.com", "kaggle.com") or not url.path.startswith("/code/"):
            raise ValueError("Dùng URL https://www.kaggle.com/code/owner/notebook hoặc owner/notebook.")
        if url.query:
            raise ValueError("Bỏ query khỏi URL; để ghim version, dùng owner/notebook/version.")
        value = url.path[len("/code/"):].rstrip("/")
        if value.endswith("/edit"):
            value = value[:-len("/edit")]
    if "/" not in value and re.fullmatch(r"[A-Za-z0-9_-]+", value):
        owner = str(load_config().get("kaggle", {}).get("username", "")).strip()
        if owner and not owner.startswith("YOUR_"):
            value = f"{owner}/{value}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[1-9][0-9]*)?", value):
        raise ValueError("Kernel phải có dạng owner/notebook hoặc owner/notebook/version.")
    return value


def kaggle_command():
    scripts = Path(sys.executable).parent
    for path in (scripts / "kaggle.exe", scripts / "kaggle", scripts / "Scripts/kaggle.exe"):
        if path.is_file():
            return [str(path)]
    command = shutil.which("kaggle")
    if command:
        return [command]
    try:
        probe = subprocess.run([sys.executable, "-m", "kaggle", "-v"], capture_output=True, text=True)
        if probe.returncode == 0:
            return [sys.executable, "-m", "kaggle"]
    except OSError:
        pass
    raise RuntimeError("Chưa có Kaggle CLI. Chạy: python -m pip install -r requirements.txt")


def call_kaggle(command, arguments):
    result = subprocess.run([*command, *arguments], capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=kaggle_env())
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode:
        if "authentication required" in output.lower() or "could not find kaggle.json" in output.lower():
            raise RuntimeError("Kaggle chưa đăng nhập trên máy này. Chạy: python cli.py auth\n"
                               "(hoặc kaggle auth login). Không cần gửi token vào chat.")
        if "404" in output or "not found" in output.lower():
            raise RuntimeError("Kaggle chưa tìm thấy saved run để tải. Mở notebook, kiểm tra đúng owner/slug, "
                               "rồi Save Version → Save & Run All và chạy lại pull --wait. "
                               "Notebook private cần đăng nhập tài khoản có quyền đọc.")
        raise RuntimeError(f"Kaggle CLI thất bại:\n{output}\nKiểm tra đăng nhập Kaggle và quyền đọc notebook. "
                           f"Đăng nhập bằng: {command[0]} auth login")
    return output


def _safe_artifact_target(artifacts: Path, rel_name: str) -> Path:
    rel_clean = rel_name.replace("\\", "/").lstrip("/")
    rel_path = PurePosixPath(rel_clean)
    if (
        not rel_clean
        or rel_path.is_absolute()
        or not rel_path.parts
        or ".." in rel_path.parts
        or ":" in rel_clean
    ):
        raise ValueError(f"Đường dẫn artifact Kaggle không an toàn: {rel_name}")
    target = (artifacts / rel_clean).resolve()
    if not target.is_relative_to(artifacts.resolve()):
        raise ValueError(f"Đường dẫn artifact vượt ra ngoài thư mục tải: {rel_name}")
    return target


def download_kernel_outputs(kernel: str, artifacts: Path, file_pattern: str = OUTPUT_PATTERN) -> str:
    """Download matching Kaggle kernel outputs across all pagination pages."""
    try:
        env = kaggle_env()
    except OSError:
        kcfg = load_config().get("kaggle", {})
        env = os.environ.copy()
        if kcfg.get("key") and not str(kcfg["key"]).startswith("YOUR_"):
            env["KAGGLE_API_TOKEN"] = str(kcfg["key"]).strip()
            env["KAGGLE_KEY"] = str(kcfg["key"]).strip()
        if kcfg.get("username") and not str(kcfg["username"]).startswith("YOUR_"):
            env["KAGGLE_USERNAME"] = str(kcfg["username"]).strip()
    for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        if env.get(key):
            os.environ[key] = env[key]

    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests

    parts = kernel.split("/")
    owner_slug, kernel_slug = parts[0], parts[1]
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        msg = str(exc)
        if "missing" in msg.lower() or "unauthorized" in msg.lower() or "kaggle.json" in msg.lower() or "could not find" in msg.lower():
            raise RuntimeError(
                "Kaggle chưa đăng nhập trên máy này. Chạy: python cli.py auth\n"
                "(hoặc kaggle auth login). Không cần gửi token vào chat."
            ) from exc
        raise

    pattern = re.compile(file_pattern) if file_pattern else None
    seen_tokens: set[str] = set()
    page_token: str | None = None
    page_count = 0
    total_listed = 0
    downloaded: list[str] = []
    log_written = False

    with api.build_kaggle_client() as client:
        while True:
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            request.page_size = 100
            if page_token:
                request.page_token = page_token
            try:
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            except Exception as exc:
                msg = str(exc)
                if "404" in msg or "not found" in msg.lower():
                    raise RuntimeError(
                        "Kaggle chưa tìm thấy saved run để tải. Mở notebook, kiểm tra đúng owner/slug, "
                        "rồi Save Version → Save & Run All và chạy lại pull --wait. "
                        "Notebook private cần đăng nhập tài khoản có quyền đọc."
                    ) from exc
                raise RuntimeError(f"Kaggle API thất bại khi liệt kê output:\n{msg}") from exc

            page_count += 1
            if not log_written and getattr(response, "log", ""):
                atomic_bytes(artifacts / f"{kernel_slug}.log", response.log.encode("utf-8", errors="replace"))
                log_written = True

            for item in (getattr(response, "files", None) or []):
                total_listed += 1
                rel_name = (item.file_name or "").replace("\\", "/").lstrip("/")
                if not rel_name:
                    continue
                if pattern and not pattern.search(rel_name):
                    continue
                target = _safe_artifact_target(artifacts, rel_name)
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_target = target.with_name(f".{target.name}.part")
                try:
                    with requests.get(item.url, stream=True, timeout=(30, 300)) as resp:
                        resp.raise_for_status()
                        with tmp_target.open("wb") as fp:
                            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                                if chunk:
                                    fp.write(chunk)
                    tmp_target.replace(target)
                finally:
                    if tmp_target.exists():
                        tmp_target.unlink()
                downloaded.append(rel_name)

            next_token = getattr(response, "next_page_token", "") or ""
            if not next_token or next_token in seen_tokens:
                break
            seen_tokens.add(next_token)
            page_token = next_token

    summary = [f"Đã quét {page_count} trang ({total_listed} file trên Kaggle Output), tải {len(downloaded)} file cần thiết:"]
    summary.extend(f"  • {name}" for name in downloaded)
    if log_written:
        summary.append(f"  • {kernel_slug}.log")
    return "\n".join(summary)


def wait_for_run(command, kernel, wait=False, poll_seconds=30, timeout=43200):
    deadline = time.monotonic() + timeout
    start_time = time.monotonic()
    try:
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, TextColumn
        has_rich = True
    except ImportError:
        has_rich = False

    def _poll_once():
        output = call_kaggle(command, ["kernels", "status", kernel])
        match = re.search(r'has status\s+[\"\x27]?([\w.]+)', output, re.I)
        status = match.group(1).split(".")[-1].lower() if match else ""
        return status, output

    terminal_statuses = ("complete", "completed", "error", "failed", "cancelled", "canceled", "cancel_acknowledged")
    active_statuses = ("running", "queued", "cancel_requested")

    if not wait or not has_rich:
        while True:
            status, output = _poll_once()
            print(f"Kaggle: {status or output}", flush=True)
            if status in terminal_statuses:
                if status not in ("complete", "completed"):
                    print("Lượt Kaggle bị lỗi/dừng; sẽ thử lấy artifact từng phần đã được Kaggle lưu.")
                return status
            if status not in active_statuses:
                raise RuntimeError("Không đọc được trạng thái Kaggle; chưa tải để tránh lấy nhầm lượt cũ.")
            if not wait:
                raise RuntimeError("Kaggle đang chạy. Thêm --wait để tự chờ và tải khi lượt đã lưu kết thúc.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Hết thời gian chờ; chạy lại pull để tiếp tục theo dõi.")
            time.sleep(min(poll_seconds, remaining))

    console = Console()
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        task = progress.add_task(f"[yellow]Đang kiểm tra trạng thái {kernel}...", total=None)
        while True:
            status, output = _poll_once()
            elapsed = int(time.monotonic() - start_time)
            mins, secs = divmod(elapsed, 60)
            elapsed_str = f"{mins}m {secs}s"
            progress.update(task, description=f"[cyan]{kernel}[/] | Trạng thái: [bold yellow]{status or output}[/] | Đã chờ: [green]{elapsed_str}[/]")
            if status in terminal_statuses:
                if status not in ("complete", "completed"):
                    console.print(f"[yellow]Lượt Kaggle kết thúc với trạng thái '{status}'; sẽ thử lấy artifact từng phần đã lưu.[/]")
                else:
                    console.print(f"[bold green]✔ Kaggle đã chạy hoàn tất sau {elapsed_str}! Đang kéo kết quả về...[/]")
                return status
            if status not in active_statuses:
                raise RuntimeError("Không đọc được trạng thái Kaggle; chưa tải để tránh lấy nhầm lượt cũ.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("Hết thời gian chờ; chạy lại pull để tiếp tục theo dõi.")
            time.sleep(min(poll_seconds, remaining))


def select_archive(artifacts, run_name=None):
    archives = sorted(Path(artifacts).rglob("*_export.zip"))
    if run_name:
        archives = [p for p in archives if p.name == run_name + "_export.zip"]
    else:
        manifests = list(Path(artifacts).rglob("llmxcpg_download.json"))
        if len(manifests) > 1:
            raise ValueError("Output có nhiều manifest; chọn đúng lượt bằng --run-name TEN.")
        if len(manifests) == 1:
            manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
            expected = manifest.get("export_file")
            archives = [p for p in archives if p.relative_to(artifacts).as_posix() == expected]
            if not archives:
                raise FileNotFoundError(f"Output thiếu export được ghi trong manifest: {expected}. Thử pull lại khi Kaggle lưu xong.")
    if len(archives) > 1:
        names = ", ".join(p.name.removesuffix("_export.zip") for p in archives)
        raise ValueError(f"Có nhiều lượt chạy: {names}. Chọn đúng lượt bằng --run-name TEN.")
    if archives:
        return archives[0]
    checkpoints = list(Path(artifacts).rglob("checkpoint_latest.zip"))
    if len(checkpoints) == 1 and not run_name:
        print("Chưa có export cuối; nhập checkpoint từng phần đã lưu.")
        return checkpoints[0]
    raise FileNotFoundError("Không có ZIP kết quả pipeline. Hãy Save Version → Save & Run All trên Kaggle, "
                            "đợi version có Output rồi pull lại; Run All trong editor chưa đủ để API lấy file.")


def extract_run(source, destination):
    """Validate the entire archive before writing, including Windows path semantics."""
    source, destination = Path(source), Path(destination)
    with zipfile.ZipFile(source) as archive:
        names, targets = set(), set()
        for member in archive.infolist():
            name = member.orig_filename
            path = PurePosixPath(name)
            if (name != member.filename or path.is_absolute() or not path.parts or ".." in path.parts or "\\" in name or ":" in name
                    or any(part.rstrip(" .") != part or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part)
                           for part in path.parts) or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Đường dẫn ZIP không an toàn: {name}")
            key = path.as_posix().casefold()
            if key in targets:
                raise ValueError(f"ZIP có tên file trùng: {name}")
            targets.add(key)
            names.add(name)
        required = {"suite_config.json", "suite_metrics.json", "dataset_metrics.csv", "all_predictions.csv", "unclassified_sources.csv"}
        if not required.issubset(names):
            raise ValueError("ZIP thiếu kết quả pipeline (cần _export.zip); không dùng ZIP D-only hoặc bundle Input.")
        config = json.loads(archive.read("suite_config.json"))
        metrics = json.loads(archive.read("suite_metrics.json"))
        selected = config.get("datasets", [])
        valid_ds = DATASETS | set(available_datasets())
        if (config.get("scope") != "full_pipeline_four_test_sets" or config.get("training") is not False
                or not selected or len(selected) != len(set(selected)) or not set(selected).issubset(valid_ds)
                or set(metrics.get("datasets", {})) != set(selected)
                or metrics.get("scope") != config["scope"] or metrics.get("training") is not False):
            raise ValueError("ZIP không phải kết quả suite LLMxCPG hợp lệ.")
        if not all(any(name.startswith(dataset + "/samples/") for name in names) for dataset in selected):
            raise ValueError("ZIP chỉ có bảng tổng hợp; cần _export.zip đầy đủ để lấy query/slice/log.")
        if "checkpoint_manifest.json" in names:
            verify_checkpoint(source)
        # Validate report fields before extraction or updating the latest local results.
        from src.result_report import result_table
        result_table(metrics)
        destination.mkdir(parents=True, exist_ok=False)
        members = archive.infolist()
        try:
            from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
            with Progress(
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
            ) as progress:
                task = progress.add_task(f"Giải nén {source.name}...", total=len(members))
                for member in members:
                    archive.extract(member, destination)
                    progress.advance(task)
        except ImportError:
            archive.extractall(destination)
    return save_result_table(destination)


def _reconcile_imported_run(results_dir: Path, run_dir: Path, data_type: str, selected: list[str], table: dict) -> None:
    """Replace superseded incomplete runs of the same mode/dataset and deduplicate identical re-pulls."""
    from src.results_manager import discover_runs

    cur_dir = run_dir.resolve()
    cur_metrics_bytes = (run_dir / "suite_metrics.json").read_bytes() if (run_dir / "suite_metrics.json").is_file() else b""
    cur_ds_set = set(selected)
    cur_classified = sum(int(r.get("Classified", 0)) for r in (table.get("rows") or []) if r.get("Dataset") != "TOTAL (micro)")

    for old in discover_runs(results_dir):
        if old["run_dir"].resolve() == cur_dir:
            continue
        same_mode = old.get("data_type", "original") == data_type
        old_ds_set = set(old.get("datasets") or [])
        is_unfinished_upgrade = (
            old["status"] == "INCOMPLETE"
            and (table.get("status") == "FINISHED" or cur_ds_set > old_ds_set or cur_classified >= int(old.get("classified", 0)))
        )
        is_gaps_completed = (
            old["status"] == "WITH_GAPS"
            and old_ds_set == cur_ds_set
            and table.get("status") == "FINISHED"
            and cur_classified > int(old.get("classified", 0))
        )
        if same_mode and old_ds_set and old_ds_set.issubset(cur_ds_set) and (is_unfinished_upgrade or is_gaps_completed):
            shutil.rmtree(old["session_dir"], ignore_errors=True)
            print(f"✔ Đã ghi đè lên phiên chưa hoàn tất trước đó: {old['stamp']} ({old['status']})")
            continue

        old_metrics_path = old["run_dir"] / "suite_metrics.json"
        if cur_metrics_bytes and old_metrics_path.is_file() and old_metrics_path.read_bytes() == cur_metrics_bytes:
            replace_dup = True
            if sys.stdin.isatty():
                print(f"\n⚠ Bản kết quả vừa tải trùng hoàn toàn với phiên #{old['index']} ({old['stamp']}).")
                print(f"  1. Ghi đè lên bản cũ ({old['stamp']}) để tránh tạo bản sao (Khuyên dùng)")
                print("  2. Giữ cả 2 phiên")
                ans = input("Chọn thao tác [1/2] (mặc định 1): ").strip()
                replace_dup = (ans != "2")
            if replace_dup:
                shutil.rmtree(old["session_dir"], ignore_errors=True)
                print(f"✔ Đã ghi đè bản trùng trước đó: {old['stamp']}")


def import_results(source, session, results_dir, kernel=None):
    run_dir = Path(session) / "run"
    table = extract_run(source, run_dir)
    suite_cfg = json.loads((run_dir / "suite_config.json").read_text(encoding="utf-8"))
    selected = suite_cfg.get("datasets", [])
    data_type = suite_cfg.get("data_type", "original")
    ds_tag = "all" if len(selected) > 1 else ("_".join(selected) or "unknown")
    run_tag = f"{data_type}_{ds_tag}" if data_type in DATA_TYPES else ds_tag
    stamp = Path(session).name
    tagged_session = Path(results_dir) / "runs" / f"{stamp}_{run_tag}"
    tagged_session.parent.mkdir(parents=True, exist_ok=True)
    if tagged_session != Path(session) and not tagged_session.exists():
        Path(session).replace(tagged_session)
        session = tagged_session
        run_dir = session / "run"
        source = session / "artifacts" / Path(source).name

    _reconcile_imported_run(Path(results_dir), run_dir, data_type, selected, table)

    write_json(Path(results_dir) / "latest.json", {"kernel": kernel, "data_type": data_type, "datasets": selected,
                                                "downloaded_at": datetime.now().astimezone().isoformat(),
                                                "run_dir": str(run_dir.resolve()), "archive": str(Path(source).resolve()),
                                                "pipeline_status": table["status"]})
    from src.results_manager import generate_markdown_summary, update_datasets_index
    update_datasets_index(results_dir)
    summary_path = generate_markdown_summary(results_dir)
    print_result_table(table)
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.tree import Tree
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        root_tree = Tree(f"[bold cyan]{Path(results_dir).resolve()}[/] [dim]• Thu hoạch lúc: {now_str}[/]")
        root_tree.add("[bold green]latest.json[/] [dim](Con trỏ tới lần chạy gần nhất)[/]")
        root_tree.add("[bold green]datasets_index.json[/] [dim](Ánh xạ lượt mới nhất của từng dataset)[/]")
        if summary_path:
            root_tree.add("[bold green]RESULTS_SUMMARY.md[/] [dim](Báo cáo Markdown tổng hợp các dataset)[/]")
        kg_branch = root_tree.add(f"[bold cyan]runs/{stamp}_{run_tag}/[/] [dim](lưu 1 bản duy nhất, không nhân đôi)[/]")
        kg_branch.add("[white]artifacts/[/] [dim](ZIP gốc tải từ Kaggle)[/]")
        kg_branch.add("[white]run/[/] [dim](table_results.json, CSV, query, slice và log)[/]")
        Console().print(Panel(root_tree, title="[bold green]CẤU TRÚC KẾT QUẢ THU HOẠCH TỪ KAGGLE[/]", box=box.ROUNDED, border_style="green"))
    except ImportError:
        print("\nCẤU TRÚC KẾT QUẢ ĐÃ LẤY VỀ MÁY")
        print(str(Path(results_dir).resolve()))
        print("  |- latest.json")
        print("  |- datasets_index.json")
        if summary_path:
            print("  |- RESULTS_SUMMARY.md")
        print(f"  `- runs/{stamp}_{run_tag}/")
    print("ĐÃ LƯU KẾT QUẢ VỀ MÁY:", run_dir.resolve())
    if table["status"] != "FINISHED":
        print("Lượt pipeline còn mẫu lỗi/thiếu; chạy 'python cli.py trace' hoặc 'python cli.py inspect' để xem chi tiết.")
    auto_sync_github(f"pull Kaggle results ({ds_tag})")
    return run_dir


def _prompt_if_missing(value, label, secret=False):
    if value:
        return value
    if not sys.stdin.isatty():
        raise ValueError(f"Thiếu {label}. Truyền trực tiếp qua tham số dòng lệnh.")
    if secret:
        import getpass
        return getpass.getpass(f"{label}: ")
    return input(f"{label}: ")


def _ui(text: str, style: str = "") -> None:
    try:
        from rich.console import Console
        Console().print(f"[{style}]{text}[/]" if style else text)
    except ImportError:
        print(text)


def _handle_auth(args):
    cfg = load_config().get("kaggle", {})
    default_user = cfg.get("username") if cfg.get("username") and not str(cfg.get("username")).startswith("YOUR_") else None
    username = args.username or (input(f"Kaggle username [{default_user}]: ").strip() or default_user if default_user and sys.stdin.isatty() else _prompt_if_missing(None, "Kaggle username"))
    key = _prompt_if_missing(args.key, "Kaggle API token (KAGGLE_KEY / KGAT_...)", secret=True)
    saved = setup_auth(username, key)
    _ui(f"✔ Đã cấu hình Kaggle cho {saved['kaggle']['username']} (đồng bộ config.json & ~/.kaggle/kaggle.json).", "bold green")
    return 0


def _handle_config(args):
    kernel = normalize_kernel(args.kernel) if args.kernel else None
    if any(v is not None for v in (kernel, args.bundle_dataset, args.checkpoint_dataset)):
        cfg = update_kaggle_config(kernel=kernel, bundle_dataset=args.bundle_dataset,
                                   checkpoint_dataset=args.checkpoint_dataset)
    else:
        cfg = load_config()
    if getattr(args, "auto_sync", None) is not None:
        cfg = update_auto_sync_github(args.auto_sync == "on")
    if getattr(args, "data_type", None) is not None:
        configure_notebook(data_type=args.data_type)
    kcfg = dict(cfg.get("kaggle", {}))
    if kcfg.get("key"):
        kcfg["key"] = kcfg["key"][:6] + "..." if len(kcfg["key"]) > 6 else "***"
    print(json.dumps({
        "kaggle": kcfg,
        "auto_sync_github": get_auto_sync_github(cfg),
        "notebook_target": current_notebook_target(),
    }, ensure_ascii=False, indent=2))
    return 0


def _handle_data(args):
    from reproduction.evaluation_data import discover_data_catalog
    catalog = discover_data_catalog(ROOT / "data")
    raw_mode = getattr(args, "mode", None)
    if not raw_mode:
        if sys.stdin.isatty():
            from src.kaggle_repl import _switch_data_mode_flow
            _switch_data_mode_flow(None)
            return 0
        cur = current_notebook_target()
        print(json.dumps({
            "active_target": cur,
            "available": {
                dt: {
                    "folder": entry["folder"],
                    "exists": entry["exists"],
                    "datasets": entry["dataset_order"],
                    "allowed_stages": entry["allowed_stages"],
                    "total_unique_sources": entry["total_unique_sources"],
                    "total_records": entry["total_records"],
                }
                for dt, entry in catalog.items()
            },
        }, ensure_ascii=False, indent=2))
        return 0
    chosen = "original" if raw_mode in ("original", "data_original") else "slice"
    entry = catalog[chosen]
    if not entry["exists"]:
        raise FileNotFoundError(f"Thư mục data/{entry['folder']}/ hiện không có file dataset JSON nào.")
    cur_ds = current_notebook_target().get("datasets") or []
    kept = [d for d in cur_ds if d in entry["datasets"]]
    new_ds = kept or (["primevul"] if "primevul" in entry["datasets"] else [entry["dataset_order"][0]])
    new_stages = list(DEFAULT_STAGES_BY_DATA_TYPE[chosen])
    info = configure_notebook(data_type=chosen, datasets=new_ds, stages=new_stages)
    _ui(
        f"✔ Đã chuyển sang {entry['folder']} (Stages: {' → '.join(s.upper() for s in info['stages'])} | "
        f"Dataset: {', '.join(info['datasets'])} | Label: {info['run_label']})",
        "green",
    )
    return 0


def build_kaggle_checklist_lines(stages: list[str] | None, checkpoint_ds: str | None, data_type: str = "original") -> list[str]:
    """Return stage- and data-type-aware Kaggle requirement lines plus the KAGGLE_API_TOKEN Secret reminder."""
    st = list(stages or DEFAULT_STAGES_BY_DATA_TYPE.get(data_type, VALID_STAGES))
    is_full = set(st) == set(VALID_STAGES)

    lines: list[str] = []
    if data_type == "slice":
        lines.append("• Chế độ DATA_SLICE (Stage 3 D ➔ Export): cần GPU T4 x2 (mô hình 32B NF4) + Internet: On (tải HuggingFace); không cần Java/Joern.")
    elif is_full:
        lines.append("• Chế độ DATA_ORIGINAL FULL (Q ➔ Joern ➔ D ➔ Export): cần GPU T4 x2 (Q & D) + Internet: On (Java 21/Joern & HuggingFace).")
    else:
        if "q" in st:
            lines.append("• Stage Q: cần GPU T4 x2 (mô hình 32B NF4) + Internet: On (cài Java 21/Joern & tải HuggingFace).")
        if "joern" in st:
            lines.append("• Stage JOERN: cần Internet: On (cài Java 21 & Joern 4.0.408); GPU không bắt buộc.")
        if "d" in st:
            lines.append("• Stage D: cần GPU T4 x2 (mô hình 32B NF4) + Internet: On (tải HuggingFace).")

    if checkpoint_ds:
        lines.append(
            f"• Secret KAGGLE_API_TOKEN (làm 1 lần): Mở Add-ons → Secrets thêm KAGGLE_API_TOKEN "
            f"để tự đẩy checkpoint_latest.zip lên '{checkpoint_ds}' — các stage/lượt resume sau tự đọc, không cần upload tay _export.zip."
        )
    else:
        lines.append("• Checkpoint Dataset đang tắt: kết quả chỉ lưu ở Output cuối (_export.zip).")
    return lines


def render_kaggle_prereqs(stages: list[str] | None, checkpoint_ds: str | None,
                          title: str = "LƯU Ý TRƯỚC KHI CHẠY TRÊN KAGGLE",
                          data_type: str = "original") -> None:
    """Display stage-specific GPU/Internet/Secret prerequisites before pushing a run."""
    lines = build_kaggle_checklist_lines(stages, checkpoint_ds, data_type=data_type)
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        Console().print(Panel("\n".join(lines), title=f"[bold yellow]{title}[/]", box=box.ROUNDED, border_style="yellow"))
    except ImportError:
        print(f"\n[{title}]")
        for line in lines:
            print(line)


def _infer_data_type(explicit_dt: str | None, stages: list[str] | None,
                     datasets: list[str] | None, results_dir: Path) -> str:
    if explicit_dt is not None:
        return explicit_dt
    avail_dt = available_data_types(ROOT / "data")
    if stages and any(s in ("q", "joern") for s in stages):
        return "original"
    cur_dt = current_notebook_target().get("data_type")
    if stages == ["d"]:
        from src.inspect_artifacts import diagnose_resume_state
        target_ds = datasets[0] if datasets and len(datasets) == 1 else None
        diag = diagnose_resume_state(results_dir, dataset=target_ds)
        if diag.get("has_run") and diag.get("data_type") == "original" and diag.get("pending_stages") == ["d"]:
            return "original"
        if cur_dt in avail_dt:
            return cur_dt
        if "slice" in avail_dt:
            return "slice"
    if cur_dt in avail_dt:
        return cur_dt
    return "original" if "original" in avail_dt else (avail_dt[0] if avail_dt else "original")


def _ensure_kaggle_onboarded_if_needed(cli_kernel: str | None, config_path: Path) -> str:
    """Resolve Kaggle kernel, auto-importing ~/.kaggle/kaggle.json or prompting once on a fresh clone."""
    kernel = resolve_kernel(cli_kernel, config_path)
    cfg = load_config()
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    user = str(kcfg.get("username", "")).strip()
    key = str(kcfg.get("key", "")).strip()
    has_creds = bool(user and not user.startswith("YOUR_") and key and not key.startswith("YOUR_"))
    if kernel and has_creds:
        return kernel

    k_json = Path.home() / ".kaggle" / "kaggle.json"
    if not has_creds and k_json.is_file():
        try:
            kd = json.loads(k_json.read_text(encoding="utf-8"))
            ku = str(kd.get("username") or "").strip()
            kk = str(kd.get("key") or "").strip()
            if ku and kk:
                setup_auth(ku, kk)
                kernel = resolve_kernel(cli_kernel, config_path)
                if kernel:
                    return kernel
        except (OSError, ValueError):
            pass

    if not sys.stdin.isatty():
        raise ValueError("Chưa có cấu hình Kaggle trên máy này. Chạy: python cli.py auth hoặc python cli.py config")

    print("\nChưa có cấu hình Kaggle trên máy này (cấu hình được lưu cục bộ trong config.json, không đẩy lên GitHub).")
    while not user or user.startswith("YOUR_"):
        user = input("Nhập Kaggle Username (hoặc Enter để hủy): ").strip()
        if not user:
            raise ValueError("Đã hủy do chưa nhập Kaggle Username.")
    while not key or key.startswith("YOUR_"):
        import getpass
        key = getpass.getpass("Nhập Kaggle API Token: ").strip()
        if not key:
            raise ValueError("Đã hủy do chưa nhập Kaggle API Token.")
    setup_auth(user, key)
    kernel = resolve_kernel(cli_kernel, config_path)
    if not kernel:
        raise ValueError("Chưa có kernel. Chạy: python cli.py auth hoặc python cli.py config --kernel owner/notebook")
    return kernel


def _run_cli_preflight(check_hf: bool = True) -> int:
    """Run full host preflight checks and render summary table."""
    cfg = load_config()
    try:
        cmd = kaggle_command()
    except RuntimeError:
        cmd = None
    report = preflight_kaggle_push(cmd, cfg, check_hf_models=check_hf)
    render_preflight_report(report)
    return 0 if report["ok"] else 2


def _handle_push(args, results_dir):
    config_path = results_dir / "kaggle/connection.json"
    kernel = _ensure_kaggle_onboarded_if_needed(args.kernel, config_path)
    kernel = normalize_kernel(kernel)
    cfg = load_config()
    ckpt_ds = "" if getattr(args, "no_checkpoint", False) else args.checkpoint_dataset
    if ckpt_ds is None:
        saved_ckpt = cfg.get("kaggle", {}).get("checkpoint_dataset", "")
        if saved_ckpt and not saved_ckpt.startswith("YOUR_"):
            ckpt_ds = saved_ckpt

    req_stages = getattr(args, "stages", None)
    eff_dt = _infer_data_type(getattr(args, "data_type", None), req_stages, args.datasets, results_dir)
    if req_stages is None:
        req_stages = list(DEFAULT_STAGES_BY_DATA_TYPE[eff_dt])
    auto_res = args.auto_resume
    if auto_res is None:
        auto_res = (eff_dt == "original" and req_stages[0] != "q")

    extra_datasets = [ckpt_ds] if auto_res and ckpt_ds else None
    patch_info = configure_notebook(
        data_type=eff_dt,
        datasets=args.datasets,
        stages=req_stages,
        run_label=args.run_label,
        checkpoint_dataset=ckpt_ds,
        auto_resume=auto_res,
        retry_q_errors=getattr(args, "retry_q_errors", None),
        limit=args.limit,
        clear_limit=args.clear_limit,
    )
    meta = sync_kernel_metadata(cfg, kernel_override=kernel, extra_datasets=extra_datasets)
    ds_label = ", ".join(patch_info["datasets"] or []) or "giữ nguyên"
    st_label = " → ".join(patch_info["stages"] or []) or "giữ nguyên"
    lbl_text = patch_info["run_label"] or "giữ nguyên"
    attached = ", ".join(meta["dataset_sources"]) if meta["dataset_sources"] else "(chưa gắn)"
    _ui(
        f"✔ Đã cấu hình notebook: Data=({patch_info['data_type']}) | Dataset=({ds_label}) | "
        f"Stages=({st_label}) | Label=({lbl_text}) | Kernel=({meta['id']}) | Input=({attached})",
        "green",
    )
    if args.dry_run:
        _ui("Dry-run: chưa đẩy lên Kaggle.", "yellow")
        return 0
    cmd = kaggle_command()
    if not getattr(args, "skip_preflight", False):
        pre = preflight_kaggle_push(
            cmd,
            cfg,
            data_type=patch_info["data_type"],
            datasets=patch_info["datasets"],
            stages=patch_info["stages"],
            check_hf_models=True,
        )
        render_preflight_report(pre)
        if not pre["ok"]:
            raise RuntimeError("Preflight trước khi đẩy Kaggle thất bại:\n  - " + "\n  - ".join(pre["errors"]))
    if not getattr(args, "skip_dataset_sync", False):
        report = ensure_kaggle_datasets(cmd, cfg)
        for k, v in report.items():
            _ui(f"  • {k}: {v}", "dim")
    out = push_notebook(cmd, cfg)
    if out:
        _ui(out, "dim")
    write_json(config_path, {"kernel": kernel})
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        kaggle_url = f"https://www.kaggle.com/code/{kernel}"
        extra_notes = "\n".join(build_kaggle_checklist_lines(patch_info["stages"], ckpt_ds, data_type=patch_info["data_type"]))
        Console().print(Panel(
            f"[bold green]1.[/] Đã đẩy & kích hoạt chạy trên Kaggle: [bold cyan link={kaggle_url}]{kaggle_url}[/]\n"
            f"[bold green]2.[/] Lần đầu hoặc nếu cần kiểm tra: mở link xem [bold yellow]GPU T4 x2[/], [bold green]Internet: On[/], và [bold yellow]Secrets: KAGGLE_API_TOKEN[/]\n"
            f"[bold green]3.[/] Nếu chưa thấy chạy tự động thì bấm [bold]Save Version → Save & Run All[/]\n\n"
            f"[dim]{extra_notes}[/]",
            title="[bold cyan]HƯỚNG DẪN & KIỂM TRA TRÊN KAGGLE[/]", box=box.ROUNDED, border_style="cyan",
        ))
    except ImportError:
        print("\nBước tiếp theo trên Kaggle:")
        print(f"  1. Đã đẩy notebook: https://www.kaggle.com/code/{kernel}")
        print("  2. Kiểm tra GPU T4 x2, bật Internet, và thêm KAGGLE_API_TOKEN trong Add-ons -> Secrets (1 lần).")
        print("  3. Nếu cần chạy lại thủ công: Save Version -> Save & Run All, rồi chạy: python cli.py pull --wait")
        for line in build_kaggle_checklist_lines(patch_info["stages"], ckpt_ds, data_type=patch_info["data_type"]):
            print(" ", line)
    auto_sync_github(f"push Kaggle ({patch_info['data_type']} | {ds_label} | {st_label})")
    return 0


def _handle_resume(args, results_dir):
    from src.inspect_artifacts import diagnose_resume_state
    target_ds = getattr(args, "dataset", None)
    diag = diagnose_resume_state(results_dir, dataset=target_ds)
    if not diag.get("has_run"):
        raise ValueError(diag["reason"] + " Hãy chạy 'python cli.py push' hoặc 'stage-q' trước.")
    data_type = diag.get("data_type", "original")
    _ui(f"Chẩn đoán tiến độ gần nhất ({diag['run_dir']}) [data_{data_type}]:", "bold cyan")
    for st_name, st_detail in diag["stages_done"].items():
        _ui(f"  • Stage {st_name.upper():<5}: {st_detail}", "white")
    _ui(f"  → {diag['reason']}", "yellow")
    stages = args.stages or diag["pending_stages"] or list(DEFAULT_STAGES_BY_DATA_TYPE[data_type])
    datasets = [target_ds] if target_ds else diag["datasets"]
    validate_data_selection(data_type, datasets, stages, ROOT / "data")
    push_args = argparse.Namespace(
        kernel=args.kernel,
        data_type=data_type,
        datasets=datasets,
        stages=stages,
        run_label=None,
        checkpoint_dataset=args.checkpoint_dataset,
        no_checkpoint=False,
        auto_resume=True,
        retry_q_errors=args.retry_q_errors,
        limit=args.limit,
        clear_limit=(args.limit is None),
        dry_run=args.dry_run,
        skip_dataset_sync=args.skip_dataset_sync,
        skip_preflight=getattr(args, "skip_preflight", False),
    )
    rc = _handle_push(push_args, results_dir)
    if rc == 0 and not args.dry_run and getattr(args, "wait", False):
        return main(["pull", "--wait", "--poll-seconds", "15", "--results-dir", str(results_dir)])
    return rc


def _handle_status(args, results_dir):
    from src.status_dashboard import render_full_status
    config_path = results_dir / "kaggle/connection.json"
    if args.kernel:
        kernel = normalize_kernel(args.kernel)
        write_json(config_path, {"kernel": kernel})
    return render_full_status(results_dir, check_remote=True)


def main(argv=None):
    # Vietnamese output also works when redirected from Windows terminals.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=False)

    commands.add_parser("repl", help="Mở giao diện menu tương tác (mặc định khi chạy không tham số)")

    status_cmd = commands.add_parser("status", help="Xem tổng quan trạng thái hệ thống, Git commit, tiến độ 4 Stage và Kaggle")
    status_cmd.add_argument("--kernel", help="owner/notebook hoặc URL Kaggle")
    status_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    commands.add_parser("flow", help="Vẽ sơ đồ luồng dữ liệu LLMxCPG (đầu vào & đầu ra từng Stage)")
    commands.add_parser("datasets", aliases=["ds"], help="Xem đặc tính PrimeVul / SVEN / ReposVul, lý do chọn & độ phù hợp với pipeline")

    avail_ds_list = available_datasets() or ["primevul", "sven", "reposvul"]

    push = commands.add_parser("push", help="Chọn Data Type / Dataset / Stage / Limit và đẩy notebook lên Kaggle")
    push.add_argument("--kernel", help="owner/notebook (mặc định lấy từ config.json)")
    push.add_argument("--data-type", choices=DATA_TYPES, default=None, help="Loại data: original (data_original: Q->Joern->D) hoặc slice (data_slice: chỉ D)")
    push.add_argument("--datasets", nargs="+", help=f"Chọn 1 hoặc nhiều tập (hiện có: {', '.join(avail_ds_list)})")
    push.add_argument("--stages", nargs="+", choices=VALID_STAGES, help="Chọn stage chạy: q joern d (data_slice chỉ nhận d)")
    push.add_argument("--run-label", help="Tên lượt chạy (mặc định tự đặt theo data-type & --datasets)")
    push.add_argument("--checkpoint-dataset", help="Dataset Kaggle tự đẩy checkpoint (owner/slug)")
    push.add_argument("--no-checkpoint", action="store_true", help="Tắt đẩy checkpoint lên Kaggle Dataset (CHECKPOINT_DATASET = None)")
    push.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=None, help="Bật/tắt AUTO_RESUME từ checkpoint gắn vào")
    push.add_argument("--retry-q-errors", action=argparse.BooleanOptionalAction, default=None, help="Thử lại các mẫu trước đó bị q_error")
    push.add_argument("--limit", type=int, help="Giới hạn số mẫu test thử mỗi dataset")
    push.add_argument("--clear-limit", action="store_true", help="Đặt lại LIMIT = None (chạy toàn bộ)")
    push.add_argument("--dry-run", action="store_true", help="Chỉ cập nhật file notebook/metadata, chưa push")
    push.add_argument("--skip-dataset-sync", action="store_true", help="Bỏ qua kiểm tra/cập nhật Bundle Dataset lên Kaggle")
    push.add_argument("--skip-preflight", action="store_true", help="Bỏ qua bước kiểm tra preflight trước khi push")
    push.add_argument("--results-dir", type=Path, default=ROOT / "results")

    for cmd_name, cmd_help in (
        ("stage-q", "Chỉ chạy Stage 1 (LLMxCPG-Q: sinh CPGQL) trên Kaggle [chỉ data_original]"),
        ("stage-joern", "Chỉ chạy Stage 2 (Joern: cắt Backward Slice) trên Kaggle [chỉ data_original]"),
        ("stage-d", "Chỉ chạy Stage 3 (LLMxCPG-D: chấm xác suất & Yes/No) [data_original hoặc data_slice]"),
        ("run-all", "Chạy trọn luồng theo loại data (data_original: Q->Joern->D; data_slice: D)"),
    ):
        st_cmd = commands.add_parser(cmd_name, help=cmd_help)
        st_cmd.add_argument("--kernel", help="owner/notebook (mặc định lấy từ config.json)")
        st_cmd.add_argument("--data-type", choices=DATA_TYPES, default=None, help="Loại data: original (data_original) hoặc slice (data_slice)")
        st_cmd.add_argument("--datasets", nargs="+", required=False, default=None, help=f"Chọn tập TEST (mặc định theo mode hiện tại; hiện có: {', '.join(avail_ds_list)})")
        st_cmd.add_argument("--limit", type=int, help="Giới hạn số mẫu test nhanh")
        st_cmd.add_argument("--clear-limit", action="store_true", help="Chạy toàn bộ (LIMIT = None)")
        default_auto_res = True if cmd_name == "stage-joern" else (None if cmd_name == "stage-d" else False)
        st_cmd.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=default_auto_res)
        st_cmd.add_argument("--retry-q-errors", action=argparse.BooleanOptionalAction, default=False)
        st_cmd.add_argument("--dry-run", action="store_true", help="Chỉ cập nhật notebook, chưa push")
        st_cmd.add_argument("--skip-dataset-sync", action="store_true")
        st_cmd.add_argument("--skip-preflight", action="store_true")
        st_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    resume_cmd = commands.add_parser("resume", help="Chẩn đoán stage còn dở từ kết quả gần nhất và đẩy tiếp lên Kaggle")
    resume_cmd.add_argument("--kernel", help="owner/notebook")
    resume_cmd.add_argument("--dataset", help="Chọn dataset cụ thể cần resume (mặc định: lượt mới nhất)")
    resume_cmd.add_argument("--stages", nargs="+", choices=VALID_STAGES, help="Ghi đè danh sách stage chạy tiếp (q joern d)")
    resume_cmd.add_argument("--checkpoint-dataset", help="Checkpoint Dataset (owner/slug)")
    resume_cmd.add_argument("--retry-q-errors", action="store_true", help="Chạy lại cả các mẫu bị q_error")
    resume_cmd.add_argument("--limit", type=int, help="Giới hạn số mẫu khi test resume")
    resume_cmd.add_argument("--wait", action="store_true", help="Chờ Kaggle chạy xong và tự tải về")
    resume_cmd.add_argument("--dry-run", action="store_true", help="Chỉ cập nhật notebook để kiểm tra, chưa push")
    resume_cmd.add_argument("--skip-dataset-sync", action="store_true", help="Bỏ qua đồng bộ Bundle Dataset")
    resume_cmd.add_argument("--skip-preflight", action="store_true", help="Bỏ qua kiểm tra preflight trước khi push")
    resume_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    pull = commands.add_parser("pull", help="Kéo Output Kaggle về máy và hiện bảng kết quả")
    source = pull.add_mutually_exclusive_group()
    source.add_argument("--kernel", help="owner/notebook[/version] hoặc URL Kaggle; chỉ cần nhập lần đầu")
    source.add_argument("--from-zip", type=Path, help="Nhập _export.zip/checkpoint tải bằng trình duyệt, không cần API")
    pull.add_argument("--wait", action="store_true", help="Chờ saved run kết thúc rồi tự tải")
    pull.add_argument("--poll-seconds", type=float, default=30)
    pull.add_argument("--timeout", type=float, default=43200, help="Thời gian chờ tối đa, giây")
    pull.add_argument("--run-name", help="Chọn thư mục lượt chạy khi Output chứa nhiều _export.zip")
    pull.add_argument("--results-dir", type=Path, default=ROOT / "results")

    rep_cmd = commands.add_parser("report", help="Hiển thị bảng kết quả & tổng hợp đa dataset (kèm RESULTS_SUMMARY.md)")
    rep_cmd.add_argument("--run", type=int, help="Số thứ tự (#) lượt chạy trong lệnh 'runs' muốn xem riêng")
    rep_cmd.add_argument("--mode", choices=("original", "slice"), help="Chỉ xem tổng hợp cho data_original hoặc data_slice")
    rep_cmd.add_argument("--dataset", help="Chỉ lọc báo cáo theo 1 dataset (vd: primevul, sven, reposvul)")
    rep_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    runs_cmd = commands.add_parser("runs", help="Liệt kê các lượt chạy đã tải trong results/ cùng dung lượng")
    runs_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    clean_cmd = commands.add_parser("clean", help="Dọn bản copy trùng results/datasets/, xóa chọn lọc lượt cũ hoặc dọn toàn bộ")
    clean_cmd.add_argument("--prune-duplicates", action="store_true", help="Xóa thư mục copy trùng cũ results/datasets/")
    clean_cmd.add_argument("--run", nargs="+", type=int, help="Xóa theo số thứ tự (#) trong lệnh 'runs'")
    clean_cmd.add_argument("--all", action="store_true", help="Xóa toàn bộ dữ liệu trong results/")
    clean_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    insp_cmd = commands.add_parser("inspect", help="Quan sát Query CPGQL (Stage 1), Slice (Stage 2) và Logits (Stage 3)")
    insp_cmd.add_argument("--dataset", help="Lọc theo dataset")
    insp_cmd.add_argument("--status", help="Lọc theo trạng thái (ok, queries_ready, no_paths, q_error...)")
    insp_cmd.add_argument("--sample", help="Số thứ tự (#) hoặc tên file nguồn muốn xem chi tiết")
    insp_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    commands.add_parser("trace", help="Trace log từng stage & nguyên nhân lỗi của các mẫu q_error/no_paths")
    commands.add_parser("audit", help="Kiểm tra chéo SHA-256, slice, prompt và logits của kết quả gần nhất")

    auth = commands.add_parser("auth", help="Lưu tài khoản và API token Kaggle vào config.json và ~/.kaggle")
    auth.add_argument("--username", help="Kaggle username")
    auth.add_argument("--key", help="Kaggle API token")

    cfg_cmd = commands.add_parser("config", help="Xem hoặc cập nhật kernel, bundle-dataset, checkpoint-dataset, data-type, auto-sync")
    cfg_cmd.add_argument("--kernel", help="owner/notebook hoặc URL Kaggle")
    cfg_cmd.add_argument("--bundle-dataset", help="Dataset chứa llmxcpg_full_pipeline_bundle.zip (owner/slug)")
    cfg_cmd.add_argument("--checkpoint-dataset", help="Dataset lưu checkpoint tự động (owner/slug, hoặc rỗng để tắt)")
    cfg_cmd.add_argument("--data-type", choices=DATA_TYPES, help="Chế độ data mặc định: original (data_original) hoặc slice (data_slice)")
    cfg_cmd.add_argument("--auto-sync", choices=("on", "off"), help="Bật/tắt tự động commit & push GitHub sau build/push/pull/report")

    data_cmd = commands.add_parser("data", help="Xem hoặc chuyển loại dữ liệu (data_original <-> data_slice)")
    data_cmd.add_argument("mode", nargs="?", choices=("original", "slice", "data_original", "data_slice"),
                          help="Chọn original (data_original) hoặc slice (data_slice)")

    commands.add_parser("build", help="Đồng bộ code reproduction/, prompts/, queries/ vào bundle ZIP")
    pf_cmd = commands.add_parser("preflight", aliases=["check"], help="Kiểm tra notebook, bundle ZIP, dataset, Kaggle auth & model HuggingFace trước khi đẩy")
    pf_cmd.add_argument("--no-hf", action="store_true", help="Bỏ qua kiểm tra online model trên HuggingFace Hub")
    rst_cmd = commands.add_parser("reset", help="Xóa thông tin cấu hình Kaggle & đặt lại notebook/metadata sạch để đẩy lên GitHub")
    rst_cmd.add_argument("--with-git-identity", action="store_true", help="Xóa thêm danh tính Git commit --local (user.name/email)")

    id_cmd = commands.add_parser("identity", help="Xem hoặc thay đổi danh tính Git commit (user.name, user.email, gh)")
    id_cmd.add_argument("--name", help="Đặt & khóa Git user.name (--local + config.json)")
    id_cmd.add_argument("--email", help="Đặt & khóa Git user.email (--local + config.json)")
    id_cmd.add_argument("--gh-user", help="Chuyển tài khoản gh CLI (gh auth switch --user)")
    id_cmd.add_argument("--unset", action="store_true", help="Xóa khóa --local và quay về dùng git global")

    commands.add_parser("sync", help="Kiểm tra danh tính commit, commit thay đổi và đẩy lên GitHub")
    commands.add_parser("remote", aliases=["update"], help="Kiểm tra remote Git có code mới và chọn Fetch / Merge / Pull")
    commands.add_parser("deps", aliases=["install-deps"], help="Kiểm tra thư viện Python / Git còn thiếu và tự động cài qua pip")

    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(raw_argv)
    try:
        if not raw_argv or args.command == "repl":
            from src.kaggle_repl import run_repl
            results_dir = (ROOT / "results").resolve()
            handlers = {
                "normalize_kernel": normalize_kernel,
                "reset": reset_auth,
                "setup_datasets": lambda: ensure_kaggle_datasets(kaggle_command()),
                "preflight": lambda check_hf=True: _run_cli_preflight(check_hf=check_hf),
                "push": lambda datasets, stages=None, data_type=None, auto_resume=None, retry_q_errors=False, limit=None, clear_limit=True, dry_run=False: _handle_push(
                    argparse.Namespace(kernel=None, data_type=data_type, datasets=datasets, stages=stages, run_label=None,
                                       checkpoint_dataset=None, no_checkpoint=False, auto_resume=auto_resume,
                                       retry_q_errors=retry_q_errors, limit=limit, clear_limit=clear_limit,
                                       dry_run=dry_run, skip_dataset_sync=True),
                    results_dir,
                ),
                "resume": lambda dataset=None, stages=None, retry_q_errors=False, limit=None, dry_run=False: _handle_resume(
                    argparse.Namespace(kernel=None, dataset=dataset, stages=stages, checkpoint_dataset=None,
                                       retry_q_errors=retry_q_errors, limit=limit, wait=False,
                                       dry_run=dry_run, skip_dataset_sync=False),
                    results_dir,
                ),
                "status": lambda: _handle_status(argparse.Namespace(kernel=None), results_dir),
                "pull": lambda wait=True: main(["pull", *(["--wait"] if wait else []), "--poll-seconds", "15"]),
                "pull_zip": lambda path: main(["pull", "--from-zip", str(path)]),
            }
            return run_repl(handlers, results_dir)
        if args.command == "build":
            from build_bundle import rebuild_bundle
            print(json.dumps(rebuild_bundle(), indent=2))
            auto_sync_github("rebuild bundle ZIP")
            return 0
        if args.command in ("preflight", "check"):
            return _run_cli_preflight(check_hf=(not getattr(args, "no_hf", False)))
        if args.command == "report":
            from src.results_manager import print_combined_report
            rc = print_combined_report(
                args.results_dir.resolve(),
                run_idx=getattr(args, "run", None),
                data_type=getattr(args, "mode", None),
                dataset=getattr(args, "dataset", None),
            )
            if rc == 0 and not any((getattr(args, "run", None), getattr(args, "mode", None), getattr(args, "dataset", None))):
                auto_sync_github("update evaluation report")
            return rc
        if args.command == "runs":
            from src.results_manager import list_runs_table
            list_runs_table(args.results_dir.resolve())
            return 0
        if args.command == "clean":
            from src.results_manager import clean_results
            res_dir = args.results_dir.resolve()
            if args.prune_duplicates:
                return clean_results(res_dir, mode="prune_duplicates")
            if args.run:
                return clean_results(res_dir, mode="runs", run_indices=args.run)
            if args.all:
                return clean_results(res_dir, mode="all")
            return clean_results(res_dir, mode="interactive")
        if args.command == "trace":
            from run_pipeline import cmd_trace
            return cmd_trace()
        if args.command == "audit":
            from run_pipeline import cmd_audit
            return cmd_audit()
        if args.command == "auth":
            return _handle_auth(args)
        if args.command == "reset":
            clear_git = bool(getattr(args, "with_git_identity", False))
            reset_auth(clear_git_local=clear_git)
            print("✔ Đã xóa thông tin cấu hình Kaggle cục bộ (không làm bẩn file trên GitHub).")
            if clear_git:
                print("✔ Đã xóa luôn khóa Git commit --local (user.name/user.email).")
            return 0
        if args.command == "config":
            return _handle_config(args)
        if args.command == "data":
            return _handle_data(args)
        if args.command == "push":
            return _handle_push(args, args.results_dir.resolve())
        if args.command in ("stage-q", "stage-joern", "stage-d", "run-all"):
            req_dt = getattr(args, "data_type", None)
            if args.command in ("stage-q", "stage-joern"):
                if req_dt == "slice":
                    raise ValueError(f"Lệnh '{args.command}' chỉ áp dụng cho data_original, không dùng cho data_slice.")
                eff_dt = "original"
                stages = ["q"] if args.command == "stage-q" else ["joern"]
            elif args.command == "stage-d":
                eff_dt = _infer_data_type(req_dt, ["d"], args.datasets, args.results_dir.resolve())
                stages = ["d"]
            else:
                eff_dt = _infer_data_type(req_dt, None, args.datasets, args.results_dir.resolve())
                stages = list(DEFAULT_STAGES_BY_DATA_TYPE[eff_dt])
            eff_datasets = args.datasets
            if eff_datasets is None:
                avail_dt_ds = available_datasets(eff_dt, ROOT / "data")
                cur_ds = current_notebook_target().get("datasets") or []
                if cur_ds and all(d in avail_dt_ds for d in cur_ds):
                    eff_datasets = cur_ds
                elif "primevul" in avail_dt_ds:
                    eff_datasets = ["primevul"]
                elif avail_dt_ds:
                    eff_datasets = [avail_dt_ds[0]]
            push_ns = argparse.Namespace(
                kernel=args.kernel,
                data_type=eff_dt,
                datasets=eff_datasets,
                stages=stages,
                run_label=None,
                checkpoint_dataset=None,
                no_checkpoint=False,
                auto_resume=args.auto_resume,
                retry_q_errors=args.retry_q_errors,
                limit=args.limit,
                clear_limit=args.clear_limit or (args.limit is None),
                dry_run=args.dry_run,
                skip_dataset_sync=args.skip_dataset_sync,
                skip_preflight=getattr(args, "skip_preflight", False),
            )
            return _handle_push(push_ns, args.results_dir.resolve())
        if args.command == "resume":
            return _handle_resume(args, args.results_dir.resolve())
        if args.command == "inspect":
            from src.inspect_artifacts import inspect_run_samples
            return inspect_run_samples(
                args.results_dir.resolve(),
                dataset=args.dataset,
                status_filter=args.status,
                sample_query=args.sample,
                interactive=(not args.sample and sys.stdin.isatty()),
            )
        if args.command == "status":
            return _handle_status(args, args.results_dir.resolve())
        if args.command == "flow":
            from src.status_dashboard import render_flow_diagram
            return render_flow_diagram()
        if args.command in ("datasets", "ds"):
            from src.status_dashboard import render_dataset_guide
            return render_dataset_guide()
        if args.command == "sync":
            from src.git_identity import sync_github_repo
            return 0 if sync_github_repo(repo_dir=ROOT, interactive=True) else 1
        if args.command in ("remote", "update"):
            from src.git_identity import check_remote_updates, snapshot_cli_code_files
            is_tty = sys.stdin.isatty()
            before_code = snapshot_cli_code_files(ROOT)
            check_remote_updates(repo_dir=ROOT, interactive=is_tty, show_uptodate=True, timeout=15, allow_manual_fetch_fallback=is_tty)
            after_code = snapshot_cli_code_files(ROOT)
            changed_py = sorted(k for k in set(before_code) | set(after_code) if before_code.get(k) != after_code.get(k))
            if changed_py:
                _ui(f"✔ Đã cập nhật {len(changed_py)} file Python ({', '.join(changed_py[:5])}{'...' if len(changed_py) > 5 else ''}).", "cyan")
            return 0
        if args.command in ("deps", "install-deps"):
            from src.env_deps import check_and_offer_dependencies
            check_and_offer_dependencies(startup=False, interactive=sys.stdin.isatty(), always_show=True)
            return 0
        if args.command == "identity":
            from src.git_identity import (
                manage_git_identity,
                set_repo_git_identity,
                switch_gh_account,
                unset_repo_git_identity,
            )
            changed = False
            if args.unset:
                unset_repo_git_identity(repo_dir=ROOT, clear_cfg=True)
                print("✔ Đã xóa cấu hình --local (dùng lại git global).")
                changed = True
            if args.name or args.email:
                set_repo_git_identity(args.name or "", args.email or "", repo_dir=ROOT, save_to_cfg=True)
                print("✔ Đã cập nhật danh tính Git --local.")
                changed = True
            if args.gh_user:
                ok, msg = switch_gh_account(args.gh_user, repo_dir=ROOT)
                print(msg)
                if not ok:
                    return 1
                changed = True
            manage_git_identity(repo_dir=ROOT, interactive=(not changed and sys.stdin.isatty()))
            return 0

        if not 1 <= args.poll_seconds <= 60 or args.timeout <= 0:
            parser.error("poll-seconds phải từ 1 đến 60; timeout phải lớn hơn 0.")
        results_dir = args.results_dir.resolve()
        config_path = results_dir / "kaggle/connection.json"
        kernel = None
        if not args.from_zip:
            value = resolve_kernel(args.kernel, config_path)
            if not value and sys.stdin.isatty():
                value = input("Notebook Kaggle (owner/notebook hoặc URL): ")
            if not value:
                raise ValueError("Lần đầu dùng: python cli.py pull --kernel owner/notebook --wait (hoặc chạy python cli.py auth)")
            kernel = normalize_kernel(value)
            command = kaggle_command()
            wait_for_run(command, kernel, args.wait, args.poll_seconds, args.timeout)
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")
        session = results_dir / "kaggle" / stamp
        if session.exists():
            stamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
            session = results_dir / "kaggle" / stamp
        artifacts = session / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=False)
        try:
            if args.from_zip:
                original = args.from_zip.resolve()
                archive = artifacts / original.name
                shutil.copyfile(original, archive)
            else:
                try:
                    from rich import box
                    from rich.console import Console
                    from rich.panel import Panel
                    Console().print(Panel(
                        f"[bold cyan]Nguồn:[/] {kernel}\n[bold cyan]Thư mục:[/] {artifacts}",
                        title="[bold cyan]KÉO DỮ LIỆU KAGGLE (Pull Results)[/]", box=box.ROUNDED, border_style="cyan",
                    ))
                except ImportError:
                    print(f"\nKÉO DỮ LIỆU KAGGLE (Pull Results)\nNguồn: {kernel}\nThư mục: {artifacts}", flush=True)
                def _download_output():
                    try:
                        return download_kernel_outputs(kernel, artifacts, OUTPUT_PATTERN)
                    except ImportError:
                        try:
                            return call_kaggle(command, ["kernels", "output", kernel, "-p", str(artifacts), "--file-pattern", OUTPUT_PATTERN])
                        except RuntimeError as error:
                            if "--file-pattern" not in str(error):
                                raise
                            return call_kaggle(command, ["kernels", "output", kernel, "-p", str(artifacts)])

                try:
                    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
                    with Progress(SpinnerColumn(), TextColumn("[bold cyan]{task.description}"), TimeElapsedColumn()) as progress:
                        progress.add_task(f"Đang tải output từ Kaggle ({kernel})...", total=None)
                        output = _download_output()
                except ImportError:
                    output = _download_output()
                if output:
                    _ui(output, "dim")
                archive = select_archive(artifacts, args.run_name)
            import_results(archive, session, results_dir, kernel)
        except Exception:
            shutil.rmtree(session, ignore_errors=True)
            raise
        if kernel:
            write_json(config_path, {"kernel": kernel})
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, zipfile.BadZipFile) as error:
        print(f"Thao tác thất bại: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Đã dừng chờ/tải; có thể chạy lại pull.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
