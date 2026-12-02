"""Pull saved Kaggle outputs or import a downloaded full-pipeline ZIP."""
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

from src.artifact_io import atomic_bytes, write_json, verify_checkpoint
from src.kaggle_bridge import (
    VALID_DATASETS, configure_notebook, ensure_kaggle_datasets, kaggle_env,
    load_config, push_notebook, reset_auth, resolve_kernel, setup_auth,
    sync_kernel_metadata, update_kaggle_config,
)
from src.result_report import print_result_table, save_result_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATTERN = r"(^|/)([^/]+_(export|summary)\.zip|checkpoint_latest\.zip|llmxcpg_download\.json)$"
DATASETS = {"sven", "reposvul", "formai", "primevul"}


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

    if not wait or not has_rich:
        while True:
            status, output = _poll_once()
            print(f"Kaggle: {status or output}", flush=True)
            if status in ("complete", "completed", "error", "failed", "cancelled", "canceled"):
                if status not in ("complete", "completed"):
                    print("Lượt Kaggle bị lỗi/dừng; sẽ thử lấy artifact từng phần đã được Kaggle lưu.")
                return status
            if status not in ("running", "queued"):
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
            if status in ("complete", "completed", "error", "failed", "cancelled", "canceled"):
                if status not in ("complete", "completed"):
                    console.print(f"[yellow]Lượt Kaggle kết thúc với trạng thái '{status}'; sẽ thử lấy artifact từng phần đã lưu.[/]")
                else:
                    console.print(f"[bold green]✔ Kaggle đã chạy hoàn tất sau {elapsed_str}! Đang kéo kết quả về...[/]")
                return status
            if status not in ("running", "queued"):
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
    raise FileNotFoundError("Không có ZIP full pipeline. Hãy Save Version → Save & Run All trên Kaggle, "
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
            raise ValueError("ZIP thiếu kết quả full pipeline; không dùng ZIP D-only hoặc bundle Input.")
        config = json.loads(archive.read("suite_config.json"))
        metrics = json.loads(archive.read("suite_metrics.json"))
        selected = config.get("datasets", [])
        if (config.get("scope") != "full_pipeline_four_test_sets" or config.get("training") is not False
                or not selected or len(selected) != len(set(selected)) or not set(selected).issubset(DATASETS)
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
        archive.extractall(destination)
    return save_result_table(destination)


def import_results(source, session, results_dir, kernel=None):
    run_dir = Path(session) / "run"
    table = extract_run(source, run_dir)
    suite_cfg = json.loads((run_dir / "suite_config.json").read_text(encoding="utf-8"))
    selected = suite_cfg.get("datasets", [])
    ds_tag = "all_4" if len(selected) == 4 else ("_".join(selected) or "unknown")
    stamp = Path(session).name
    tagged_session = Path(results_dir) / "kaggle" / f"{stamp}_{ds_tag}"
    tagged_session.parent.mkdir(parents=True, exist_ok=True)
    if tagged_session != Path(session) and not tagged_session.exists():
        Path(session).replace(tagged_session)
        session = tagged_session
        run_dir = session / "run"
        source = session / "artifacts" / Path(source).name

    for ds_name in selected:
        ds_src = run_dir / ds_name
        if ds_src.is_dir():
            ds_dest = Path(results_dir) / "datasets" / ds_name / stamp
            ds_dest.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ds_src, ds_dest, dirs_exist_ok=True)

    write_json(Path(results_dir) / "latest.json", {"kernel": kernel, "datasets": selected,
                                                "downloaded_at": datetime.now().astimezone().isoformat(),
                                                "run_dir": str(run_dir.resolve()), "archive": str(Path(source).resolve()),
                                                "pipeline_status": table["status"]})
    print_result_table(table)
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.tree import Tree
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        root_tree = Tree(f"[bold cyan]{Path(results_dir).resolve()}[/] [dim]• Thu hoạch lúc: {now_str}[/]")
        root_tree.add("[bold green]latest.json[/] [dim](Con trỏ tới lần chạy gần nhất)[/]")
        ds_branch = root_tree.add("[bold yellow]datasets/[/] [dim]• Tách riêng theo từng bộ dữ liệu & thời gian[/]")
        for ds_name in selected:
            ds_branch.add(f"[white]{ds_name}/{stamp}/[/]")
        kg_branch = root_tree.add(f"[bold cyan]kaggle/{stamp}_{ds_tag}/[/]")
        kg_branch.add("[white]artifacts/[/] [dim](ZIP gốc tải từ Kaggle)[/]")
        kg_branch.add("[white]run/[/] [dim](table_results.json, CSV, query, slice và log)[/]")
        Console().print(Panel(root_tree, title="[bold green]CẤU TRÚC KẾT QUẢ THU HOẠCH TỪ KAGGLE[/]", box=box.ROUNDED, border_style="green"))
    except ImportError:
        print("\nCẤU TRÚC KẾT QUẢ ĐÃ LẤY VỀ MÁY")
        print(str(Path(results_dir).resolve()))
        print("  |- latest.json")
        print("  |- datasets/")
        for ds_name in selected:
            print(f"  |    `- {ds_name}/{stamp}/")
        print(f"  `- kaggle/{stamp}_{ds_tag}/")
    print("ĐÃ LƯU KẾT QUẢ VỀ MÁY:", run_dir.resolve())
    if table["status"] != "FINISHED":
        print("Lượt pipeline còn thiếu kết quả; xem unclassified_sources.csv và log trong run/.")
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
    kcfg = dict(cfg.get("kaggle", {}))
    if kcfg.get("key"):
        kcfg["key"] = kcfg["key"][:6] + "..." if len(kcfg["key"]) > 6 else "***"
    print(json.dumps({"kaggle": kcfg}, ensure_ascii=False, indent=2))
    return 0


def _handle_push(args, results_dir):
    config_path = results_dir / "kaggle/connection.json"
    kernel = resolve_kernel(args.kernel, config_path)
    if not kernel:
        raise ValueError("Chưa có kernel. Chạy: python cli.py auth hoặc python cli.py config --kernel owner/notebook")
    kernel = normalize_kernel(kernel)
    cfg = load_config()
    ckpt_ds = "" if getattr(args, "no_checkpoint", False) else args.checkpoint_dataset
    if ckpt_ds is None:
        saved_ckpt = cfg.get("kaggle", {}).get("checkpoint_dataset", "")
        if saved_ckpt and not saved_ckpt.startswith("YOUR_"):
            ckpt_ds = saved_ckpt
    extra_datasets = [ckpt_ds] if args.auto_resume and ckpt_ds else None
    patch_info = configure_notebook(
        datasets=args.datasets,
        run_label=args.run_label,
        checkpoint_dataset=ckpt_ds,
        auto_resume=args.auto_resume if args.auto_resume is not None else None,
        limit=args.limit,
        clear_limit=args.clear_limit,
    )
    meta = sync_kernel_metadata(cfg, kernel_override=kernel, extra_datasets=extra_datasets)
    ds_label = ", ".join(patch_info["datasets"] or []) or "giữ nguyên"
    lbl_text = patch_info["run_label"] or "giữ nguyên"
    attached = ", ".join(meta["dataset_sources"]) if meta["dataset_sources"] else "(chưa gắn)"
    _ui(f"✔ Đã cấu hình notebook: Dataset=[{ds_label}] | Label=[{lbl_text}] | Kernel=[{meta['id']}] | Input=[{attached}]", "green")
    if args.dry_run:
        _ui("Dry-run: chưa đẩy lên Kaggle.", "yellow")
        return 0
    out = push_notebook(kaggle_command(), cfg)
    if out:
        _ui(out, "dim")
    write_json(config_path, {"kernel": kernel})
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        kaggle_url = f"https://www.kaggle.com/code/{kernel}"
        Console().print(Panel(
            f"[bold green]1.[/] Mở notebook: [bold cyan link={kaggle_url}]{kaggle_url}[/]\n"
            f"[bold green]2.[/] Kiểm tra cột phải: [bold yellow]GPU T4 x2[/] và [bold green]Internet: On[/]\n"
            f"[bold green]3.[/] Bấm [bold]Save Version → Save & Run All[/] (hoặc dùng chế độ đợi bên dưới)",
            title="[bold cyan]HƯỚNG DẪN CHẠY TRÊN KAGGLE[/]", box=box.ROUNDED, border_style="cyan",
        ))
    except ImportError:
        print("\nBước tiếp theo trên Kaggle:")
        print(f"  1. Mở https://www.kaggle.com/code/{kernel}")
        print("  2. Chọn GPU T4 x2 và bật Internet.")
        print("  3. Chọn Save Version -> Save & Run All, rồi trên máy chạy: python cli.py pull --wait")
    return 0


def _handle_status(args, results_dir):
    config_path = results_dir / "kaggle/connection.json"
    value = resolve_kernel(args.kernel, config_path)
    if not value:
        raise ValueError("Chưa có kernel. Dùng: python cli.py status --kernel owner/notebook")
    kernel = normalize_kernel(value)
    out = call_kaggle(kaggle_command(), ["kernels", "status", kernel])
    print(out)
    return 0


def main(argv=None):
    # Vietnamese output also works when redirected from Windows terminals.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=False)

    commands.add_parser("repl", help="Mở giao diện menu tương tác (mặc định khi chạy không tham số)")

    auth = commands.add_parser("auth", help="Lưu tài khoản và API token Kaggle vào config.json và ~/.kaggle")
    auth.add_argument("--username", help="Kaggle username")
    auth.add_argument("--key", help="Kaggle API token")

    commands.add_parser("reset", help="Xóa tài khoản & cấu hình Kaggle đã lưu, đưa về trạng thái chưa thiết lập")

    cfg_cmd = commands.add_parser("config", help="Xem hoặc cập nhật kernel, bundle-dataset, checkpoint-dataset")
    cfg_cmd.add_argument("--kernel", help="owner/notebook hoặc URL Kaggle")
    cfg_cmd.add_argument("--bundle-dataset", help="Dataset chứa llmxcpg_full_pipeline_bundle.zip (owner/slug)")
    cfg_cmd.add_argument("--checkpoint-dataset", help="Dataset lưu checkpoint tự động (owner/slug, hoặc rỗng để tắt)")

    push = commands.add_parser("push", help="Cấu hình tập dataset/checkpoint trong notebook và đẩy lên Kaggle")
    push.add_argument("--kernel", help="owner/notebook (mặc định lấy từ config.json)")
    push.add_argument("--datasets", nargs="+", choices=VALID_DATASETS, help="Chọn 1 hoặc nhiều tập: sven reposvul formai primevul")
    push.add_argument("--run-label", help="Tên lượt chạy (mặc định tự đặt theo --datasets)")
    push.add_argument("--checkpoint-dataset", help="Dataset Kaggle tự đẩy checkpoint (owner/slug)")
    push.add_argument("--no-checkpoint", action="store_true", help="Tắt đẩy checkpoint lên Kaggle Dataset (CHECKPOINT_DATASET = None)")
    push.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=None, help="Bật/tắt AUTO_RESUME từ checkpoint gắn vào")
    push.add_argument("--limit", type=int, help="Giới hạn số mẫu test thử mỗi dataset")
    push.add_argument("--clear-limit", action="store_true", help="Đặt lại LIMIT = None (chạy toàn bộ)")
    push.add_argument("--dry-run", action="store_true", help="Chỉ cập nhật file notebook/metadata, chưa push")
    push.add_argument("--results-dir", type=Path, default=ROOT / "results")

    status_cmd = commands.add_parser("status", help="Xem trạng thái kernel trên Kaggle")
    status_cmd.add_argument("--kernel", help="owner/notebook hoặc URL Kaggle")
    status_cmd.add_argument("--results-dir", type=Path, default=ROOT / "results")

    pull = commands.add_parser("pull", help="Kéo Output Kaggle về máy và hiện bảng kết quả")
    source = pull.add_mutually_exclusive_group()
    source.add_argument("--kernel", help="owner/notebook[/version] hoặc URL Kaggle; chỉ cần nhập lần đầu")
    source.add_argument("--from-zip", type=Path, help="Nhập _export.zip/checkpoint tải bằng trình duyệt, không cần API")
    pull.add_argument("--wait", action="store_true", help="Chờ saved run kết thúc rồi tự tải")
    pull.add_argument("--poll-seconds", type=float, default=30)
    pull.add_argument("--timeout", type=float, default=43200, help="Thời gian chờ tối đa, giây")
    pull.add_argument("--run-name", help="Chọn thư mục lượt chạy khi Output chứa nhiều _export.zip")
    pull.add_argument("--results-dir", type=Path, default=ROOT / "results")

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
                "push": lambda datasets, auto_resume=False, limit=None, clear_limit=True, dry_run=False: _handle_push(
                    argparse.Namespace(kernel=None, datasets=datasets, run_label=None, checkpoint_dataset=None,
                                       no_checkpoint=False, auto_resume=auto_resume, limit=limit,
                                       clear_limit=clear_limit, dry_run=dry_run),
                    results_dir,
                ),
                "status": lambda: _handle_status(argparse.Namespace(kernel=None), results_dir),
                "pull": lambda wait=True: main(["pull", *(["--wait"] if wait else []), "--poll-seconds", "15"]),
                "pull_zip": lambda path: main(["pull", "--from-zip", str(path)]),
            }
            return run_repl(handlers, results_dir)
        if args.command == "auth":
            return _handle_auth(args)
        if args.command == "reset":
            reset_auth()
            print("Đã xóa cấu hình Kaggle; trạng thái trở về chưa thiết lập tài khoản.")
            return 0
        if args.command == "config":
            return _handle_config(args)
        if args.command == "push":
            return _handle_push(args, args.results_dir.resolve())
        if args.command == "status":
            return _handle_status(args, args.results_dir.resolve())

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
                try:
                    output = call_kaggle(command, ["kernels", "output", kernel, "-p", str(artifacts), "--file-pattern", OUTPUT_PATTERN])
                except RuntimeError as error:
                    if "--file-pattern" not in str(error):
                        raise
                    output = call_kaggle(command, ["kernels", "output", kernel, "-p", str(artifacts)])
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
