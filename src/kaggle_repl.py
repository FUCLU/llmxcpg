"""Interactive Rich REPL for LLMxCPG Kaggle workflow."""
import json
from pathlib import Path
import sys

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Confirm, Prompt
    from rich.table import Table
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from src.kaggle_bridge import (
    VALID_DATASETS, current_notebook_target, load_config, resolve_kernel,
    setup_auth, update_kaggle_config,
)
from src.result_report import print_result_table


def _mask_token(token: str) -> str:
    if not token or token.startswith("YOUR_"):
        return "[red]Chưa cấu hình[/]" if HAS_RICH else "Chưa cấu hình"
    return (token[:6] + "..." + token[-4:]) if len(token) > 12 else "***"


def _status_summary(results_dir: Path) -> dict:
    cfg = load_config().get("kaggle", {})
    user = str(cfg.get("username", "")).strip()
    key = str(cfg.get("key", "")).strip()
    kernel = resolve_kernel(None, results_dir / "kaggle/connection.json")
    bundle = str(cfg.get("bundle_dataset", "")).strip()
    ckpt = str(cfg.get("checkpoint_dataset", "")).strip()
    nb_target = current_notebook_target()
    ds_text = ", ".join(nb_target["datasets"]) if nb_target["datasets"] else "Chưa chọn"
    if nb_target["run_label"]:
        ds_text = f"{ds_text}  (label: {nb_target['run_label']})"
    return {
        "username": user if user and not user.startswith("YOUR_") else "Chưa đặt",
        "key_masked": _mask_token(key),
        "kernel": kernel or "Chưa đặt",
        "bundle": bundle if bundle and not bundle.startswith("YOUR_") else "Chưa đặt",
        "checkpoint": ckpt if ckpt and not ckpt.startswith("YOUR_") else "Tắt (None)",
        "target_datasets": ds_text,
    }


def _render_dashboard(console, results_dir: Path) -> None:
    info = _status_summary(results_dir)
    if not HAS_RICH:
        print("\n[LLMxCPG KAGGLE CONSOLE]")
        print(f"User: {info['username']} | Token: {info['key_masked']} | Kernel: {info['kernel']}")
        print(f"Dataset đầu vào: {info['bundle']} | Checkpoint DS: {info['checkpoint']}")
        print("1. Đăng nhập & cấu hình Kaggle\n"
              "2. Chạy Dataset trên Kaggle (Tự đẩy data + Push -> Đợi -> Kéo về)\n"
              "3. Tiếp tục theo dõi & kéo kết quả (nếu đã Push trước đó)\n"
              "4. Xem bảng kết quả gần nhất\n5. Reset tài khoản\n0. Thoát")
        return

    status_table = Table.grid(padding=(0, 2))
    status_table.add_column(style="bold cyan", justify="right")
    status_table.add_column(style="white")
    status_table.add_row("Tài khoản Kaggle:", f"{info['username']}  (Token: {info['key_masked']})")
    status_table.add_row("Kernel:", info["kernel"])
    status_table.add_row("Dataset đang chọn:", info["target_datasets"])
    status_table.add_row("Dataset đầu vào:", info["bundle"])
    status_table.add_row("Checkpoint Dataset:", info["checkpoint"])
    console.print(Panel(status_table, title="[bold green]LLMxCPG — Kaggle Control Console[/]",
                        subtitle="[dim]USENIX Security '25 • T4 ×2 Inference & Auto-Pull[/]",
                        border_style="cyan", box=box.ROUNDED))

    menu = Table(show_header=True, header_style="bold magenta", box=box.SIMPLE, expand=False)
    menu.add_column("Phím", style="bold yellow", width=6, justify="center")
    menu.add_column("Thao tác", style="bold white")
    menu.add_column("Mô tả ngắn gọn", style="dim")
    menu.add_row("1", "Đăng nhập & cấu hình Kaggle", "Lưu token, chọn tên Kernel / Dataset đầu vào / Checkpoint")
    menu.add_row("2", "Chạy Dataset trên Kaggle", "Tự kiểm tra data -> Push Notebook -> Đợi xong tự kéo về")
    menu.add_row("3", "Tiếp tục theo dõi & kéo về", "Dùng khi đã Push từ trước hoặc lỡ tắt terminal")
    menu.add_row("4", "Xem kết quả gần nhất", "Hiện lại bảng Precision / Recall / F1 / Coverage đã tải")
    menu.add_row("5", "Reset tài khoản", "Xóa token & cấu hình Kaggle về trạng thái chưa thiết lập")
    menu.add_row("0", "Thoát", "Đóng REPL")
    console.print(menu)
    console.print("[dim]Lệnh nhanh: [bold]clear[/] (xóa màn hình) • [bold]help[/] (xem hướng dẫn chi tiết) • [bold]0[/] (thoát)[/]")


def _render_dataset_picker(console) -> None:
    if not HAS_RICH:
        print("Chọn dataset: 1=primevul (12), 2=sven (41), 3=formai (96), 4=reposvul (120), 5=cả 4 tập")
        return
    ds_table = Table(title="Chọn tập Dataset để chạy trên Kaggle", box=box.ROUNDED, header_style="bold cyan")
    ds_table.add_column("Phím", style="bold yellow", width=6, justify="center")
    ds_table.add_column("Dataset", style="bold white")
    ds_table.add_column("Số nguồn", justify="right", style="green")
    ds_table.add_column("Ghi chú", style="dim")
    ds_table.add_row("1", "primevul", "12", "Nhẹ nhất — khuyên chạy thử đầu tiên")
    ds_table.add_row("2", "sven", "41", "Function-level unseen")
    ds_table.add_row("3", "formai", "96", "Synthesized C programs")
    ds_table.add_row("4", "reposvul", "120", "Project-level (file dài, nặng nhất)")
    ds_table.add_row("5", "Tất cả 4 tập", "269", "Chạy tuần tự cả 4 bộ")
    console.print(ds_table)


def _ask(prompt_text: str, default: str = "", secret: bool = False) -> str:
    if HAS_RICH:
        return Prompt.ask(prompt_text, default=default, password=secret) if default else Prompt.ask(prompt_text, password=secret)
    if secret:
        import getpass
        return getpass.getpass(f"{prompt_text}: ")
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt_text}{suffix}: ").strip()
    return val or default


def _ask_yes_no(prompt_text: str, default: bool = False) -> bool:
    if HAS_RICH:
        return Confirm.ask(prompt_text, default=default)
    hint = "Y/n" if default else "y/N"
    raw = input(f"{prompt_text} ({hint}): ").strip().lower()
    if not raw:
        return default
    return raw in ("y", "yes", "1", "true")


def _show_help(console) -> None:
    lines = [
        "• Phím 1 (auth): Nhập username & API token Kaggle. Tự tạo config.json, ~/.kaggle/kaggle.json và điền sẵn tên Kernel + Dataset.",
        "• Phím 2 (push): Chọn 1 hoặc nhiều tập (primevul/sven/formai/reposvul), tự upload gói dữ liệu nếu chưa có, tạm chèn token vào notebook private để đẩy lên Kaggle, rồi tự xóa token ở máy và tùy chọn đợi kéo kết quả về.",
        "• Phím 3 (pull): Theo dõi tiến độ lượt đang chạy trên Kaggle và tự tải _export.zip về results/datasets/<dataset>/<ngay_gio>/.",
        "• Phím 4 (results): Hiển thị lại bảng Precision / Recall / F1 / Accuracy / Coverage gần nhất.",
        "• Phím 5 (reset): Xóa sạch token, config.json, connection.json và đưa kernel-metadata.json về mặc định.",
        "• Lệnh nhanh: 'clear' / 'cls' để xóa màn hình; 'help' / '?' để xem hướng dẫn này; '0' / 'q' để thoát.",
        "• Dòng lệnh trực tiếp: python cli.py [auth | config | push | status | pull | reset | --help]",
    ]
    if HAS_RICH and console is not None:
        console.print(Panel("\n".join(lines), title="[bold cyan]HƯỚNG DẪN CÁC TÙY CHỌN REPL & CLI[/]",
                            border_style="cyan", box=box.ROUNDED))
    else:
        print("\n[HƯỚNG DẪN]")
        for item in lines:
            print(item)


def _show_latest_results(results_dir: Path) -> None:
    latest_path = results_dir / "latest.json"
    table_path = None
    if latest_path.is_file():
        try:
            run_dir = json.loads(latest_path.read_text(encoding="utf-8")).get("run_dir")
            if run_dir and (Path(run_dir) / "table_results.json").is_file():
                table_path = Path(run_dir) / "table_results.json"
        except (OSError, ValueError):
            pass
    if table_path is None and (results_dir / "table_results.json").is_file():
        table_path = results_dir / "table_results.json"
    if table_path is None:
        print("Chưa có kết quả nào trong results/.")
        return
    table = json.loads(table_path.read_text(encoding="utf-8"))
    print_result_table(table)


def run_repl(handlers: dict, results_dir: Path) -> int:
    """Run interactive REPL loop until user exits."""
    console = Console() if HAS_RICH else None
    while True:
        _render_dashboard(console, results_dir)
        choice = _ask("Chọn thao tác", default="0").strip().lower()
        if choice in ("0", "q", "exit", "quit"):
            print("Tạm biệt!")
            return 0
        if choice in ("clear", "cls", "c"):
            if HAS_RICH and console is not None:
                console.clear()
            else:
                import os
                os.system("cls" if os.name == "nt" else "clear")
            continue
        if choice in ("help", "h", "?"):
            _show_help(console)
            continue
        try:
            if choice == "1":
                cfg = load_config().get("kaggle", {})
                cur_user = cfg.get("username", "")
                default_user = cur_user if cur_user and not str(cur_user).startswith("YOUR_") else ""
                username = _ask("Kaggle username", default=default_user)
                key = _ask("Kaggle API token (KAGGLE_KEY / KGAT_...)", secret=True)
                saved = setup_auth(username, key)
                kcfg = saved["kaggle"]
                print(f"Đã lưu cấu hình cho {kcfg['username']} | Kernel: {kcfg['kernel']}")
                if _ask_yes_no("Đổi tên Kernel / Dataset mặc định?", default=False):
                    kernel = _ask("Kernel (owner/notebook)", default=kcfg["kernel"]).strip()
                    bundle = _ask("Dataset đầu vào (owner/slug)", default=kcfg["bundle_dataset"]).strip()
                    ckpt = _ask("Checkpoint Dataset (owner/slug, hoặc 'none' để tắt)", default=kcfg["checkpoint_dataset"]).strip()
                    update_kaggle_config(
                        kernel=handlers["normalize_kernel"](kernel) if kernel else None,
                        bundle_dataset=bundle or None,
                        checkpoint_dataset="" if ckpt.lower() == "none" else (ckpt or None),
                    )
            elif choice == "2":
                print("Đang kiểm tra Dataset đầu vào & Checkpoint trên Kaggle...")
                report = handlers["setup_datasets"]()
                for k, v in report.items():
                    print(f"  - {k}: {v}")
                _render_dataset_picker(console)
                ds_pick = _ask("Nhập số (1-5) hoặc tên", default="1").strip().lower()
                preset = {"1": ["primevul"], "2": ["sven"], "3": ["formai"], "4": ["reposvul"], "5": list(VALID_DATASETS)}
                datasets = preset.get(ds_pick, ds_pick.split())
                rc = handlers["push"](datasets=datasets, auto_resume=False, limit=None,
                                      clear_limit=True, dry_run=False)
                if rc == 0:
                    ans = _ask("Nhấn [Enter] sau khi đã bật chạy trên Kaggle để theo dõi & tự kéo về (gõ 'n' để về menu)", default="").strip().lower()
                    if ans not in ("n", "no", "q"):
                        handlers["pull"](wait=True)
            elif choice == "3":
                handlers["pull"](wait=True)
            elif choice == "4":
                _show_latest_results(results_dir)
            elif choice == "5":
                if _ask_yes_no("Xóa tài khoản & cấu hình Kaggle hiện tại để về trạng thái chưa thiết lập?", default=False):
                    handlers["reset"]()
                    print("Đã reset: tài khoản & cấu hình Kaggle đã trở về mặc định.")
            else:
                print("Lựa chọn không hợp lệ. Chọn từ 0 đến 5.")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            print(f"Lỗi: {error}", file=sys.stderr)
        except KeyboardInterrupt:
            print("\nĐã hủy thao tác hiện tại.")
        print()
