"""Runtime dependency inspection and interactive pip auto-installer for LLMxCPG."""
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

from src.kaggle_bridge import ROOT

# (import_name, pip_spec, description, required)
DEPENDENCY_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("kaggle", "kaggle>=2.2.5,<3", "Đẩy/kéo kernel & dataset trên Kaggle Cloud", True),
    ("six", "six>=1.17,<2", "Thư viện phụ trợ bắt buộc của Kaggle CLI", True),
    ("rich", "rich>=13", "Hiển thị bảng dashboard, màu sắc & panel đẹp trong CLI", True),
    ("prompt_toolkit", "prompt_toolkit>=3.0.0", "Bật thông báo remote realtime tức thì ngay khi chờ lệnh", False),
)


def _git_available() -> bool:
    for p in (
        r"C:\Program Files\Git\cmd\git.exe",
        r"C:\Program Files (x86)\Git\cmd\git.exe",
        r"C:\Program Files\Git\bin\git.exe",
    ):
        if Path(p).is_file():
            return True
    return shutil.which("git") is not None


def _installed_version(pip_spec: str) -> str:
    pkg_name = pip_spec.split(">=", 1)[0].split("==", 1)[0].split("<", 1)[0].strip()
    try:
        return importlib.metadata.version(pkg_name)
    except Exception:
        return "installed"


def inspect_dependencies() -> dict:
    """Check Python package specs and required external tools using find_spec (no network)."""
    installed: list[dict] = []
    missing_required: list[dict] = []
    missing_optional: list[dict] = []

    for mod_name, pip_spec, desc, required in DEPENDENCY_SPECS:
        spec = importlib.util.find_spec(mod_name)
        item = {
            "module": mod_name,
            "pip_spec": pip_spec,
            "desc": desc,
            "required": required,
            "version": _installed_version(pip_spec) if spec is not None else "",
        }
        if spec is not None:
            installed.append(item)
        elif required:
            missing_required.append(item)
        else:
            missing_optional.append(item)

    missing_tools: list[dict] = []
    tools_ok: list[dict] = []
    git_ok = _git_available()
    git_item = {"name": "git", "desc": "Kiểm tra remote & đồng bộ mã nguồn GitHub", "required": True}
    (tools_ok if git_ok else missing_tools).append(git_item)

    return {
        "python": sys.executable,
        "installed": installed,
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "tools_ok": tools_ok,
        "missing_tools": missing_tools,
        "has_missing_pip": bool(missing_required or missing_optional),
        "has_any_issue": bool(missing_required or missing_optional or missing_tools),
    }


def _render_dep_report(report: dict, always_show: bool) -> None:
    missing_all = report["missing_required"] + report["missing_optional"]
    pip_specs = [m["pip_spec"] for m in missing_all]
    req_file = ROOT / "requirements.txt"
    cmd_hint = (
        f'"{report["python"]}" -m pip install ' + " ".join(pip_specs)
        if pip_specs
        else (f'"{report["python"]}" -m pip install -r "{req_file}"' if req_file.is_file() else "")
    )

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        has_rich = True
    except ImportError:
        has_rich = False

    if not has_rich:
        title = "KIỂM TRA THƯ VIỆN MÔI TRƯỜNG (LLMxCPG)"
        print(f"\n=== {title} ===")
        print(f"Python hiện tại: {report['python']}")
        if always_show:
            for item in report["installed"]:
                print(f"  [OK]       {item['pip_spec']} ({item['version']}) - {item['desc']}")
        for item in report["missing_required"]:
            print(f"  [THIẾU *]  {item['pip_spec']} - {item['desc']}")
        for item in report["missing_optional"]:
            print(f"  [TÙY CHỌN] {item['pip_spec']} - {item['desc']}")
        for tool in report["missing_tools"]:
            print(f"  [CÔNG CỤ]  {tool['name']} - Chưa tìm thấy ({tool['desc']})")
        if pip_specs:
            print(f"Lệnh gợi ý cài đặt:\n  {cmd_hint}")
        return

    console = Console()
    tbl = Table(box=box.ROUNDED, header_style="bold cyan", expand=False)
    tbl.add_column("Thành phần", style="bold white")
    tbl.add_column("Mức độ", justify="center")
    tbl.add_column("Trạng thái", justify="center")
    tbl.add_column("Công dụng", style="dim")

    if always_show:
        for item in report["installed"]:
            lvl = "[cyan]Bắt buộc[/]" if item["required"] else "[dim]Tùy chọn[/]"
            tbl.add_row(item["pip_spec"], lvl, f"[green]✔ {item['version']}[/]", item["desc"])
        for tool in report["tools_ok"]:
            tbl.add_row(tool["name"], "[cyan]Hệ thống[/]", "[green]✔ Sẵn sàng[/]", tool["desc"])
    for item in report["missing_required"]:
        tbl.add_row(item["pip_spec"], "[bold red]Bắt buộc[/]", "[bold red]✘ Chưa cài[/]", item["desc"])
    for item in report["missing_optional"]:
        tbl.add_row(item["pip_spec"], "[yellow]Tùy chọn[/]", "[yellow]⚠ Chưa cài[/]", item["desc"])
    for tool in report["missing_tools"]:
        tbl.add_row(tool["name"], "[bold red]Hệ thống[/]", "[bold red]✘ Thiếu[/]", tool["desc"])

    panel_title = "[bold yellow]⚠ Phát Hiện Thư Viện / Công Cụ Còn Thiếu[/]" if report["has_any_issue"] else "[bold green]✔ Môi Trường Python & Công Cụ Đầy Đủ[/]"
    border = "yellow" if report["has_any_issue"] else "green"
    console.print(Panel(tbl, title=panel_title, border_style=border, box=box.ROUNDED))
    console.print(f"[dim]Python đang dùng:[/] [cyan]{report['python']}[/]")
    if pip_specs:
        console.print(f"[bold cyan]Gợi ý cài nhanh:[/] [white]{cmd_hint}[/]")
    for tool in report["missing_tools"]:
        if tool["name"] == "git":
            console.print("[yellow]Gợi ý:[/] Cài Git tại https://git-scm.com/downloads để dùng tính năng kiểm tra & đồng bộ remote.")


def install_pip_packages(pip_specs: list[str]) -> bool:
    """Install missing pip packages into the active Python interpreter and refresh import caches."""
    if not pip_specs:
        return True
    cmd = [sys.executable, "-m", "pip", "install", *pip_specs]
    print(f"Đang chạy: {' '.join(cmd)}")
    try:
        res = subprocess.run(cmd, cwd=str(ROOT), check=False)
    except OSError as exc:
        print(f"✘ Không thể khởi chạy pip: {exc}")
        return False
    importlib.invalidate_caches()
    if res.returncode == 0:
        print("✔ Đã cài đặt xong các gói Python còn thiếu!")
        return True
    print(f"✘ pip install kết thúc với mã lỗi {res.returncode}. Bạn có thể chạy thủ công ngoài terminal.")
    return False


def check_and_offer_dependencies(
    startup: bool = True,
    interactive: bool = True,
    always_show: bool = False,
) -> dict:
    """Detect missing packages at startup or on demand and offer option-1 inline installation."""
    report = inspect_dependencies()
    if startup and not always_show and not report["has_any_issue"]:
        return report

    _render_dep_report(report, always_show=always_show)

    missing_pip = [m["pip_spec"] for m in (report["missing_required"] + report["missing_optional"])]
    if not missing_pip or not interactive:
        return report
    if startup and not sys.stdin.isatty():
        return report

    prompt_msg = f"Cài đặt tự động {len(missing_pip)} gói Python còn thiếu vào môi trường hiện tại ngay bây giờ? [y/N]: "
    try:
        raw = input(prompt_msg).strip().lower()
    except (EOFError, KeyboardInterrupt):
        raw = ""
    if raw in ("y", "yes", "1"):
        if install_pip_packages(missing_pip):
            report = inspect_dependencies()
    else:
        if startup:
            print("Đã bỏ qua — CLI vẫn tiếp tục chạy bình thường (gõ 'deps' bất cứ lúc nào để cài sau).")
    return report
