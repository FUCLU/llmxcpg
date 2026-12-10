"""Interactive Rich REPL for LLMxCPG stage-by-stage Kaggle workflow."""
import json
import os
from pathlib import Path
import sys

try:
    from rich import box
    from rich.align import Align
    from rich.console import Console
    from rich.panel import Panel
    from rich.prompt import Confirm, Prompt
    from rich.table import Table
    from rich.text import Text
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from reproduction.evaluation_data import (
    ALLOWED_STAGES_BY_DATA_TYPE, DATA_TYPES, DEFAULT_STAGES_BY_DATA_TYPE,
    available_data_types, discover_data_catalog, validate_data_selection,
)
from src.env_deps import check_and_offer_dependencies
from src.git_identity import (
    RemoteUpdateWatcher, auto_sync_github, capture_cli_launch_command, check_remote_updates,
    create_prompt_session, get_git_identity_info, handle_watch_command, manage_git_identity,
    prompt_with_remote_watcher, restart_cli_process, snapshot_cli_code_files, sync_github_repo,
)
from src.inspect_artifacts import diagnose_resume_state, inspect_run_samples
from src.kaggle_bridge import (
    ROOT, VALID_DATASETS, VALID_STAGES, configure_notebook, current_notebook_target, get_auto_sync_github,
    load_config, resolve_kernel, setup_auth, update_auto_sync_github, update_kaggle_config,
)
from src.result_report import print_result_table, save_result_table
from src.results_manager import clean_results, discover_runs, list_runs_table, print_combined_report, sync_results_state
from src.status_dashboard import render_dataset_guide, render_flow_diagram, render_full_status


def _mask_token(token: str) -> str:
    if not token or token.startswith("YOUR_"):
        return "[red]Chưa cấu hình[/]" if HAS_RICH else "Chưa cấu hình"
    return (token[:6] + "..." + token[-4:]) if len(token) > 12 else "***"


def _latest_summary_line(results_dir: Path) -> str:
    sync_results_state(results_dir)
    latest_path = results_dir / "latest.json"
    if not latest_path.is_file():
        return "Chưa có (bấm '4a' hoặc '6' để chạy trên Kaggle)"
    try:
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
        ds = ", ".join(latest.get("datasets") or []) or "?"
        run_dir = latest.get("run_dir")
        if run_dir and (Path(run_dir) / "suite_metrics.json").is_file():
            m = json.loads((Path(run_dir) / "suite_metrics.json").read_text(encoding="utf-8"))
            cm = m.get("confusion_matrix") or {}
            fp, tn = cm.get("fp", 0), cm.get("tn", 0)
            fpr_str = f"{fp / (fp + tn):.1%}" if (fp + tn) else "N/A"
            cov_str = f"{m.get('classified_coverage', 0):.1%}"
            f1 = m.get("f1")
            f1_str = f"{f1:.1%}" if f1 is not None else "N/A"
            dt = m.get("data_type") or latest.get("data_type") or "original"
            return f"{ds} ({dt})  |  Coverage {cov_str}  |  F1 {f1_str}  |  FPR {fpr_str}"
        return "Chưa có (bấm '4a' hoặc '6' để chạy trên Kaggle)"
    except (OSError, ValueError):
        return "Chưa đọc được"


def _next_step_hint(results_dir: Path, has_auth: bool, data_type: str = "original") -> tuple[str, str]:
    """Return (title, message) telling the user exactly what stage/action to run next."""
    if not has_auth:
        return (
            "Bước tiếp theo: Thiết lập Kaggle",
            "Chưa đăng nhập Kaggle. Bấm [bold yellow]1[/] ([bold]config[/]) để nhập username & API token.",
        )
    diag = diagnose_resume_state(results_dir)
    if not diag.get("has_run"):
        if data_type == "slice":
            return (
                "Sẵn sàng chạy Data cắt (data_slice)",
                "Đang chọn [bold yellow]data_slice[/] (đã cắt sẵn, bỏ qua Stage 1 & 2). "
                "Bấm [bold yellow]4c[/] (chạy [bold]Stage 3: D[/]) hoặc [bold yellow]6[/] ([bold]run-all[/]: D ➔ Export) — hoặc bấm [bold cyan]d[/] để đổi sang data_original.",
            )
        return (
            "Sẵn sàng bắt đầu Pipeline (data_original)",
            "Đang chọn [bold yellow]data_original[/] (chạy từ đầu đến cuối). Bấm [bold yellow]4a[/] (chỉ chạy [bold]Stage 1: Q[/]) "
            "hoặc [bold yellow]6[/] ([bold]run-all[/]: chạy liền Q ➔ Joern ➔ D ➔ Export) — hoặc bấm [bold cyan]d[/] để đổi sang data_slice.",
        )
    pending = diag.get("pending_stages") or []
    run_dt = diag.get("data_type", "original")
    if diag.get("completed_all"):
        return (
            "✔ Pipeline đã hoàn tất",
            "Tất cả mẫu của lượt gần nhất đã được phân loại. Bấm [bold yellow]7[/] ([bold]report[/]) để xem bảng điểm, "
            "[bold yellow]8[/] ([bold]inspect[/]) để soi chi tiết, hoặc [bold yellow]6[/] để chạy tập/chế độ khác.",
        )
    if run_dt != data_type:
        if data_type == "slice":
            return (
                "Đang ở data_slice (lượt cũ là data_original)",
                f"Lượt gần nhất dùng [bold]data_{run_dt}[/] ({diag['reason']}).\n"
                "Bấm [bold yellow]4c[/] / [bold yellow]6[/] để chạy [bold]data_slice[/] (chỉ Stage D), "
                "bấm [bold green]r[/] ([bold]resume[/]) để chạy tiếp lượt cũ, hoặc [bold cyan]d[/] để đổi lại data_original.",
            )
        return (
            "Đang ở data_original (lượt cũ là data_slice)",
            f"Lượt gần nhất dùng [bold]data_{run_dt}[/] ({diag['reason']}).\n"
            "Bấm [bold yellow]4a[/] / [bold yellow]6[/] để chạy [bold]data_original[/], "
            "hoặc [bold green]r[/] ([bold]resume[/]) để chạy tiếp lượt data_slice cũ.",
        )
    if pending == ["joern", "d"]:
        return (
            "Tiếp nối: Đã xong Stage 1 (Q) ➔ Chờ Stage 2 (Joern)",
            f"{diag['reason']}\nBấm [bold yellow]4b[/] (chạy tiếp [bold]Stage 2: Joern[/]) "
            "hoặc [bold green]r[/] ([bold]resume[/]) để chạy nối Joern ➔ D.",
        )
    if pending == ["d"]:
        return (
            "Tiếp nối: Chờ Stage 3 (D)",
            f"{diag['reason']}\nBấm [bold yellow]4c[/] (chạy [bold]Stage 3: D[/]) "
            "hoặc [bold green]r[/] ([bold]resume[/]) để chấm điểm các slice.",
        )
    return (
        "Phát hiện lượt chạy còn dở / có lỗi",
        f"{diag['reason']}\nBấm [bold green]r[/] ([bold]resume[/]) để chạy nối tiếp, "
        "[bold yellow]8[/] ([bold]inspect[/]) để xem query/slice, hoặc [bold yellow]9[/] ([bold]trace[/]) để xem nguyên nhân lỗi.",
    )


def _status_summary(results_dir: Path) -> dict:
    cfg = load_config().get("kaggle", {})
    user = str(cfg.get("username", "")).strip()
    key = str(cfg.get("key", "")).strip()
    kernel = resolve_kernel(None, results_dir / "kaggle/connection.json")
    bundle = str(cfg.get("bundle_dataset", "")).strip()
    ckpt = str(cfg.get("checkpoint_dataset", "")).strip()
    nb_target = current_notebook_target()
    catalog = discover_data_catalog(ROOT / "data")
    data_type = nb_target.get("data_type", "original")
    if not catalog.get(data_type, {}).get("exists"):
        avail_dt = available_data_types(ROOT / "data")
        if avail_dt:
            data_type = avail_dt[0]
    cat_entry = catalog.get(data_type, catalog["original"])
    ds_list = nb_target["datasets"]
    ds_text = ", ".join(ds_list) if ds_list else "Chưa chọn"
    if ds_list and len(ds_list) == len(cat_entry["dataset_order"]) and len(ds_list) > 1:
        ds_text = f"Tất cả {len(ds_list)} tập ({', '.join(ds_list)})"
    st_text = " → ".join(s.upper() for s in (nb_target.get("stages") or cat_entry["default_stages"]))
    if nb_target.get("limit"):
        st_text += f"  (limit={nb_target['limit']})"
    if nb_target.get("auto_resume"):
        st_text += "  [AUTO_RESUME]"
    bundle_sync_text = "Sẵn sàng"
    try:
        from build_bundle import check_bundle
        b_info = check_bundle()
        if not b_info.get("exists"):
            bundle_sync_text = "Chưa đóng gói ZIP (gõ build)"
        else:
            bundle_sync_text = "Đồng bộ ✔" if b_info["workspace_in_sync"] else "Cần đóng gói lại (gõ build)"
    except Exception:
        pass
    has_auth = bool(user and not user.startswith("YOUR_") and key and not key.startswith("YOUR_"))
    git_id = get_git_identity_info(ROOT, load_config())
    return {
        "has_auth": has_auth,
        "username": user if user and not user.startswith("YOUR_") else "Chưa đăng nhập",
        "key_masked": _mask_token(key),
        "kernel": kernel or "Chưa cấu hình (bấm 1)",
        "bundle": bundle if bundle and not bundle.startswith("YOUR_") else "Tự tạo theo tài khoản",
        "bundle_sync": bundle_sync_text,
        "checkpoint": ckpt if ckpt and not ckpt.startswith("YOUR_") else "Tắt",
        "data_type": data_type,
        "catalog": catalog,
        "target_datasets": ds_text,
        "target_stages": st_text,
        "latest_summary": _latest_summary_line(results_dir),
        "auto_sync": get_auto_sync_github(load_config()),
        "git_id": git_id,
    }


def _render_dashboard(console, results_dir: Path) -> None:
    info = _status_summary(results_dir)
    git_id = info["git_id"]
    if git_id["is_git_repo"]:
        id_plain = f"{git_id['effective_name'] or '(unset)'} <{git_id['effective_email'] or '(unset)'}> ({git_id['scope']})"
        commit_plain = f"{git_id['last_hash']} · {git_id['last_author_name']} <{git_id['last_author_email']}>" if git_id["last_hash"] else "-"
    else:
        id_plain = "Không phải Git repo"
        commit_plain = "-"

    data_type = info["data_type"]
    catalog = info["catalog"]
    hint_title, hint_body = _next_step_hint(results_dir, info["has_auth"], data_type=data_type)

    if not HAS_RICH:
        print("\n[LLMxCPG — Bảng điều khiển]")
        print(f"Kaggle     : {info['username']} ({info['key_masked']}) | Notebook: {info['kernel']}")
        print(f"Loại Data  : {catalog[data_type]['folder']} ({catalog[data_type]['label']})")
        print(f"Mục tiêu   : {info['target_datasets']} | Stage: {info['target_stages']}")
        print(f"Gói ZIP    : {info['bundle_sync']}")
        print(f"Commit ID  : {id_plain} | Gần nhất: {commit_plain}")
        print(f"Kết quả    : {info['latest_summary']}")
        print(f"Gợi ý      : {hint_title} -> {hint_body}")
        stage_line = (
            "2. CHẠY PIPELINE KAGGLE   : d=đổi data, 4a=stage-q, 4b=stage-joern, 4c=stage-d, 5=pull, 6=run-all, r=resume\n"
            if data_type == "original"
            else "2. CHẠY PIPELINE KAGGLE   : d=đổi data, 4c=stage-d, 5=pull, 6=run-all(D->Export), r=resume [4a/4b khóa ở data_slice]\n"
        )
        print("1. THIẾT LẬP & MÔI TRƯỜNG : 1=config, 2=status, 3=deps, f=flow\n"
              + stage_line
              + "3. BÁO CÁO & KIỂM TRA     : 7=report, 8=inspect, 9=trace/audit, ds=datasets\n"
              "4. GIT & ĐỒNG BỘ GITHUB   : 10=identity, 11=sync, remote, watch\n"
              "5. DỌN DẸP & ĐẶT LẠI      : 12=clean, 13=reset | Tiện ích: build, runs, menu, clear, help, 0=exit")
        return

    status_table = Table.grid(padding=(0, 2))
    status_table.add_column(style="bold cyan", justify="right")
    status_table.add_column(style="white")
    auth_str = f"{info['username']}  ({info['key_masked']})" if info["has_auth"] else "[yellow]Chưa đăng nhập — bấm '1' (config) để thiết lập[/]"
    status_table.add_row("Tài khoản Kaggle:", auth_str)
    status_table.add_row("Notebook chạy:", info["kernel"])
    dt_badge = "[bold green]data_original[/] [dim](Q ➔ Joern ➔ D ➔ Export)[/]" if data_type == "original" else "[bold yellow]data_slice[/] [dim](chỉ Stage 3 D ➔ Export)[/]"
    status_table.add_row("Chế độ dữ liệu:", f"{dt_badge}  [dim](bấm 'd' để đổi)[/]")
    avail_notes = []
    for dt_k in ("original", "slice"):
        ce = catalog[dt_k]
        if ce["exists"]:
            lbl_col = "green" if dt_k == "original" else "yellow"
            avail_notes.append(f"[{lbl_col}]{ce['folder']}:[/] {', '.join(ce['dataset_order'])} ({ce['total_records']} mẫu)")
    if avail_notes:
        status_table.add_row("Thư mục data/:", "\n".join(avail_notes))
    status_table.add_row("Tập TEST / Stage:", f"{info['target_datasets']}  |  [green]{info['target_stages']}[/]")
    status_table.add_row("Gói dữ liệu ZIP:", f"{info['bundle_sync']}  [dim](Input: {info['bundle']})[/]")
    if git_id["is_git_repo"]:
        gh_tag = f" | gh={git_id['gh_active_user']}" if git_id["gh_active_user"] else ""
        if git_id["mismatch_reasons"]:
            status_table.add_row("Danh tính Commit:", f"[bold yellow]⚠ {id_plain}[/]{gh_tag}")
        else:
            status_table.add_row("Danh tính Commit:", f"[bold green]✔ {id_plain}[/]{gh_tag}")
        if git_id["last_hash"]:
            dirty_tag = f" [yellow]({git_id['dirty_count']} dirty)[/]" if git_id["dirty_count"] else " [green](sạch)[/]"
            unpushed_tag = f" [magenta]({git_id['unpushed_count']} chưa push)[/]" if git_id.get("unpushed_count") else ""
            status_table.add_row("Commit gần nhất:", f"[cyan]{git_id['last_hash']}[/] · {git_id['last_author_name']} [dim]<{git_id['last_author_email']}>[/]{dirty_tag}{unpushed_tag}")
    sync_tag = "[green]ON[/] [dim](sau build/push/pull/report)[/]" if info["auto_sync"] else "[yellow]OFF[/]"
    status_table.add_row("Auto-Sync GitHub:", sync_tag)
    status_table.add_row("Kết quả gần nhất:", info["latest_summary"])
    subtitle_txt = (
        "[dim]data_original: Stage 1 (Q) ➔ Stage 2 (Joern) ➔ Stage 3 (D) ➔ Stage 4 (Export)[/]"
        if data_type == "original"
        else "[dim]data_slice: Stage 3 (D) ➔ Stage 4 (Export)  |  Bỏ qua Stage 1 & 2[/]"
    )
    console.print(Panel(status_table, title="[bold green]LLMxCPG — Bảng điều khiển Kaggle[/]",
                        subtitle=subtitle_txt,
                        border_style="cyan", box=box.ROUNDED))

    console.print(Panel(hint_body, title=f"[bold yellow]{hint_title}[/]", border_style="yellow", box=box.ROUNDED))

    if data_type == "original":
        stage_menu = (
            "  [bold yellow]d[/]  hoặc [bold white]data[/]        : Đổi loại dữ liệu ([green]data_original[/] ↔ [yellow]data_slice[/])\n"
            "  [bold yellow]4a[/] hoặc [bold white]stage-q[/]     : [Stage 1] Văn bản nguồn (.c/.cpp) ➔ LLMxCPG-Q sinh CPGQL\n"
            "  [bold yellow]4b[/] hoặc [bold white]stage-joern[/] : [Stage 2] Nguồn + CPGQL ➔ Joern dựng CPG & cắt Slice\n"
            "  [bold yellow]4c[/] hoặc [bold white]stage-d[/]     : [Stage 3] Từng Slice ➔ LLMxCPG-D chấm logits No/Yes\n"
            "  [bold yellow]5[/]  hoặc [bold white]pull[/]        : [Stage 4] Kéo kết quả Kaggle về máy (gộp max P theo file)\n"
            "  [bold yellow]6[/]  hoặc [bold white]run-all[/]     : Chạy liền mạch Q ➔ Joern ➔ D ➔ Export trên Kaggle\n"
            "  [bold yellow]r[/]  hoặc [bold white]resume[/]      : Chẩn đoán stage còn dở & đẩy chạy tiếp (AUTO_RESUME)\n\n"
        )
    else:
        stage_menu = (
            "  [bold yellow]d[/]  hoặc [bold white]data[/]        : Đổi loại dữ liệu ([yellow]data_slice[/] ↔ [green]data_original[/])\n"
            "  [dim]4a / stage-q           : [Khóa ở data_slice — đã cắt sẵn, không chạy Stage 1 Q][/]\n"
            "  [dim]4b / stage-joern       : [Khóa ở data_slice — đã cắt sẵn, không chạy Stage 2 Joern][/]\n"
            "  [bold yellow]4c[/] hoặc [bold white]stage-d[/]     : [Stage 3] Đọc thẳng Slice trong data_slice ➔ LLMxCPG-D chấm Yes/No\n"
            "  [bold yellow]5[/]  hoặc [bold white]pull[/]        : [Stage 4] Kéo kết quả Kaggle về máy (gộp max P theo file)\n"
            "  [bold yellow]6[/]  hoặc [bold white]run-all[/]     : Chạy trọn luồng data_slice: Stage 3 (D) ➔ Stage 4 (Export)\n"
            "  [bold yellow]r[/]  hoặc [bold white]resume[/]      : Chẩn đoán tiến độ Stage D & đẩy chạy tiếp (AUTO_RESUME)\n\n"
        )

    menu_text = (
        "[bold cyan]1. THIẾT LẬP & MÔI TRƯỜNG[/]\n"
        "  [bold yellow]1[/]  hoặc [bold white]config[/]      : Đăng nhập Kaggle, đổi Kernel/Dataset, build ZIP & Reset\n"
        "  [bold yellow]2[/]  hoặc [bold white]status[/]      : Dashboard tổng quan (Môi trường, Git, Data, Stage, Kết quả)\n"
        "  [bold yellow]3[/]  hoặc [bold white]deps[/]        : Kiểm tra thư viện Python / Git còn thiếu & tự động cài\n"
        "  [bold yellow]f[/]  hoặc [bold white]flow[/]        : Sơ đồ luồng dữ liệu LLMxCPG (data_original & data_slice)\n\n"
        "[bold cyan]2. CHẠY PIPELINE TRÊN KAGGLE[/]\n"
        + stage_menu +
        "[bold cyan]3. BÁO CÁO & KIỂM TRA KẾT QUẢ[/]\n"
        "  [bold yellow]7[/]  hoặc [bold white]report[/]      : Bảng Precision / Recall / F1 / FPR / Coverage & xuất MD\n"
        "  [bold yellow]8[/]  hoặc [bold white]inspect[/]     : Soi chi tiết Code gốc, Query (Q), Slice (Joern), Logits (D)\n"
        "  [bold yellow]9[/]  hoặc [bold white]trace[/]       : Trace log lỗi (q_error/no_paths) & audit SHA-256\n"
        "  [bold yellow]ds[/] hoặc [bold white]datasets[/]    : Đặc tính PrimeVul / SVEN / ReposVul, lý do chọn & độ phù hợp\n\n"
        "[bold cyan]4. GIT & ĐỒNG BỘ GITHUB[/]\n"
        "  [bold yellow]10[/] hoặc [bold white]identity[/]    : Xem / đổi danh tính Git Commit (--local, lịch sử, gh)\n"
        "  [bold yellow]11[/] hoặc [bold white]sync[/]        : Xem file chưa push, kiểm tra remote & đẩy lên GitHub\n"
        "  [bold yellow]remote[/]              : Kiểm tra commit/nhánh mới trên remote & Fetch / Merge / Pull\n"
        "  [bold yellow]watch[/]               : Theo dõi remote ngầm 20s/lần (gõ 'watch now/on/off')\n\n"
        "[bold cyan]5. DỌN DẸP & ĐẶT LẠI[/]\n"
        "  [bold yellow]12[/] hoặc [bold white]clean[/]       : Xem danh sách lượt chạy (runs), dọn trùng & xóa chọn lọc\n"
        "  [bold yellow]13[/] hoặc [bold white]reset[/]       : Xóa cấu hình Kaggle & metadata sạch trước khi đẩy GitHub\n\n"
        "[dim]TIỆN ÍCH:[/] [cyan]check[/] (preflight) | [cyan]build[/] | [cyan]runs[/] | [cyan]reload[/] (chạy lại CLI) | [cyan]menu[/] | [cyan]clear[/] | [cyan]help[/] | [cyan]0[/]/[cyan]exit[/]"
    )
    console.print(Panel(
        menu_text,
        title="[bold cyan]Menu Điều Khiển (Chọn 1-13, d, f, 4a-4c, r, ds hoặc gõ tên lệnh)[/]",
        box=box.ROUNDED,
        border_style="cyan",
    ))


def _render_dataset_picker(console, data_type: str) -> dict:
    catalog = discover_data_catalog(ROOT / "data")
    entry = catalog[data_type]
    order = entry["dataset_order"]
    if not order:
        raise FileNotFoundError(f"Không có file dataset nào trong data/{entry['folder']}/")
    all_key = str(len(order) + 1)
    if not HAS_RICH:
        items = [
            f"{i}={ds} ({entry['datasets'][ds]['unique_sources']} src / {entry['datasets'][ds]['records']} rec)"
            for i, ds in enumerate(order, 1)
        ]
        if len(order) > 1:
            items.append(f"{all_key}=tất cả ({entry['total_unique_sources']} src / {entry['total_records']} rec)")
        print(f"Chọn dataset trong data/{entry['folder']}/: " + ", ".join(items))
        return entry
    ds_table = Table(
        title=f"Chọn Tập Dataset Trong data/{entry['folder']}/ ({'Data gốc' if data_type == 'original' else 'Data cắt sẵn'})",
        box=box.ROUNDED,
        header_style="bold cyan",
    )
    ds_table.add_column("Phím", style="bold yellow", width=6, justify="center")
    ds_table.add_column("Dataset", style="bold white")
    ds_table.add_column("File nguồn", justify="right", style="green")
    ds_table.add_column("Bản ghi / Slice", justify="right", style="cyan")
    ds_table.add_column("Tên file", style="dim")
    for idx, ds_name in enumerate(order, 1):
        spec = entry["datasets"][ds_name]
        ds_table.add_row(str(idx), ds_name, str(spec["unique_sources"]), str(spec["records"]), spec["file_name"])
    if len(order) > 1:
        ds_table.add_row(all_key, f"Tất cả ({len(order)} tập)", str(entry["total_unique_sources"]), str(entry["total_records"]), f"Chạy tuần tự trong {entry['folder']}")
    console.print(ds_table)
    return entry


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
    sections = [
        (
            "1. Thiết lập & Môi trường",
            [
                ("1", "config", "Đăng nhập Kaggle, đổi Kernel/Dataset, build ZIP & Reset"),
                ("2", "status", "Xem tổng quan môi trường, Git commit, 4 Stage và kết quả"),
                ("3", "deps", "Kiểm tra thư viện Python / Git còn thiếu & tự động cài"),
                ("f", "flow", "Vẽ sơ đồ luồng dữ liệu đầu vào / đầu ra từng Stage"),
                ("-", "build", "Đóng gói lại data/llmxcpg_full_pipeline_bundle.zip"),
            ],
        ),
        (
            "2. Chạy Pipeline trên Kaggle",
            [
                ("d", "data", "Đổi chế độ thư mục data (data_original ↔ data_slice)"),
                ("4a", "stage-q", "Stage 1: LLMxCPG-Q sinh / sửa truy vấn CPGQL [chỉ data_original]"),
                ("4b", "stage-joern", "Stage 2: Joern dựng CPG và cắt Backward Slice [chỉ data_original]"),
                ("4c", "stage-d", "Stage 3: LLMxCPG-D chấm xác suất & nhãn theo γ [original & slice]"),
                ("5", "pull", "Stage 4: Theo dõi Kaggle hoặc nhập _export.zip về máy"),
                ("6", "run-all", "Chạy trọn luồng theo loại data (original: Q➔J➔D; slice: D)"),
                ("r", "resume", "Chẩn đoán stage còn dở, bật AUTO_RESUME và chạy tiếp"),
            ],
        ),
        (
            "3. Báo cáo & Kiểm tra kết quả",
            [
                ("7", "report", "Hiện bảng kết quả & xuất results/RESULTS_SUMMARY.md"),
                ("8", "inspect", "Soi Code gốc, Query (Q), Slice (Joern), Logits (D) từng mẫu"),
                ("9", "trace / audit", "Quét log lỗi (q_error, no_paths) & kiểm tra SHA-256"),
                ("ds", "datasets", "Đặc tính PrimeVul / SVEN / ReposVul, lý do chọn & độ phù hợp"),
            ],
        ),
        (
            "4. Git & Đồng bộ GitHub",
            [
                ("10", "identity", "Xem / đổi Author Git commit (--local, lịch sử, switch gh)"),
                ("11", "sync", "Xem file chưa push, kiểm tra remote & commit/push lên GitHub"),
                ("-", "remote / fetch", "Kiểm tra commit/nhánh mới trên remote & Fetch / Merge / Pull"),
                ("-", "watch", "Theo dõi remote ngầm 20s/lần (watch now/on/off/<giây>)"),
            ],
        ),
        (
            "5. Dọn dẹp & Đặt lại",
            [
                ("12", "clean / runs", "Xem các lượt đã tải, dọn bản trùng hoặc xóa chọn lọc"),
                ("13", "reset", "Xóa cấu hình Kaggle & metadata sạch trước khi đẩy GitHub"),
            ],
        ),
        (
            "6. Điều hướng Terminal",
            [
                ("m", "menu", "Hiện lại bảng điều khiển & menu chính"),
                ("c", "clear", "Xóa màn hình terminal & vẽ lại banner"),
                ("-", "reload", "Thoát phiên cũ & khởi động lại python cli.py"),
                ("h", "help / ?", "Hiển thị bảng hướng dẫn lệnh này"),
                ("0", "exit / q", "Thoát khỏi giao diện LLMxCPG"),
            ],
        ),
    ]

    if not HAS_RICH or console is None:
        print("\n=== HƯỚNG DẪN LỆNH LLMxCPG ===")
        for title, items in sections:
            print(f"\n[{title}]")
            for key, cmd, desc in items:
                key_lbl = f"{key:<3}" if key != "-" else "   "
                print(f"  {key_lbl} {cmd:<15} : {desc}")
        return

    tbl = Table(
        title="[bold cyan]HƯỚNG DẪN LỆNH LLMxCPG[/]",
        box=box.ROUNDED,
        header_style="bold cyan",
        border_style="cyan",
        expand=False,
    )
    tbl.add_column("Nhóm", style="bold cyan", width=22)
    tbl.add_column("Phím", style="bold yellow", width=6, justify="center")
    tbl.add_column("Lệnh", style="bold white", width=16)
    tbl.add_column("Mô tả chức năng", style="white")
    for idx, (title, items) in enumerate(sections):
        if idx > 0:
            tbl.add_section()
        short_title = title.split(". ", 1)[1] if ". " in title else title
        for row_i, (key, cmd, desc) in enumerate(items):
            tbl.add_row(
                short_title if row_i == 0 else "",
                key if key != "-" else "",
                cmd,
                desc,
            )
    console.print(tbl)


def _show_latest_results(results_dir: Path, console=None) -> None:
    runs = discover_runs(results_dir)
    if len(runs) > 1:
        if HAS_RICH and console is not None:
            tbl = Table(title="Chọn Phiên Bản Kết Quả Để Xem Report", box=box.ROUNDED, header_style="bold cyan")
            tbl.add_column("#", style="bold yellow", justify="right", width=4)
            tbl.add_column("Lượt chạy / Stamp", style="bold white")
            tbl.add_column("Mode", justify="center", width=9)
            tbl.add_column("Dataset", style="cyan")
            tbl.add_column("Trạng thái", justify="center", width=13)
            tbl.add_column("OK/Tổng", justify="right", width=9)
            tbl.add_column("F1", justify="right", width=8)
            for r in runs:
                st = r["status"]
                st_str = f"[green]{st}[/]" if st == "FINISHED" else (f"[yellow]{st}[/]" if st == "WITH_GAPS" else f"[red]{st}[/]")
                f1_str = "N/A" if r.get("f1") is None else f"{r['f1']:.2%}"
                tbl.add_row(str(r["index"]), r["stamp"], r["data_type"], ", ".join(r["datasets"]), st_str, f"{r['classified']}/{r['planned']}", f1_str)
            console.print(tbl)
        else:
            print("\n=== CHỌN PHIÊN BẢN KẾT QUẢ XEM REPORT ===")
            for r in runs:
                f1_str = "N/A" if r.get("f1") is None else f"{r['f1']:.2%}"
                print(f"  #{r['index']}: {r['stamp']} [{r['data_type']}] {','.join(r['datasets'])} | {r['status']} | {r['classified']}/{r['planned']} | F1={f1_str}")
        print("  Enter / all = In tổng hợp đầy đủ (tách Original & Slice) | số # = Xem riêng 1 lượt | o / s = Lọc mode | 0 = Hủy")
        raw = _ask("Chọn phiên bản report", default="").strip().lower()
        if raw in ("0", "q", "back", "cancel"):
            return
        if raw in ("o", "original", "orig"):
            print_combined_report(results_dir, data_type="original")
            return
        if raw in ("s", "slice"):
            print_combined_report(results_dir, data_type="slice")
            return
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(runs):
                print_combined_report(results_dir, run_idx=idx)
                return
            print(f"✘ Số thứ tự #{idx} không hợp lệ (chỉ có 1..{len(runs)}).")
            return
    if print_combined_report(results_dir) == 0:
        auto_sync_github("update evaluation report")


def _confirm_dataset_switch(
    console,
    results_dir: Path,
    new_datasets: list[str],
    ckpt_ds: str,
    new_data_type: str = "original",
    is_continuation: bool = False,
) -> bool:
    """Warn before pushing when incomplete runs exist on disk or a previous unpulled target is active."""
    runs = discover_runs(results_dir)
    incomplete_runs = [r for r in runs if r["status"] == "INCOMPLETE"]
    other_incomplete = [r for r in incomplete_runs if set(r["datasets"]) != set(new_datasets) or r["data_type"] != new_data_type]
    same_incomplete = [r for r in incomplete_runs if r not in other_incomplete] if not is_continuation else []
    target_incomplete = same_incomplete + other_incomplete

    prev_target = current_notebook_target()
    prev_ds = prev_target.get("datasets") or []
    prev_dt = prev_target.get("data_type", "original")
    pushed_before = (results_dir / "kaggle/connection.json").is_file()
    target_changed = bool(pushed_before and prev_ds and (set(prev_ds) != set(new_datasets) or prev_dt != new_data_type))
    has_prev_run = any(set(r["datasets"]) == set(prev_ds) and r["data_type"] == prev_dt for r in runs) if prev_ds else True

    if not target_incomplete and (not target_changed or has_prev_run):
        return True

    lines: list[str] = []
    if target_incomplete:
        lines.append("[bold yellow]Phát hiện lượt chạy trước vẫn CHƯA HOÀN TẤT toàn bộ stage (INCOMPLETE):[/]")
        for r in target_incomplete[:5]:
            lines.append(f"  • #{r['index']} [cyan]{r['data_type']}: {', '.join(r['datasets'])}[/] ({r['stamp']}): {r['stages']} [{r['status']}]")
    if target_changed and not has_prev_run:
        lines.append(
            f"• Notebook Kaggle trước đó đang trỏ tới [cyan]{prev_dt}: {', '.join(prev_ds)}[/] "
            f"(Stage: {' → '.join(prev_target.get('stages') or VALID_STAGES)}) nhưng bạn chưa kéo kết quả về máy."
        )
    if ckpt_ds and (other_incomplete or target_changed):
        lines.append(
            f"\n[bold]Cơ chế Checkpoint ({ckpt_ds}):[/] mỗi lần push tạo version mới chỉ giữ 1 file "
            "[white]checkpoint_latest.zip[/] ở bản mới nhất — chạy cấu hình khác sẽ [yellow]ghi đè[/] "
            "checkpoint tự động của cấu hình cũ trên Kaggle."
        )
    lines.append(
        "\n[bold]Khuyên dùng:[/] Hoàn tất pipeline (bằng [cyan]r[/] resume) / [cyan]5[/] (pull), hoặc xóa lượt dở để giữ data sạch trước khi đẩy bản mới."
    )

    if HAS_RICH and console is not None:
        console.print(Panel("\n".join(lines), title="[bold yellow]⚠ KIỂM TRA LƯỢT CHẠY DỞ TRƯỚC KHI PUSH[/]", box=box.ROUNDED, border_style="yellow"))
    else:
        import re
        print("\n[⚠ KIỂM TRA LƯỢT CHẠY DỞ TRƯỚC KHI PUSH]")
        for ln in lines:
            print(re.sub(r"\[/?[^\]]+\]", "", ln))

    print("  1. Hủy & quay lại menu (dùng 'r' resume / '5' pull để chạy tiếp bản cũ — Khuyên dùng)")
    if target_incomplete:
        print("  2. Xóa các lượt chạy dở (INCOMPLETE) cho sạch rồi đẩy bản mới")
        print("  3. Giữ nguyên kết quả trên máy & vẫn đẩy bản mới")
        ans = _ask("Chọn thao tác", default="1").strip()
        if ans == "2":
            idxs = [r["index"] for r in target_incomplete]
            clean_results(results_dir, mode="runs", run_indices=idxs)
            return True
        return ans == "3"

    print("  2. Vẫn đẩy bản mới")
    ans = _ask("Chọn thao tác", default="1").strip()
    return ans == "2"


def _parse_dataset_choice(raw: str, data_type: str) -> list[str]:
    catalog = discover_data_catalog(ROOT / "data")
    order = catalog[data_type]["dataset_order"]
    preset = {str(i): [name] for i, name in enumerate(order, 1)}
    if len(order) > 1:
        preset[str(len(order) + 1)] = list(order)
    cleaned = raw.strip().lower()
    if cleaned in preset:
        return preset[cleaned]
    chosen = [tok for tok in cleaned.replace(",", " ").split() if tok in order]
    if chosen and len(set(chosen)) == len(chosen):
        return chosen
    raise ValueError(f"Dataset không hợp lệ cho {catalog[data_type]['folder']}: '{raw}'. Chọn 1-{len(preset)} hoặc tên trong {order}.")


def _switch_data_mode_flow(console) -> str:
    catalog = discover_data_catalog(ROOT / "data")
    cur_dt = current_notebook_target().get("data_type", "original")
    print("\nChọn loại thư mục data hiện tại:")
    print(f"  1. data_original : {catalog['original']['label']} [{', '.join(catalog['original']['dataset_order']) or 'trống'}]")
    print(f"  2. data_slice    : {catalog['slice']['label']} [{', '.join(catalog['slice']['dataset_order']) or 'trống'}]")
    default_idx = "1" if cur_dt == "original" else "2"
    pick = _ask("Chọn loại data (1 hoặc 2)", default=default_idx).strip().lower()
    chosen = "original" if pick in ("1", "original", "data_original") else ("slice" if pick in ("2", "slice", "data_slice") else "")
    if not chosen:
        raise ValueError(f"Lựa chọn không hợp lệ: '{pick}'. Chọn 1 (data_original) hoặc 2 (data_slice).")
    entry = catalog[chosen]
    if not entry["exists"]:
        raise FileNotFoundError(f"Thư mục data/{entry['folder']}/ hiện không có file dataset JSON nào.")
    cur_ds = current_notebook_target().get("datasets") or []
    kept = [d for d in cur_ds if d in entry["datasets"]]
    new_ds = kept or [entry["dataset_order"][0]]
    new_stages = list(DEFAULT_STAGES_BY_DATA_TYPE[chosen])
    configure_notebook(data_type=chosen, datasets=new_ds, stages=new_stages)
    print(f"✔ Đã chuyển sang {entry['folder']} (Stages hợp lệ: {' → '.join(s.upper() for s in new_stages)} | Dataset: {', '.join(new_ds)})")
    return chosen


def _push_stages_flow(console, handlers: dict, stages: list[str] | None, default_resume: bool | None = None,
                      results_dir: Path | None = None, data_type: str | None = None) -> None:
    from src.kaggle_pull import render_kaggle_prereqs
    results_dir = results_dir or (ROOT / "results")
    catalog = discover_data_catalog(ROOT / "data")
    eff_dt = data_type or current_notebook_target().get("data_type", "original")
    if not catalog.get(eff_dt, {}).get("exists"):
        avail_dt = available_data_types(ROOT / "data")
        if not avail_dt:
            raise FileNotFoundError("Không tìm thấy dataset nào trong data/data_original hoặc data/data_slice.")
        eff_dt = avail_dt[0]

    if stages is None:
        stages = list(DEFAULT_STAGES_BY_DATA_TYPE[eff_dt])
    elif any(s not in ALLOWED_STAGES_BY_DATA_TYPE[eff_dt] for s in stages):
        print(f"\n⚠ Data cắt ({catalog[eff_dt]['folder']}) đã cắt sẵn nên chỉ chạy được Stage 3 (D) trở về sau, không chạy {stages}.")
        if catalog["original"]["exists"] and _ask_yes_no("Chuyển sang chế độ data_original để chạy stage này?", default=True):
            eff_dt = "original"
            configure_notebook(data_type="original", datasets=[catalog["original"]["dataset_order"][0]], stages=stages)
        else:
            print("Đã hủy; hãy chọn '4c' (stage-d), '6' (run-all cho data_slice) hoặc bấm 'd' để đổi loại data.")
            return

    cfg_k = load_config().get("kaggle", {})
    ckpt_ds = str(cfg_k.get("checkpoint_dataset", "")).strip()
    if ckpt_ds.startswith("YOUR_"):
        ckpt_ds = ""
    render_kaggle_prereqs(stages, ckpt_ds or None, data_type=eff_dt)

    print("Đang kiểm tra Dataset đầu vào & Checkpoint trên Kaggle...")
    report = handlers["setup_datasets"]()
    for k, v in report.items():
        print(f"  - {k}: {v}")
    _render_dataset_picker(console, eff_dt)
    ds_pick = _ask("Chọn dataset (số hoặc tên)", default="1")
    datasets = _parse_dataset_choice(ds_pick, eff_dt)
    validate_data_selection(eff_dt, datasets, stages, ROOT / "data")
    if not _confirm_dataset_switch(
        console,
        results_dir,
        datasets,
        ckpt_ds,
        new_data_type=eff_dt,
        is_continuation=bool(default_resume),
    ):
        print("Đã hủy đẩy lên Kaggle; bạn có thể chọn 'r' (resume) hoặc '5' (pull) cho lượt cũ.")
        return

    lim_raw = _ask("Giới hạn số mẫu test nhanh mỗi dataset (Enter = toàn bộ)", default="").strip()
    if lim_raw:
        if not lim_raw.isdigit() or int(lim_raw) <= 0:
            raise ValueError("Giới hạn số mẫu phải là số nguyên dương (hoặc bỏ trống để chạy toàn bộ).")
        limit = int(lim_raw)
    else:
        limit = None
    auto_res_default = (eff_dt == "original" and stages[0] != "q") if default_resume is None else default_resume
    auto_resume = _ask_yes_no("Bật AUTO_RESUME từ checkpoint gắn kèm?", default=auto_res_default)

    rc = handlers["push"](
        data_type=eff_dt,
        datasets=datasets,
        stages=stages,
        auto_resume=auto_resume,
        retry_q_errors=False,
        limit=limit,
        clear_limit=(limit is None),
        dry_run=False,
    )
    if rc == 0:
        ans = _ask("Nhấn [Enter] sau khi đã bật chạy trên Kaggle để theo dõi & tự kéo về (gõ 'n' để về menu)", default="").strip().lower()
        if ans not in ("n", "no", "q"):
            handlers["pull"](wait=True)


def _do_resume_wizard(handlers: dict, results_dir: Path) -> None:
    runs = discover_runs(results_dir)
    avail_ds = sorted({d for r in runs for d in r["datasets"]})
    target_ds = None
    if len(avail_ds) > 1:
        raw_ds = _ask(f"Chọn dataset để resume ({', '.join(avail_ds)}; Enter = lượt mới nhất)", default="").strip().lower()
        if raw_ds in avail_ds:
            target_ds = raw_ds
    diag = diagnose_resume_state(results_dir, dataset=target_ds)
    if not diag.get("has_run"):
        print(diag["reason"])
        return
    data_type = diag.get("data_type", "original")
    print(f"\nChẩn đoán lần chạy gần nhất ({diag['run_dir']}) [data_{data_type}]:")
    for st_name, st_detail in diag["stages_done"].items():
        print(f"  • Stage {st_name.upper():<5}: {st_detail}")
    print(f"  → {diag['reason']}")

    allowed_st = ALLOWED_STAGES_BY_DATA_TYPE[data_type]
    default_stages = diag["pending_stages"] or list(DEFAULT_STAGES_BY_DATA_TYPE[data_type])
    raw_st = _ask(f"Stage chạy tiếp (cho phép: {' '.join(allowed_st)})", default=" ".join(default_stages)).strip().lower()
    stages = [s for s in raw_st.split() if s in allowed_st] or default_stages
    from src.kaggle_pull import render_kaggle_prereqs
    ckpt_ds = str(load_config().get("kaggle", {}).get("checkpoint_dataset", "")).strip()
    if ckpt_ds.startswith("YOUR_"):
        ckpt_ds = ""
    render_kaggle_prereqs(stages, ckpt_ds or None, title="LƯU Ý TRƯỚC KHI RESUME TRÊN KAGGLE", data_type=data_type)
    retry_q = False
    if "q" in stages and diag.get("q_errors", 0) > 0:
        retry_q = _ask_yes_no(f"Thử chạy lại {diag['q_errors']} mẫu bị q_error?", default=False)
    rc = handlers["resume"](dataset=target_ds, stages=stages, retry_q_errors=retry_q, limit=None, dry_run=False)
    if rc == 0:
        ans = _ask("Nhấn [Enter] sau khi bật chạy trên Kaggle để theo dõi & tự kéo về (gõ 'n' để về menu)", default="").strip().lower()
        if ans not in ("n", "no", "q"):
            handlers["pull"](wait=True)


def _do_trace_audit_submenu() -> None:
    print("\nChẩn đoán & Đối chiếu:")
    print("  1. Trace log tiến độ & nguyên nhân lỗi (q_error / joern_error / no_paths)")
    print("  2. Kiểm tra chéo SHA-256, slice, prompt & logits (audit)")
    print("  0. Quay lại")
    sub = _ask("Chọn mục", default="1").strip()
    if sub == "1":
        from run_pipeline import cmd_trace
        cmd_trace()
    elif sub == "2":
        from run_pipeline import cmd_audit
        cmd_audit()


def _do_reset_flow(handlers: dict) -> None:
    print("\nReset thông tin cấu hình trước khi đẩy lên GitHub:")
    print("  • Xóa config.json, ~/.kaggle/kaggle.json, ~/.kaggle/access_token, results/kaggle/connection.json")
    print("  • Đưa notebooks/kernel-metadata.json & notebooks/llmxcpg_full_pipeline.ipynb về mặc định sạch")
    if not _ask_yes_no("Xác nhận reset cấu hình Kaggle & Notebook?", default=False):
        return
    clear_git = _ask_yes_no("Xóa luôn danh tính Git Commit cục bộ (--local user.name/email)?", default=False)
    handlers["reset"](clear_git_local=clear_git) if callable(handlers.get("reset")) else None
    print("✔ Đã reset toàn bộ cấu hình về mặc định sạch (sẵn sàng up GitHub).")


def _prompt_kaggle_targets(handlers: dict, kcfg: dict) -> None:
    uname = str(kcfg.get("username", "")).strip()
    def_kernel = str(kcfg.get("kernel", "") or (f"{uname}/llmxcpg-detector" if uname else "")).strip()
    def_bundle = str(kcfg.get("bundle_dataset", "") or (f"{uname}/llmxcpg-dataset" if uname else "")).strip()
    def_ckpt = str(kcfg.get("checkpoint_dataset", "") if kcfg.get("checkpoint_dataset") is not None else (f"{uname}/llmxcpg-checkpoints" if uname else "")).strip()

    kernel = _ask("Kernel (tự gắn owner/<slug> nếu chỉ nhập tên)", default=def_kernel).strip()
    bundle = _ask("Bundle Dataset (tự gắn owner/<slug> nếu chỉ nhập tên)", default=def_bundle).strip()
    ckpt = _ask("Checkpoint Dataset (tự gắn owner/<slug>, hoặc 'none' để tắt)", default=def_ckpt).strip()
    updated = update_kaggle_config(
        kernel=handlers["normalize_kernel"](kernel) if kernel else None,
        bundle_dataset=bundle or None,
        checkpoint_dataset="" if ckpt.lower() == "none" else (ckpt or None),
    )["kaggle"]
    print(f"✔ Đã cập nhật: Kernel={updated.get('kernel')} | Dataset={updated.get('bundle_dataset')} | Checkpoint={updated.get('checkpoint_dataset') or 'Tắt'}")


def _do_kaggle_config_submenu(console, handlers: dict) -> None:
    auto_state = "ON" if get_auto_sync_github() else "OFF"
    print("\nCấu hình Kaggle & Đồng bộ:")
    print("  1. Đăng nhập Kaggle & cài Kernel/Dataset mặc định (auth)")
    print("  2. Đổi tên Kernel / Bundle Dataset / Checkpoint Dataset (config)")
    print("  3. Đóng gói lại Bundle ZIP sau khi sửa code (build)")
    print(f"  4. Bật/Tắt Auto-Sync GitHub sau các bước chính (hiện tại: {auto_state})")
    print("  5. Xóa toàn bộ cấu hình Kaggle & Notebook để up GitHub (reset)")
    print("  0. Quay lại")
    sub = _ask("Chọn mục", default="0").strip()
    if sub == "1":
        cfg = load_config().get("kaggle", {})
        cur_user = cfg.get("username", "")
        default_user = cur_user if cur_user and not str(cur_user).startswith("YOUR_") else ""
        username = _ask("Kaggle username", default=default_user)
        key = _ask("Kaggle API token (KAGGLE_KEY / KGAT_...)", secret=True)
        saved = setup_auth(username, key)
        kcfg = saved["kaggle"]
        print(f"✔ Đã lưu cấu hình cho {kcfg['username']}:")
        print(f"  • Kernel     : {kcfg['kernel']}")
        print(f"  • Dataset    : {kcfg['bundle_dataset']}")
        print(f"  • Checkpoint : {kcfg['checkpoint_dataset'] or 'Tắt'}")
        if _ask_yes_no("Đổi tên Kernel / Dataset mặc định?", default=False):
            _prompt_kaggle_targets(handlers, kcfg)
    elif sub == "2":
        _prompt_kaggle_targets(handlers, load_config().get("kaggle", {}))
    elif sub == "3":
        from build_bundle import rebuild_bundle
        info = rebuild_bundle()
        print(f"✔ Đã đồng bộ Bundle ZIP: {info['bundle_id'][:12]} ({info['total_manifest_files']} files)")
        auto_sync_github("rebuild bundle ZIP")
    elif sub == "4":
        cur = get_auto_sync_github()
        enabled = _ask_yes_no("Bật Auto-Sync GitHub sau build/push/pull/report?", default=cur)
        update_auto_sync_github(enabled)
        print(f"✔ Auto-Sync GitHub: {'ON' if enabled else 'OFF'}")
    elif sub == "5":
        _do_reset_flow(handlers)


def _render_banner(console) -> None:
    """Render clean centered LLMxCPG ANSI-Shadow banner."""
    if not HAS_RICH or console is None:
        print("=== LLMxCPG CLI ===")
        return
    banner = "\n".join([
        "██╗     ██╗     ███╗   ███╗           ██████╗██████╗  ██████╗ ",
        "██║     ██║     ████╗ ████║ ██╗  ██╗ ██╔════╝██╔══██╗██╔════╝ ",
        "██║     ██║     ██╔████╔██║ ╚██╗██╔╝ ██║     ██████╔╝██║  ███╗",
        "██║     ██║     ██║╚██╔╝██║  ╚███╔╝  ██║     ██╔═══╝ ██║   ██║",
        "███████╗███████╗██║ ╚═╝ ██║ ██╔╝ ██╗ ╚██████╗██║     ╚██████╔╝",
        "╚══════╝╚══════╝╚═╝     ╚═╝ ╚═╝  ╚═╝  ╚═════╝╚═╝      ╚═════╝ ",
    ])
    console.print(Panel(
        Align.center(Text(banner, style="bold cyan")),
        subtitle="[dim]menu  |  status  |  flow  |  help  |  exit[/]",
        box=box.ROUNDED,
        border_style="bright_cyan",
        padding=(0, 2),
    ))


def _clear_terminal(console, results_dir: Path) -> None:
    os.system("cls" if os.name == "nt" else "clear")
    _render_banner(console)


def run_repl(handlers: dict, results_dir: Path) -> int:
    """Run interactive REPL loop until user exits."""
    launch_cwd, launch_args = capture_cli_launch_command()
    console = Console() if HAS_RICH else None
    _render_banner(console)
    had_rich_before = HAS_RICH
    check_and_offer_dependencies(startup=True, interactive=True, always_show=False)
    code_before_startup = snapshot_cli_code_files(ROOT)
    startup_status = check_remote_updates(repo_dir=ROOT, interactive=True, show_uptodate=True)
    code_after_startup = snapshot_cli_code_files(ROOT)
    startup_py_changed = sorted(
        k for k in set(code_before_startup) | set(code_after_startup)
        if code_before_startup.get(k) != code_after_startup.get(k)
    )
    if startup_py_changed:
        watcher_tmp = RemoteUpdateWatcher(repo_dir=ROOT, interval=20.0, initial_status=startup_status)
        with watcher_tmp._lock:
            watcher_tmp._pending_code_files = startup_py_changed
            watcher_tmp._code_reload_prompt_pending = True
        if watcher_tmp.offer_code_reload(default_restart=True, interactive=True):
            return restart_cli_process(launch_cwd, launch_args)
    elif not had_rich_before:
        try:
            __import__("rich")
            print("✔ Đã cài 'rich' — khởi động lại CLI để hiển thị giao diện đầy đủ...")
            return restart_cli_process(launch_cwd, launch_args)
        except ImportError:
            pass
    _render_dashboard(console, results_dir)

    watcher = RemoteUpdateWatcher(repo_dir=ROOT, interval=20.0, initial_status=startup_status)
    pt_session = create_prompt_session()
    watcher.start()
    if startup_status.get("is_git_repo") and startup_status.get("remote_url"):
        mode_note = (
            "tức thì khi chờ lệnh (prompt_toolkit)"
            if pt_session is not None
            else "hàng đợi khi Enter / xong lệnh (cài 'prompt_toolkit' để hiện tức thì)"
        )
        if HAS_RICH and console is not None:
            console.print(f"[dim]🔔 Realtime Watcher: ON (remote 20s/lần; code/data/Git trên máy 2.5s/lần; chế độ: {mode_note}; gõ 'watch').[/]")
        else:
            print(f"🔔 Realtime Watcher: ON (remote 20s/lần; code/data/Git trên máy 2.5s/lần; chế độ: {mode_note}; gõ 'watch').")

    restart_requested = False
    try:
        while True:
            watcher.check_code_changes()
            if watcher.offer_code_reload(default_restart=False, interactive=True):
                restart_requested = True
                break
            try:
                raw_choice = prompt_with_remote_watcher(
                    watcher=watcher,
                    session=pt_session,
                    pt_html_prompt="<ansibrightcyan><b>llmxcpg</b></ansibrightcyan> <ansiwhite><b>❯</b></ansiwhite> ",
                    rich_prompt="\n[bold cyan]llmxcpg[/] [bold bright_white]❯[/]",
                    plain_prompt="\nllmxcpg >",
                    has_rich=HAS_RICH,
                )
                choice = raw_choice.strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nTạm biệt!")
                return 0
            if not choice:
                if watcher.has_pending_code_reload and watcher.offer_code_reload(default_restart=True, interactive=True):
                    restart_requested = True
                    break
                continue
            if choice in ("0", "q", "exit", "quit"):
                print("Tạm biệt!")
                return 0
            if choice in ("reload", "restart-cli", "reexec"):
                print("🔄 Đang thoát phiên cũ và khởi động lại CLI...")
                restart_requested = True
                break
            if choice in ("clear", "cls", "c"):
                _clear_terminal(console, results_dir)
                continue
            if choice in ("menu", "m"):
                _render_dashboard(console, results_dir)
                continue
            if choice in ("back", "b"):
                if HAS_RICH and console is not None:
                    console.print("[dim]Đang ở menu chính. Gõ [cyan]menu[/] để xem danh sách lệnh hoặc [cyan]0[/]/[cyan]exit[/] để thoát.[/]")
                else:
                    print("Đang ở menu chính. Gõ 'menu' để xem danh sách lệnh hoặc '0'/'exit' để thoát.")
                continue
            if choice in ("help", "h", "?"):
                _show_help(console)
                continue
            try:
                if choice in ("1", "config", "auth", "setup"):
                    _do_kaggle_config_submenu(console, handlers)
                    watcher.refresh_data_baseline()
                elif choice == "build":
                    from build_bundle import rebuild_bundle
                    info = rebuild_bundle()
                    print(f"✔ Đã đồng bộ Bundle ZIP: {info['bundle_id'][:12]} ({info['total_manifest_files']} files)")
                    auto_sync_github("rebuild bundle ZIP")
                    watcher.refresh_baseline()
                    watcher.refresh_data_baseline()
                elif choice in ("check", "preflight", "verify"):
                    if "preflight" in handlers:
                        handlers["preflight"]()
                    else:
                        from src.kaggle_pull import _run_cli_preflight
                        _run_cli_preflight()
                elif choice in ("2", "status"):
                    render_full_status(results_dir, check_remote=False)
                elif choice in ("3", "deps", "install-deps", "env"):
                    check_and_offer_dependencies(startup=False, interactive=True, always_show=True)
                    if pt_session is None:
                        pt_session = create_prompt_session()
                elif choice in ("f", "flow"):
                    render_flow_diagram()
                elif choice in ("d", "data", "mode", "data-type"):
                    _switch_data_mode_flow(console)
                    watcher.refresh_data_baseline()
                    _render_dashboard(console, results_dir)
                elif choice in ("4a", "stage-q", "q-stage"):
                    _push_stages_flow(console, handlers, ["q"], default_resume=False, results_dir=results_dir)
                    watcher.refresh_data_baseline()
                elif choice in ("4b", "stage-joern", "joern-stage"):
                    _push_stages_flow(console, handlers, ["joern"], default_resume=True, results_dir=results_dir)
                    watcher.refresh_data_baseline()
                elif choice in ("4c", "stage-d", "d-stage"):
                    cur_dt = current_notebook_target().get("data_type", "original")
                    _push_stages_flow(console, handlers, ["d"], default_resume=(cur_dt == "original"), results_dir=results_dir)
                    watcher.refresh_data_baseline()
                elif choice in ("5", "pull"):
                    handlers["pull"](wait=True)
                elif choice in ("6", "run-all", "run_all", "push"):
                    _push_stages_flow(console, handlers, None, default_resume=False, results_dir=results_dir)
                    watcher.refresh_data_baseline()
                elif choice in ("r", "resume"):
                    _do_resume_wizard(handlers, results_dir)
                    watcher.refresh_data_baseline()
                elif choice in ("7", "report"):
                    _show_latest_results(results_dir, console=console)
                elif choice in ("8", "inspect"):
                    inspect_run_samples(results_dir, interactive=True)
                elif choice == "9":
                    _do_trace_audit_submenu()
                elif choice == "trace":
                    from run_pipeline import cmd_trace
                    cmd_trace()
                elif choice == "audit":
                    from run_pipeline import cmd_audit
                    cmd_audit()
                elif choice in ("ds", "datasets", "data-info"):
                    render_dataset_guide()
                elif choice in ("10", "identity"):
                    manage_git_identity(repo_dir=ROOT, interactive=True)
                elif choice in ("11", "sync"):
                    sync_github_repo(repo_dir=ROOT, interactive=True)
                    watcher.refresh_baseline()
                    watcher.refresh_data_baseline()
                elif choice in ("remote", "update", "fetch", "git-pull", "check-remote"):
                    st = check_remote_updates(repo_dir=ROOT, interactive=True, show_uptodate=True, timeout=15, allow_manual_fetch_fallback=True)
                    watcher.set_baseline(st)
                    watcher.check_code_changes()
                    watcher.check_data_changes()
                    watcher.refresh_git_dirty_baseline()
                    if watcher.offer_code_reload(default_restart=True, interactive=True):
                        restart_requested = True
                        break
                elif choice == "watch" or choice.startswith("watch "):
                    w_arg = choice.split(None, 1)[1] if " " in choice else ""
                    handle_watch_command(watcher, w_arg, has_prompt_toolkit=(pt_session is not None))
                elif choice == "runs":
                    list_runs_table(results_dir)
                elif choice in ("12", "clean"):
                    clean_results(results_dir, mode="interactive")
                elif choice in ("13", "reset"):
                    _do_reset_flow(handlers)
                    watcher.refresh_data_baseline()
                else:
                    print("Lựa chọn không hợp lệ. Nhập 1-13, d, f, 4a-4c, r, ds, remote, watch, reload, build, runs, menu, clear, help hoặc 0 để thoát.")
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                print(f"Lỗi: {error}", file=sys.stderr)
            except KeyboardInterrupt:
                print("\nĐã hủy thao tác hiện tại.")
    finally:
        watcher.stop()
    if restart_requested:
        return restart_cli_process(launch_cwd, launch_args)
    return 0
