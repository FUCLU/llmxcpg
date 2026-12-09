"""Comprehensive stage-by-stage status dashboard for LLMxCPG."""
import json
from pathlib import Path

from build_bundle import check_bundle
from reproduction.evaluation_data import discover_data_catalog
from src.git_identity import get_git_identity_info
from src.inspect_artifacts import diagnose_resume_state
from src.kaggle_bridge import ROOT, current_notebook_target, get_auto_sync_github, load_config, resolve_kernel
from src.result_report import print_result_table, save_result_table


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _latest_run_dir(results_dir: Path) -> Path | None:
    latest = _read_json(results_dir / "latest.json")
    if not latest:
        return None
    raw = latest.get("run_dir")
    return Path(raw) if raw and Path(raw).is_dir() else None


def _mask_token(token: str) -> str:
    if not token or token.startswith("YOUR_"):
        return "Chưa cấu hình"
    return (token[:6] + "..." + token[-4:]) if len(token) > 12 else "***"


def _remote_kernel_status(kernel: str | None) -> str:
    if not kernel:
        return "Chưa cấu hình kernel"
    try:
        from src.kaggle_pull import call_kaggle, kaggle_command
        return call_kaggle(kaggle_command(), ["kernels", "status", kernel]).strip()
    except Exception as error:
        return f"Không kiểm tra được ({str(error).splitlines()[0][:80]})"


def render_full_status(results_dir: Path | None = None, check_remote: bool = False) -> int:
    """Render Active Environment, Git Commit Identity, 4-Stage Pipeline Status, Dataset Inventory, and Results."""
    from src.results_manager import sync_results_state
    results_dir = Path(results_dir) if results_dir else (ROOT / "results")
    sync_results_state(results_dir)
    cfg = load_config()
    kcfg = cfg.get("kaggle", {}) if isinstance(cfg.get("kaggle"), dict) else {}
    user = str(kcfg.get("username", "")).strip()
    key = str(kcfg.get("key", "")).strip()
    kernel = resolve_kernel(None, results_dir / "kaggle/connection.json")
    bundle_ds = str(kcfg.get("bundle_dataset", "")).strip()
    ckpt_ds = str(kcfg.get("checkpoint_dataset", "")).strip()
    nb_target = current_notebook_target()
    bundle_info = check_bundle()
    catalog = discover_data_catalog(ROOT / "data")
    git_id = get_git_identity_info(ROOT, cfg)
    run_dir = _latest_run_dir(results_dir)
    suite_m = _read_json(run_dir / "suite_metrics.json") if run_dir else None
    remote_status = _remote_kernel_status(kernel) if check_remote else None

    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        console = Console()
        has_rich = True
    except ImportError:
        console = None
        has_rich = False

    if not has_rich:
        print("=== LLMxCPG ARCHITECTURE & STATUS ===")
        print(f"Kaggle User     : {user or 'Chưa đăng nhập'} ({_mask_token(key)})")
        print(f"Kernel / Target : {kernel or '(chưa chọn)'} | data_type={nb_target['data_type']} | datasets={nb_target['datasets']} | stages={nb_target['stages']} | label={nb_target['run_label']}")
        b_id = (bundle_info.get("bundle_id") or "")[:12] or "(chưa build)"
        print(f"Bundle ZIP      : {b_id} | in_sync={bundle_info['workspace_in_sync']}")
        for dt_key, dt_info in catalog.items():
            ds_desc = ", ".join(f"{k}({dt_info['datasets'][k]['records']})" for k in dt_info["dataset_order"]) or "(trống)"
            print(f"Data ({dt_key:<8}): {dt_info['folder']} | stages={dt_info['allowed_stages']} | {ds_desc}")
        if remote_status:
            print(f"Kaggle Status   : {remote_status}")
        if git_id["is_git_repo"]:
            print(f"Git Identity    : {git_id['effective_name'] or '(unset)'} <{git_id['effective_email'] or '(unset)'}> ({git_id['scope']})")
            if git_id["last_hash"]:
                print(f"Last Commit     : {git_id['last_hash']} · {git_id['last_author_name']} <{git_id['last_author_email']}> ({git_id['last_when']}) — {git_id['last_subject']}")
            print(f"Working Tree    : {git_id['dirty_count']} thay đổi chưa commit | {git_id['unpushed_count']} commit chưa push")
        if run_dir and suite_m:
            print("\nLatest downloaded run:", run_dir)
            print_result_table(save_result_table(run_dir))
        else:
            print("\nLatest downloaded run: (none yet)")
        return 0

    # 1. Active Environment & Git Identity Panel
    env_tbl = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    env_tbl.add_column("Key", style="dim cyan", width=22)
    env_tbl.add_column("Value", style="bold white")

    auth_txt = f"[cyan]{user}[/] [dim]({_mask_token(key)})[/]" if (user and key and not key.startswith("YOUR_")) else "[yellow]Chưa đăng nhập — chạy 'python cli.py auth'[/]"
    env_tbl.add_row("Kaggle Account", auth_txt)
    env_tbl.add_row("Kaggle Kernel", f"[white]{kernel or '[yellow]Chưa cấu hình[/]'}[/]")
    if remote_status is not None:
        st_color = "green" if "complete" in remote_status.lower() else ("yellow" if "running" in remote_status.lower() or "queued" in remote_status.lower() else "cyan")
        env_tbl.add_row("Remote Run Status", f"[{st_color}]{remote_status}[/]")
    ds_list = ", ".join(nb_target["datasets"]) if nb_target["datasets"] else "(chưa chọn)"
    dt_name = nb_target.get("data_type", "original")
    st_list = " → ".join(nb_target.get("stages") or (["d"] if dt_name == "slice" else ["q", "joern", "d"]))
    lim_txt = f" | limit={nb_target['limit']}" if nb_target.get("limit") else ""
    res_txt = " | AUTO_RESUME=On" if nb_target.get("auto_resume") else ""
    env_tbl.add_row("Notebook Target", f"[yellow]{dt_name}[/] · [cyan]{ds_list}[/] | Stage: [green]{st_list}[/]{lim_txt}{res_txt} [dim](label={nb_target['run_label'] or '-'})[/]")
    if not bundle_info.get("exists"):
        sync_badge = "[bold yellow]⚠ Chưa build ZIP (gõ 'build')[/]"
        b_short = "-"
    elif bundle_info["workspace_in_sync"]:
        sync_badge = "[bold green]✔ Đồng bộ[/]"
        b_short = bundle_info["bundle_id"][:12]
    else:
        sync_badge = "[bold yellow]⚠ Cần build lại (build)[/]"
        b_short = (bundle_info.get("bundle_id") or "")[:12] or "outdated"
    env_tbl.add_row("Bundle ZIP", f"[white]{b_short}[/] · {sync_badge} [dim]({bundle_ds or 'auto'})[/]")
    env_tbl.add_row("Checkpoint Dataset", f"[white]{ckpt_ds or 'Tắt (Local only)'}[/]")

    if git_id["is_git_repo"]:
        id_str = f"{git_id['effective_name'] or '(unset)'} <{git_id['effective_email'] or '(unset)'}> ({git_id['scope']})"
        gh_tag = f" | gh: [cyan]{git_id['gh_active_user']}[/]" if git_id["gh_active_user"] else ""
        if git_id["mismatch_reasons"]:
            env_tbl.add_row("Git Commit Identity", f"[bold yellow]⚠ {id_str}[/]{gh_tag}\n[red]{'; '.join(git_id['mismatch_reasons'])}[/]")
        else:
            env_tbl.add_row("Git Commit Identity", f"[bold green]✔ {id_str}[/]{gh_tag}")
        if git_id["last_hash"]:
            env_tbl.add_row(
                "Last Git Commit",
                f"[cyan]{git_id['last_hash']}[/] · [white]{git_id['last_author_name']}[/] "
                f"[dim]<{git_id['last_author_email']}> ({git_id['last_when']})[/] — [dim]{git_id['last_subject'][:56]}[/]",
            )
        wt_parts = []
        wt_parts.append(f"[yellow]{git_id['dirty_count']} file chưa commit[/]" if git_id["dirty_count"] else "[green]Sạch (0 dirty)[/]")
        if git_id["unpushed_count"]:
            wt_parts.append(f"[cyan]{git_id['unpushed_count']} commit chưa push[/]")
        env_tbl.add_row("Working Tree", " | ".join(wt_parts))
        auto_sync_txt = "[green]ON[/] [dim](tự đẩy sau build/push/pull/report)[/]" if get_auto_sync_github(cfg) else "[yellow]OFF[/] [dim](bật trong 1 -> 4 hoặc config --auto-sync on)[/]"
        env_tbl.add_row("Auto-Sync GitHub", auto_sync_txt)
        env_tbl.add_row("Đổi danh tính", "[dim]Chạy 'python cli.py identity' (hoặc phím 10 trong menu)[/]")
    else:
        env_tbl.add_row("Git Commit Identity", "[dim]Không phải Git repo hoặc thiếu git CLI[/]")

    console.print()
    console.print(Panel(env_tbl, title="[bold cyan]LLMxCPG — Active Environment & Commit Identity[/]", box=box.ROUNDED, border_style="blue"))

    # 2. 4-Stage Pipeline Progress Table
    pipe_tbl = Table(box=box.ROUNDED, header_style="bold cyan", border_style="dim", expand=True)
    pipe_tbl.add_column("Pipeline Stage", style="bold white", width=22)
    pipe_tbl.add_column("Đầu vào & Công cụ", style="cyan", width=36)
    pipe_tbl.add_column("Key Artifacts", style="dim", width=26)
    pipe_tbl.add_column("Current Status", justify="center", width=26)

    active_cat = catalog.get(dt_name) or catalog["original"]
    pipe_tbl.add_row(
        f"0 · Prepare ({dt_name})",
        "Mã C/C++ gốc" if dt_name == "original" else "Slice cắt sẵn (data_slice)",
        "raw_test.json + manifest",
        f"[bold green]READY ({active_cat['total_unique_sources']} src / {active_cat['total_records']} rec)[/]",
    )

    if suite_m:
        run_dt = suite_m.get("data_type", "original")
        ds_dict = suite_m.get("datasets", {})
        def _stage_sum(key: str):
            comp = sum(int(v.get("pipeline_stages", {}).get(key, {}).get("completed_sources", 0)) for v in ds_dict.values())
            err = sum(int(v.get("pipeline_stages", {}).get(key, {}).get("error_sources", 0)) for v in ds_dict.values())
            tot = sum(int(v.get("pipeline_stages", {}).get(key, {}).get("total_sources", 0)) for v in ds_dict.values())
            return comp, err, tot

        qc, qe, qt = _stage_sum("q")
        jc, je, jt = _stage_sum("joern")
        dc, de, dt = _stage_sum("d")
        np_cnt = sum(int(v.get("status_counts", {}).get("no_paths", 0)) for v in ds_dict.values())
        gen_s = int(suite_m.get("generated_slices", 0))
        cls_s = int(suite_m.get("classified_slices", 0))

        if run_dt == "slice":
            q_badge = "[dim]SKIPPED (data_slice)[/]"
            j_badge = f"[dim]PRE-SLICED ({gen_s} slices)[/]"
        else:
            q_badge = f"[bold green]DONE ({qc}/{qt})[/]" if qc == qt else f"[yellow]PARTIAL ({qc}/{qt}, err {qe})[/]"
            j_badge = f"[bold green]DONE ({jc}/{jt}, {gen_s} slices)[/]" if (jc == jt and np_cnt == 0 and je == 0) else f"[yellow]{jc}/{jt} (0-path {np_cnt}, err {je}, {gen_s} sl)[/]"
        d_badge = f"[bold green]DONE ({dc}/{dt}, {cls_s} slices)[/]" if dc == dt else f"[yellow]PARTIAL ({dc}/{dt}, err {de}, {cls_s} sl)[/]"
        exp_badge = "[bold green]FINISHED[/]" if suite_m.get("full_pipeline_completed") else (
            "[yellow]WITH GAPS[/]" if suite_m.get("processing_completed") else "[red]INCOMPLETE[/]"
        )
    else:
        if dt_name == "slice":
            q_badge = "[dim]N/A (data_slice)[/]"
            j_badge = "[dim]N/A (data_slice)[/]"
        else:
            q_badge = j_badge = "[dim]NOT RUN[/]"
        d_badge = exp_badge = "[dim]NOT RUN[/]"

    pipe_tbl.add_row("1 · Stage 1 (Q)", "Text code gốc -> Q (NF4) + thử Joern", "queries.json / q_error.json", q_badge)
    pipe_tbl.add_row("2 · Stage 2 (Joern)", "Code gốc + CPGQL -> CPG & Slice", "slice-<i>.c / slices.json", j_badge)
    pipe_tbl.add_row("3 · Stage 3 (D)", "Từng Slice -> D (No/Yes logits) + γ", "prediction-<i>.json / class.json", d_badge)
    pipe_tbl.add_row("4 · Stage 4 (Export)", "Gộp max(P) theo file -> Metrics", "suite_metrics + table_results", exp_badge)
    console.print(pipe_tbl)

    # 3. Dataset Inventory (scanned from data/data_original and data/data_slice)
    ds_tbl = Table(title="Tập Dữ Liệu Hiện Có Trong data/", box=box.ROUNDED, header_style="bold cyan", padding=(0, 1))
    ds_tbl.add_column("Loại Data", style="bold yellow")
    ds_tbl.add_column("Dataset", style="bold white")
    ds_tbl.add_column("File", style="dim")
    ds_tbl.add_column("Nguồn (file)", justify="right", style="green")
    ds_tbl.add_column("Bản ghi / Slice", justify="right", style="cyan")
    ds_tbl.add_column("Stage hợp lệ", style="magenta")
    ds_tbl.add_column("Ngưỡng γ", justify="right", style="yellow")
    for dt_key in ("original", "slice"):
        dt_entry = catalog[dt_key]
        stages_txt = " → ".join(s.upper() for s in dt_entry["allowed_stages"]) + " → EXPORT"
        if not dt_entry["exists"]:
            ds_tbl.add_row(dt_entry["folder"], "(trống)", "-", "0", "0", stages_txt, "-")
            continue
        for idx, ds_name in enumerate(dt_entry["dataset_order"]):
            spec = dt_entry["datasets"][ds_name]
            ds_tbl.add_row(
                dt_entry["folder"] if idx == 0 else "",
                ds_name.upper(),
                spec["file_name"],
                str(spec["unique_sources"]),
                str(spec["records"]),
                stages_txt if idx == 0 else "",
                str(spec["threshold"]),
            )
    console.print(ds_tbl)

    # 4. Latest Results & Artifact Checklist
    if run_dir and suite_m:
        console.print(f"\n[bold cyan]Lượt chạy gần nhất:[/] [dim]{run_dir}[/]")
        print_result_table(save_result_table(run_dir))

        art_lines = []
        for fname in ("suite_metrics.json", "table_results.json", "all_predictions.csv", "unclassified_sources.csv", "pipeline.log"):
            ok = (run_dir / fname).is_file()
            art_lines.append(f"  {'[green]✔[/]' if ok else '[dim yellow]○ Chưa có[/]'} [white]{fname}[/]")
        sum_ok = (results_dir / "RESULTS_SUMMARY.md").is_file()
        art_lines.append(f"  {'[green]✔[/]' if sum_ok else '[dim yellow]○ Chưa có[/]'} [white]results/RESULTS_SUMMARY.md[/]")
        console.print(Panel("\n".join(art_lines), title="[bold cyan]Tình Trạng Artifact Đầu Ra[/]", box=box.ROUNDED))
        from src.results_manager import collect_combined_metrics
        combined, latest_by_ds = collect_combined_metrics(results_dir)
        if combined and len(latest_by_ds) > 1:
            console.print(f"[cyan]Tổng hợp đa lượt ({len(latest_by_ds)} datasets):[/] {', '.join(d.upper() for d in latest_by_ds)} | Coverage {combined['classified_coverage']:.2%} [dim](chạy 'report' để xem bảng ghép)[/]")
        diag = diagnose_resume_state(results_dir)
        if diag.get("has_run") and not diag.get("completed_all"):
            pending_s = " → ".join(s.upper() for s in (diag.get("pending_stages") or [])) or "EXPORT"
            console.print(f"[yellow]Gợi ý Resume:[/] {diag['reason']} [dim](Chạy 'python cli.py resume' hoặc phím r để chạy tiếp: {pending_s})[/]")
    else:
        console.print("\n[yellow]○ Chưa có kết quả Kaggle tải về máy (results/latest.json chưa có).[/]")
    return 0


def render_flow_diagram() -> int:
    """Render a 2D (horizontal + vertical) color-coded dataflow diagram of LLMxCPG inside the CLI."""
    # Exact 92-column 2D layout combining horizontal (L->R) and vertical (T->B) branches
    diagram_lines = [
        "[bright_white]┌────────────────────────────┐[/]                  [cyan]┌──────────────────────────────────────────┐[/]",
        "[bright_white]│ FILE NGUỒN C/C++ GỐC       │[/][dim]──(văn bản code)─▶[/][cyan]│ STAGE 1: LLMxCPG-Q (--stage q)           │[/]",
        "[bright_white]│ (.c / .cpp hoàn chỉnh)     │[/]                  [cyan]│ • Cắt cửa sổ gối đầu nếu file dài        │[/]",
        "[bright_white]│ • Stage 0: prepare & SHA256│[/]                  [cyan]│ • Sinh CPGQL & thử trên Joern, sửa <= 3x │[/]",
        "[bright_white]└─────────────┬──────────────┘[/]                  [cyan]└────────────────────┬─────────────────────┘[/]",
        "              [dim]│ nạp trực tiếp file gốc[/]                               [dim]│ CPGQL Query[/]",
        "              [dim]│ dựng đồ thị CPG[/]                                      [dim]│ (hoặc q_error)[/]",
        "              [dim]▼[/]                                                      [dim]▼[/]",
        "[yellow]┌─────────────┴──────────────────────────────────────────────────────┴─────────────────────┐[/]",
        "[yellow]│ STAGE 2: Joern Slicing (--stage joern)                                                   │[/]",
        "[yellow]│ • Đầu vào : File nguồn (.c/.cpp) + Truy vấn CPGQL từ Stage 1                             │[/]",
        "[yellow]│ • Xử lý   : Dựng CPG (AST+CFG+PDG) ──▶ reachableByFlows ──▶ interacters ──▶ backward     │[/]",
        "[yellow]│ • Mở rộng : Bổ sung viền khối cú pháp (if / for / hàm) để slice giữ đủ ngữ cảnh          │[/]",
        "[yellow]└──────────────────────┬───────────────────────────────────────────────────────────────────┘[/]",
        "                       [dim]│ 0..N Slice (slice-<i>.c)[/]",
        "                       [dim]│ 0 path ──▶ no_paths[/]",
        "                       [dim]▼[/]",
        "[magenta]┌──────────────────────┴──────────────────────┐[/][dim]               [/][green]┌────────────────────────────┐[/]",
        "[magenta]│ STAGE 3: LLMxCPG-D (--stage d)              │[/][dim]──(Yes / No)──▶[/][green]│ STAGE 4: Export (--export) │[/]",
        "[magenta]│ • Đầu vào: từng slice-<i>.c                 │[/][dim]  từng slice   [/][green]│ • Gộp theo file: max P(Yes)│[/]",
        "[magenta]│   (KHÔNG nạp toàn bộ file nguồn gốc)        │[/][dim]               [/][green]│ • Prec/Recall/F1/FPR/Cov   │[/]",
        "[magenta]└─────────────────────────────────────────────┘[/][dim]               [/][green]└────────────────────────────┘[/]",
    ]
    notes = [
        "• Luồng 1 (data_original — data gốc): Chạy từ đầu đến cuối: Stage 1 (Q) ➔ Stage 2 (Joern) ➔ Stage 3 (D) ➔ Stage 4 (Export).",
        "• Luồng 2 (data_slice — data cắt sẵn): Bỏ qua Stage 1 & 2, nạp thẳng slice vào Stage 3 (D) ➔ Stage 4 (Export).",
        "• Mẫu bị q_error / no_paths / joern_error / d_error không ép thành No — tách riêng vào Coverage & unclassified_sources.csv.",
    ]
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        console = Console()
        body = "\n".join(diagram_lines) + "\n\n[dim]" + "\n".join(notes) + "[/]"
        console.print()
        console.print(Panel(body, title="[bold cyan]SƠ ĐỒ LUỒNG DỮ LIỆU & PHÁT HIỆN LỖ HỔNG (LLMxCPG)[/]",
                            border_style="cyan", box=box.ROUNDED))
        return 0
    except ImportError:
        import re
        plain = [re.sub(r"\[/?[^\]]+\]", "", line) for line in diagram_lines]
        print("\n" + "\n".join(plain) + "\n\n" + "\n".join(notes) + "\n")
        return 0
