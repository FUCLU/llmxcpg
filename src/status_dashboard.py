"""Comprehensive stage-by-stage status dashboard for LLMxCPG."""
import json
from pathlib import Path

from build_bundle import check_bundle
from reproduction.evaluation_data import THRESHOLDS, discover_data_catalog
from src.git_identity import get_git_identity_info
from src.inspect_artifacts import diagnose_resume_state
from src.kaggle_bridge import ROOT, current_notebook_target, get_auto_sync_github, load_config, resolve_kernel
from src.paper_metrics import measure_c_complexity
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


def _format_stage_badges(suite_m: dict | None, dt_name: str, empty_label: str = "[dim]NOT RUN[/]") -> tuple[str, str, str, str]:
    """Format (q_badge, j_badge, d_badge, exp_badge) from a suite_metrics dict."""
    if not suite_m:
        if dt_name == "slice":
            return "[dim]N/A (data_slice)[/]", "[dim]N/A (data_slice)[/]", empty_label, empty_label
        return empty_label, empty_label, empty_label, empty_label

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
        j_badge = f"[dim]PRE-SLICED ({gen_s} sl)[/]"
    else:
        q_badge = f"[bold green]DONE ({qc}/{qt})[/]" if qc == qt else f"[yellow]PARTIAL ({qc}/{qt}, err {qe})[/]"
        j_badge = f"[bold green]DONE ({jc}/{jt}, {gen_s} sl)[/]" if (jc == jt and np_cnt == 0 and je == 0) else f"[yellow]{jc}/{jt} (0p {np_cnt}, err {je})[/]"
    d_badge = f"[bold green]DONE ({dc}/{dt}, {cls_s} sl)[/]" if dc == dt else f"[yellow]PARTIAL ({dc}/{dt}, err {de})[/]"
    exp_badge = "[bold green]FINISHED[/]" if suite_m.get("full_pipeline_completed") else (
        "[yellow]WITH GAPS[/]" if suite_m.get("processing_completed") else "[red]INCOMPLETE[/]"
    )
    return q_badge, j_badge, d_badge, exp_badge


def _find_matching_target_metrics(results_dir: Path, nb_target: dict) -> tuple[dict | None, str]:
    """Find downloaded run metrics matching active (data_type, datasets) target."""
    from src.results_manager import discover_runs

    runs = discover_runs(results_dir)
    if not runs:
        return None, ""
    tgt_dt = nb_target.get("data_type", "original")
    tgt_ds = set(nb_target.get("datasets") or [])
    for run in runs:
        if run.get("data_type", "original") != tgt_dt:
            continue
        run_ds = set(run.get("datasets") or [])
        if not tgt_ds or tgt_ds.issubset(run_ds):
            return run["metrics"], str(run.get("stamp") or "")
    return None, ""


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

    # 2. 4-Stage Pipeline Progress Table (Active Target vs Latest Run on Disk)
    active_m, active_stamp = _find_matching_target_metrics(results_dir, nb_target)
    target_short = f"{dt_name}: {','.join(nb_target['datasets']) or '?'}"
    if len(target_short) > 22:
        target_short = target_short[:19] + "..."

    pipe_tbl = Table(box=box.ROUNDED, header_style="bold cyan", border_style="dim", expand=True)
    pipe_tbl.add_column("Pipeline Stage", style="bold white", width=21)
    pipe_tbl.add_column("Đầu vào & Công cụ", style="cyan", width=31)
    pipe_tbl.add_column(f"Active ({target_short})", justify="center", width=25)
    pipe_tbl.add_column("Latest on Disk", justify="center", width=25)

    active_cat = catalog.get(dt_name) or catalog["original"]
    latest_dt = (suite_m or {}).get("data_type", "-")
    latest_ds_txt = ",".join((suite_m or {}).get("selected_datasets") or (suite_m or {}).get("datasets", {}).keys() or [])
    latest_ready = f"[bold green]{latest_dt}: {latest_ds_txt}[/]" if suite_m else "[dim]NONE[/]"
    pipe_tbl.add_row(
        f"0 · Prepare ({dt_name})",
        "Mã C/C++ gốc" if dt_name == "original" else "Slice cắt sẵn (data_slice)",
        f"[bold green]READY ({active_cat['total_unique_sources']} src / {active_cat['total_records']} rec)[/]",
        latest_ready,
    )

    q_act, j_act, d_act, e_act = _format_stage_badges(active_m, dt_name)
    q_lat, j_lat, d_lat, e_lat = _format_stage_badges(suite_m, (suite_m or {}).get("data_type", dt_name))

    pipe_tbl.add_row("1 · Stage 1 (Q)", "Text code gốc -> Q (NF4)", q_act, q_lat)
    pipe_tbl.add_row("2 · Stage 2 (Joern)", "CPGQL -> CPG & Slice", j_act, j_lat)
    pipe_tbl.add_row("3 · Stage 3 (D)", "Slice -> D (No/Yes) + γ", d_act, d_lat)
    pipe_tbl.add_row("4 · Stage 4 (Export)", "Gộp max(P) -> Metrics", e_act, e_lat)
    console.print(pipe_tbl)
    if suite_m and active_m is None:
        console.print(
            f"[bold yellow]ℹ Cấu hình đang chọn ([cyan]{dt_name} · {ds_list}[/]) chưa có kết quả tải về[/] "
            f"[dim](Latest on Disk đang là {latest_dt} · {latest_ds_txt}). Gõ '4a'/'4c'/'6' để chạy cấu hình mới.[/]"
        )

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
        "[bright_white]│ [/][bold bright_green][LUỒNG 1][/][bright_white] FILE NGUỒN GỐC   │[/][dim]──(văn bản code)─▶[/][cyan]│ STAGE 1: LLMxCPG-Q (--stage q)           │[/]",
        "[bright_white]│ (.c/.cpp — data_original)  │[/]                  [cyan]│ • Tự chọn source & sink ➔ query CPGQL    │[/]",
        "[bright_white]│ • Stage 0: prepare & SHA256│[/]                  [cyan]│ • Cắt cửa sổ gối đầu; sửa Joern <= 3 lần │[/]",
        "[bright_white]└─────────────┬──────────────┘[/]                  [cyan]└────────────────────┬─────────────────────┘[/]",
        "              [dim]│ nạp trực tiếp file gốc[/]                               [dim]│ CPGQL + cache paths[/]",
        "              [dim]│ dựng đồ thị CPG[/]                                      [dim]│ (hoặc q_error)[/]",
        "              [dim]▼[/]                                                      [dim]▼[/]",
        "[yellow]┌─────────────┴──────────────────────────────────────────────────────┴─────────────────────┐[/]",
        "[yellow]│ STAGE 2: Joern Slicing (--stage joern)                                                   │[/]",
        "[yellow]│ • Đầu vào : File nguồn (.c/.cpp) + CPGQL Stage 1 (tận dụng cache paths nếu khớp SHA-256) │[/]",
        "[yellow]│ • Xử lý   : CPG ──▶ tìm path (source ➔ sink) ──▶ interacters ──▶ backward slicing        │[/]",
        "[yellow]│ • Mở rộng : Bổ sung viền khối cú pháp (if / for / hàm) để slice giữ đủ ngữ cảnh          │[/]",
        "[yellow]└──────────────────────┬───────────────────────────────────────────────────────────────────┘[/]",
        "                       [dim]│ [/][bright_green][Luồng 1][/][dim] 0..N Slice (slice-<i>.c)[/]",
        "                       [dim]│ (0 path ──▶ no_paths)[/]",
        "                       [dim]▼[/]",
        "[magenta]┌──────────────────────┴──────────────────────┐[/][dim]               [/][green]┌────────────────────────────┐[/]",
        "[magenta]│ STAGE 3: LLMxCPG-D (--stage d)              │[/][dim]─(P(Yes), Y/N)▶[/][green]│ STAGE 4: Export (--export) │[/]",
        "[magenta]│ • Chấm độc lập từng slice (Luồng 1 hoặc 2)  │[/][dim]  từng slice   [/][green]│ • Gộp theo file: max P(Yes)│[/]",
        "[magenta]│ • Logits 2 nút No/Yes ➔ softmax ra P(Yes)   │[/][dim]  (0 nạp gốc)  [/][green]│ • Prec/Recall/F1/FPR/Cov   │[/]",
        "[magenta]└──────────────────────▲──────────────────────┘[/][dim]               [/][green]└────────────────────────────┘[/]",
        "                       [dim]│ [/][bold bright_cyan][Luồng 2][/][dim] Nạp thẳng lát cắt (bỏ Stage 1 & 2)[/]",
        "      [bright_cyan]┌────────────────┴────────────────┐[/]",
        "      [bright_cyan]│ [/][bold bright_cyan][LUỒNG 2][/][bright_cyan] DATA_SLICE (cắt sẵn)  │[/]",
        "      [bright_cyan]│ • Đọc trực tiếp slice từ JSON   │[/]",
        "      [bright_cyan]└─────────────────────────────────┘[/]",
    ]
    notes = [
        "• Luồng 1 (data_original — data gốc): Chạy từ đầu đến cuối: Stage 1 (Q) ➔ Stage 2 (Joern) ➔ Stage 3 (D) ➔ Stage 4 (Export).",
        "• Luồng 2 (data_slice — data cắt sẵn): Bỏ qua Stage 1 & 2, nạp thẳng slice vào Stage 3 (D) ➔ Stage 4 (Export).",
        "• Mẫu bị q_error / no_paths / joern_error / d_error không ép thành No — tách riêng vào Coverage & unclassified_sources.csv.",
    ]
    detail_sections = [
        (
            "1. Cơ chế gốc trong paper: Từ source/sink đến nhiều slice",
            [
                ("Stage 1 — LLMxCPG-Q tự sinh source & sink", "Khác với tool SAST cũ dùng danh sách hàm nhạy cảm cứng (dễ hụt nếu dev bọc hàm wrapper riêng), mô hình LLMxCPG-Q tự đọc code gốc, xác định biến nguồn (source) & điểm nguy hiểm (sink) rồi sinh câu lệnh CPGQL (Scala). Vd (Listing 1 paper): val source = cpg.identifier.name(\"len\"); val sink = cpg.call.name(\"skb_put\")...; sink.reachableByFlows(source)."),
                ("Stage 2a — Tìm các đường khả thi (execution_paths)", "Joern dựng đồ thị CPG (AST+CFG+PDG) + chạy ossdataflow, rồi thực thi sink.reachableByFlows(source) để tìm tất cả các luồng thực thi khả thi mà dữ liệu/điều khiển có thể chảy từ source ➔ sink. Vì 1 file có thể rẽ nhiều nhánh (if/loop/hàm) hoặc khớp nhiều cặp source ➔ sink nên sẽ ra 0, 1 hoặc nhiều execution_paths."),
                ("Stage 2b — Cắt 1 slice cho mỗi execution_path", "Mỗi đường đi tìm được đều chạy tiếp 3 bước: lấy interacters (biến tương tác cùng dòng) ➔ backward slicing (reachableByFlows(cpg.all) kéo các lệnh ảnh hưởng ngược dòng) ➔ mở rộng viền khối cú pháp (enhancer.py) để tạo thành 1 slice riêng (slice-0.c, slice-1.c, ...) mang cùng file_name gốc; nếu 0 path ➔ no_paths."),
                ("Vì sao 1 file nguồn ít hơn tổng slice (Sample vs File)", "Trong data_original có 173 file nguồn (PrimeVul 12, SVEN 41, ReposVul 120). Còn trong data_slice, mỗi dòng JSON là 1 sample = 1 lát cắt (slice) được trích từ các file nguồn đó ➔ tổng 454 sample/slice (80 + 254 + 120; riêng ReposVul giữ 1 slice/file)."),
                ("Vì sao nhiều sample (slice) bị trùng text", "Khi nhiều execution_paths khác nhau đi qua cùng một khối lệnh (if/for/hàm), bước mở rộng viền khối cú pháp (enhancer) cho ra đoạn slice giống y hệt nhau. Do bộ dữ liệu gốc của paper giữ nguyên mọi dòng cắt được nên trong data_slice có 47/80 mẫu PrimeVul, 180/254 mẫu SVEN và 4/120 mẫu ReposVul trùng nội dung text (và trong data_original ReposVul có 3/120 mẫu trùng code gốc)."),
            ],
            "bold bright_green",
        ),
        (
            "2. Tại Stage 3 (LLMxCPG-D): Chấm độc lập từng slice (chi tiết & ví dụ)",
            [
                ("Độc lập từng lát cắt (stateless)", "Giả sử file foo.c cắt ra 3 slice (slice-0, slice-1, slice-2). Model KHÔNG ghép chung 3 slice vào cùng 1 câu hỏi và KHÔNG nhớ slice trước vừa đoán gì (use_cache=False) — mỗi lượt chạy model chỉ nhìn thấy duy nhất 1 slice kèm prompt hỏi 'Single word: Yes or No' kết thúc ở '## Response:\\n'."),
                ("Cắt tầng đầu ra xuống đúng 2 nút", "Thay vì bắt LLM tính điểm cả ~150.000 từ rồi sinh chữ tự do, model rút gọn tầng cuối (lm_head) chỉ giữ lại đúng 2 nút: token 'No' (vị trí 0) và token 'Yes' (vị trí 1). Nhờ vậy 1 lượt forward pass ra thẳng 2 con số điểm thô (logits), không bao giờ trả lời lan man sai định dạng."),
                ("Chuyển logits thành xác suất P(Yes) bằng softmax", "Hàm softmax biến 2 điểm thô thành tỷ lệ % cộng lại bằng 100%. Ví dụ nếu model chấm logits [No=1.2, Yes=0.0] ➔ P(No) = 76.9% và P(Yes) = 23.1% (0.231). Nếu để model tự in chữ theo kiểu thông thường (>50%), nó sẽ in 'No' vì 76.9% > 23.1%."),
                ("Vì sao phải lấy P(Yes) thay vì đọc chữ Yes/No", "Vì ở code thực tế ngoài tập train (SVEN, ReposVul), model thường dè dặt hơn (ngưỡng tối ưu γ thấp hơn 0.5). Với ví dụ P(Yes) = 0.231 ở trên: nếu chạy trên ReposVul (γ = 0.193), vì 0.231 >= 0.193 nên hệ thống vẫn bắt trúng 'Yes' thay vì bỏ sót nếu khóa cứng ngưỡng 0.5!"),
                ("Ví dụ chạy trọn vẹn cho 1 file foo.c có 3 slice", "\n    • Lượt 1 (slice-0 — code khai báo vô hại): logits [2.1, -0.5] ➔ P(Yes) = 0.069 (6.9%) ➔ No.\n    • Lượt 2 (slice-1 — đoạn cấp phát bình thường): logits [1.5, -0.2] ➔ P(Yes) = 0.154 (15.4%) ➔ No.\n    • Lượt 3 (slice-2 — đoạn lỗi Use-After-Free): logits [-0.4, 0.9] ➔ P(Yes) = 0.786 (78.6%) ➔ Yes.\n    ➔ Sang Stage 4: bảng Mức Slice đếm 3 mẫu (No, No, Yes); bảng Mức File lấy max(0.069, 0.154, 0.786) = 0.786 >= γ ➔ kết luận cả file foo.c là Yes."),
            ],
            "bold bright_yellow",
        ),
        (
            "3. Tại Stage 4 (Export & Report): Chấm điểm song song 2 cấp",
            [
                ("Mức Slice (Paper Tables 3, 5, 7)", "Chấm trực tiếp từng slice trong slice_predictions.json để đối chiếu với paper. Lưu ý: ở Luồng 1 (data_original), các slice cùng file tạm kế thừa true_label chung của file gốc; nếu 1 file lỗi cắt ra nhiều slice phụ vô hại, Recall mức slice có thể bị kéo xuống."),
                ("Mức File nguồn (Gộp max P(Yes))", "Gom tất cả slice có cùng file_name bằng P_file(Yes) = max P(Yes); chỉ cần ít nhất 1 slice có P(Yes) >= γ là cả file được kết luận Yes. Nhờ gộp về mức file, mỗi file nguồn chỉ có 1 phiếu duy nhất — tránh bị méo điểm nếu 1 file có nhiều slice trùng text."),
            ],
            "bold bright_cyan",
        ),
        (
            "4. Xử lý mẫu lỗi / không cắt được slice (Tách riêng vào Coverage)",
            [
                ("Không ép mẫu lỗi thành No", "File bị q_error, no_paths (0 slice), joern_error hoặc d_error mang status != 'ok' — hoàn toàn không bị tính làm TN hay FN giả."),
                ("Tách bạch 2 chỉ số", "Prec / Recall / F1 / Acc / FPR chỉ tính trên các mẫu status == 'ok', còn tỷ lệ rơi rụng thể hiện ở Cov (OK / Tổng) và liệt kê chi tiết trong unclassified_sources.csv."),
            ],
            "bold bright_magenta",
        ),
    ]
    try:
        from rich import box
        from rich.console import Console
        from rich.markup import escape as _esc
        from rich.panel import Panel
        console = Console()
        body = "\n".join(diagram_lines) + "\n\n[dim]" + "\n".join(notes) + "[/]"
        console.print()
        console.print(Panel(body, title="[bold cyan]SƠ ĐỒ LUỒNG DỮ LIỆU & PHÁT HIỆN LỖ HỔNG (LLMxCPG)[/]",
                            border_style="cyan", box=box.ROUNDED))
        console.print()
        console.print("[bold bright_white underline]GIẢI THÍCH CƠ CHẾ CẮT SLICE & ĐÁNH GIÁ KẾT QUẢ[/]")
        for sec_title, items, sec_style in detail_sections:
            console.print(f"\n[{sec_style}]{_esc(sec_title)}[/]")
            for term, desc in items:
                console.print(f"  [{sec_style}]•[/] [bold white]{_esc(term)}:[/] {_esc(desc)}")
        console.print()
        return 0
    except ImportError:
        import re
        plain = [re.sub(r"\[/?[^\]]+\]", "", line) for line in diagram_lines]
        print("\n" + "\n".join(plain) + "\n\n" + "\n".join(notes) + "\n")
        print("=== GIẢI THÍCH CƠ CHẾ CẮT SLICE & ĐÁNH GIÁ KẾT QUẢ ===")
        for sec_title, items, _ in detail_sections:
            print(f"\n{sec_title}")
            for term, desc in items:
                print(f"  • {term}: {desc}")
        print()
        return 0


_DATASET_PAPER_ROLES = {
    "primevul": {
        "role": "In-distribution (hàm)",
        "paper_desc": "Nhãn kiểm định nghiêm ngặt (expert review + phân tích động), khử trùng lặp và chia theo thời gian (80/10/10); nằm trong tập train của LLMxCPG.",
    },
    "sven": {
        "role": "Unseen (hàm GitHub)",
        "paper_desc": "Tuyển chọn thủ công từ commit vá lỗi bảo mật GitHub (~1,600 mẫu); hoàn toàn KHÔNG nằm trong tập train để đo tổng quát hóa mức hàm.",
    },
    "reposvul": {
        "role": "Unseen (dự án / đa hàm)",
        "paper_desc": "120 mẫu cân bằng từ 53 dự án mã nguồn mở (hàm dài, nhiều hàm tương tác & lồng sâu); kiểm chứng nén CPG tới 90.93%.",
    },
}


def _collect_dataset_profile(data_root: Path) -> tuple[list[dict], dict]:
    """Summarize live file/slice/complexity/balance stats across data_original and data_slice."""
    catalog = discover_data_catalog(data_root)
    orig_ds = catalog.get("original", {}).get("datasets") or {}
    slice_ds = catalog.get("slice", {}).get("datasets") or {}
    ordered = [d for d in ("primevul", "sven", "reposvul") if d in orig_ds or d in slice_ds]
    for extra in sorted((set(orig_ds) | set(slice_ds)) - set(ordered)):
        ordered.append(extra)

    def _is_vul(val) -> bool:
        return str(val or "").strip().upper() in ("1", "YES", "TRUE", "VULNERABLE", "VUL")

    profiles: list[dict] = []
    total_orig_files = 0
    total_slices = 0
    matched_total = 0
    all_cwes: set[str] = set()

    for name in ordered:
        o_spec = orig_ds.get(name) or {}
        s_spec = slice_ds.get(name) or {}
        o_rows = json.loads(Path(o_spec["path"]).read_text(encoding="utf-8-sig")) if o_spec else []
        s_rows = json.loads(Path(s_spec["path"]).read_text(encoding="utf-8-sig")) if s_spec else []

        o_vul = sum(1 for r in o_rows if _is_vul(r.get("output") or r.get("gold") or r.get("label")))
        o_ben = len(o_rows) - o_vul
        s_vul = sum(1 for r in s_rows if _is_vul(r.get("output") or r.get("gold") or r.get("label")))
        s_ben = len(s_rows) - s_vul

        o_files = {str(r.get("file_name") or "").strip() for r in o_rows if r.get("file_name")}
        s_files = {str(r.get("file_name") or "").strip() for r in s_rows if r.get("file_name")}
        matched = len(o_files & s_files)

        comp = [measure_c_complexity(r.get("code") or r.get("input") or "") for r in o_rows]
        avg_loc = round(sum(c["loc"] for c in comp) / len(comp), 1) if comp else None
        avg_cc = round(sum(c["cc"] for c in comp) / len(comp), 1) if comp else None
        avg_chars = round(sum(len(str(r.get("code") or r.get("input") or "")) for r in o_rows) / len(o_rows)) if o_rows else None
        projects = len({r.get("project") for r in o_rows if r.get("project")})
        cwes = sorted({str(r.get("cwe") or "").strip() for r in (o_rows or s_rows) if str(r.get("cwe") or "").strip()})

        total_orig_files += len(o_rows)
        total_slices += len(s_rows)
        matched_total += matched
        all_cwes.update(cwes)

        meta = _DATASET_PAPER_ROLES.get(name, {"role": "Tập tùy chỉnh", "paper_desc": "Tập dữ liệu bổ sung trong data/."})
        profiles.append({
            "name": name,
            "role": meta["role"],
            "paper_desc": meta["paper_desc"],
            "orig_files": len(o_rows),
            "orig_vul": o_vul,
            "orig_ben": o_ben,
            "slices": len(s_rows),
            "slice_vul": s_vul,
            "slice_ben": s_ben,
            "matched": matched,
            "avg_loc": avg_loc,
            "avg_cc": avg_cc,
            "avg_chars": avg_chars,
            "projects": projects,
            "cwes": cwes,
            "gamma": THRESHOLDS.get(name),
        })

    totals = {
        "orig_files": total_orig_files,
        "slices": total_slices,
        "matched": matched_total,
        "cwes": sorted(all_cwes),
    }
    return profiles, totals


def render_dataset_guide(data_root: Path | None = None) -> int:
    """Render characteristics, paper rationale, and pipeline suitability of PrimeVul / SVEN / ReposVul."""
    profiles, totals = _collect_dataset_profile(data_root or (ROOT / "data"))
    if not profiles:
        print("Thư mục data/ hiện chưa có dataset nào.")
        return 1

    sec1_items = [
        (
            f"{p['name'].upper()} ({p['role']})",
            f"{p['paper_desc']} Thực tế trong data/: {p['orig_files']} file gốc ({p['orig_vul']} Vul / {p['orig_ben']} Safe)"
            f" ➔ {p['slices']} slice ({p['slice_vul']}/{p['slice_ben']}); "
            f"LOC TB={p['avg_loc'] if p['avg_loc'] is not None else 'N/A'}, CC TB={p['avg_cc'] if p['avg_cc'] is not None else 'N/A'}, "
            f"CWE={', '.join(p['cwes'][:6])}{'...' if len(p['cwes']) > 6 else ''}; ngưỡng paper γ={p['gamma'] or 'N/A'}.",
        )
        for p in profiles
    ]
    sec2_items = [
        ("Chống học vẹt dữ liệu nhiễu (PrimeVul)", "Các benchmark phổ biến trước đây có tỷ lệ sai nhãn cao (nghiên cứu PrimeVul chỉ ra chỉ ~38–64% mẫu gắn nhãn Vul thực sự lỗi). PrimeVul kiểm định chặt + chia theo thời gian nên các mô hình cũ tụt tới 45% Accuracy — kiểm chứng LLMxCPG thực sự hiểu ngữ nghĩa lỗ hổng."),
        ("Đo tổng quát hóa mức hàm ngoài tập train (SVEN)", "SVEN KHÔNG nằm trong dữ liệu train (train chỉ dùng FormAI-v2 + PrimeVul), giúp kiểm chứng khả năng bắt lỗ hổng trên commit vá lỗi GitHub chưa từng thấy."),
        ("Thử thách cấp dự án & vai trò CPG slicing (ReposVul)", "Code dự án thật dài trung bình ~658 dòng, nhiều hàm tương tác và lồng sâu — làm các mô hình context nhỏ bó tay, chứng minh hiệu quả nén code tới 90.93% của bước LLMxCPG-Q + Joern."),
    ]
    sec3_items = [
        ("Đúng ngôn ngữ & nhóm CWE của pipeline", f"100% là C/C++ (khớp parser Joern) và tập trung nhóm lỗi bộ nhớ phân tích tĩnh được trên CPG ({', '.join(totals['cwes'])}); cố ý loại race condition vì CPG tĩnh không mô hình hóa được hành vi runtime."),
        ("Nhãn cân bằng ~50/50, 0 xung đột", "Mỗi tập đều cân bằng ~50% Vulnerable / 50% Safe và không có xung đột nhãn giữa các slice cùng file ➔ Precision, Recall, F1, Accuracy, FPR không bị lệch lớp."),
        ("Phủ cả In-Distribution lẫn Out-of-Distribution", "Có cả miền đã học khi train (PrimeVul, γ=0.594) lẫn 2 miền lạ (SVEN, γ=0.334; ReposVul, γ=0.193) để quan sát độ tin cậy khi sang code thực tế mới."),
        ("Dải độ dài & độ phức tạp phân tầng rõ", "Tăng dần từ hàm ngắn (SVEN ~85 LOC) ➔ trung bình (PrimeVul ~142 LOC) ➔ file dự án lớn (ReposVul ~658 LOC, 53 projects) để test thật sức nén của Q + Joern."),
        ("Khớp 100% đối cặp giữa data_original & data_slice", f"{totals['matched']}/{totals['orig_files']} file gốc khớp file_name với {totals['slices']} lát cắt sẵn — cho phép đo tách bạch riêng Stage D (data_slice) lẫn trọn luồng Q ➔ Joern ➔ D (data_original)."),
    ]
    sections = [
        ("1. Đặc tính 3 tập dữ liệu (USENIX Security '25 & thực tế trong data/)", sec1_items, "bold bright_green"),
        ("2. Tại sao bài báo chọn đúng 3 loại dữ liệu này?", sec2_items, "bold bright_yellow"),
        ("3. Làm sao biết dữ liệu hiện tại phù hợp để đánh giá pipeline?", sec3_items, "bold bright_cyan"),
    ]

    try:
        from rich import box
        from rich.console import Console
        from rich.markup import escape as _esc
        from rich.table import Table
        console = Console()
        tbl = Table(
            title="TỔNG QUAN 3 BỘ DỮ LIỆU ĐÁNH GIÁ LLMxCPG",
            box=box.ROUNDED,
            header_style="bold cyan",
            padding=(0, 1),
        )
        tbl.add_column("Dataset", style="bold white", no_wrap=True)
        tbl.add_column("Vai trò (Paper)", no_wrap=True)
        tbl.add_column("File / Slice", justify="right", no_wrap=True)
        tbl.add_column("Nhãn V/S (File)", justify="center", no_wrap=True)
        tbl.add_column("LOC / CC TB", justify="right", no_wrap=True)
        tbl.add_column("γ Paper", justify="right", no_wrap=True)
        for p in profiles:
            loc_cc = f"{p['avg_loc']} / {p['avg_cc']}" if p["avg_loc"] is not None else "N/A"
            tbl.add_row(
                p["name"].upper(),
                p["role"],
                f"{p['orig_files']} / {p['slices']}",
                f"{p['orig_vul']}/{p['orig_ben']}",
                loc_cc,
                str(p["gamma"]) if p["gamma"] is not None else "-",
            )
        console.print()
        console.print(tbl)
        console.print()
        console.print("[bold bright_white underline]GIẢI THÍCH CHI TIẾT DỮ LIỆU ĐÁNH GIÁ[/]")
        for sec_title, items, sec_style in sections:
            console.print(f"\n[{sec_style}]{_esc(sec_title)}[/]")
            for term, desc in items:
                console.print(f"  [{sec_style}]•[/] [bold white]{_esc(term)}:[/] {_esc(desc)}")
        console.print()
    except ImportError:
        print("\n=== TỔNG QUAN 3 BỘ DỮ LIỆU ĐÁNH GIÁ LLMxCPG ===")
        for sec_title, items, _ in sections:
            print(f"\n{sec_title}")
            for term, desc in items:
                print(f"  • {term}: {desc}")
        print()
    return 0
