"""Diagnostic log & error tracer for downloaded LLMxCPG Kaggle runs."""
import csv
import json
from pathlib import Path
import re

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _read_json(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def _extract_joern_compiler_reason(log_path: Path) -> str:
    text = _strip_ansi(log_path.read_text(encoding="utf-8", errors="replace"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    error_lines = [line for line in lines if "[E" in line or "value " in line or "not found:" in line or "error:" in line.lower()]
    relevant = [line for line in error_lines if not line.startswith(("Exception in thread", "Please check error", "For given input", "Re-run with", "replpp.scripting"))]
    if relevant:
        return " | ".join(relevant[:2])[:180]
    return (lines[-1] if lines else "Joern compiler failed")[:180]


def _trace_sample(sample_dir: Path, status: str, fallback_error: str) -> tuple[str, Path | None]:
    if status == "q_error":
        attempts = sorted(sample_dir.glob("query_attempts/chunk-*/attempt-*"))
        for attempt_dir in reversed(attempts):
            joern_log = attempt_dir / "joern.log"
            if joern_log.is_file():
                return _extract_joern_compiler_reason(joern_log), joern_log
            val_err = _read_json(attempt_dir / "validation_error.json")
            if isinstance(val_err, dict) and val_err.get("error"):
                first = _strip_ansi(str(val_err["error"])).splitlines()[0].strip()
                return first[:180], attempt_dir / "validation_error.json"
        q_err = _read_json(sample_dir / "q_error.json")
        if isinstance(q_err, dict) and q_err.get("error"):
            return str(q_err["error"])[:180], sample_dir / "q_error.json"
        return (fallback_error or "q_error")[:180], None

    if status == "no_paths":
        q_data = _read_json(sample_dir / "queries.json")
        if isinstance(q_data, dict) and q_data.get("queries"):
            last_q = str(q_data["queries"][-1]).strip()
            return f"0 flow khop query: {last_q[:135]}", sample_dir / "queries.json"
        return "Joern khong tim thay path nao khop query", sample_dir / "slices.json"

    if status in ("joern_error", "d_error"):
        stage = status.split("_", 1)[0]
        err_file = sample_dir / f"{stage}_error.json"
        err_data = _read_json(err_file)
        if isinstance(err_data, dict) and err_data.get("error"):
            return str(err_data["error"])[:180], err_file
        return (fallback_error or status)[:180], None

    return (fallback_error or status)[:180], None


def collect_trace(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    metrics = _read_json(run_dir / "suite_metrics.json")
    if not isinstance(metrics, dict):
        raise FileNotFoundError(f"Khong tim thay suite_metrics.json trong {run_dir}")

    timings = metrics.get("stage_timings") or _read_json(run_dir / "stage_timings.json") or {}
    stages_summary = []
    suite_dt = metrics.get("data_type", "original")
    for ds_name, ds_m in metrics.get("datasets", {}).items():
        st = ds_m.get("pipeline_stages") or {}
        sc = ds_m.get("status_counts") or {}
        q_st = st.get("q") or {}
        j_st = st.get("joern") or {}
        d_st = st.get("d") or {}
        is_slice = (ds_m.get("data_type") or suite_dt) == "slice" or q_st.get("skipped")
        ds_time = None
        if isinstance(timings, dict):
            parts = [timings.get(s, {}).get("datasets", {}).get(ds_name) for s in ("q", "joern", "d", "all")]
            nums = [p for p in parts if isinstance(p, (int, float))]
            if nums:
                ds_time = sum(nums)
        stages_summary.append({
            "dataset": ds_name,
            "q": "SKIP (data_slice)" if is_slice else f"{q_st.get('completed_sources', 0)}/{q_st.get('total_sources', 0)} (err {q_st.get('error_sources', 0)})",
            "joern": f"PRE-SLICED ({ds_m.get('generated_slices', 0)} slices)" if is_slice else f"{j_st.get('completed_sources', 0)}/{j_st.get('total_sources', 0)} (0-path {sc.get('no_paths', 0)}, err {j_st.get('error_sources', 0)})",
            "d": f"{d_st.get('completed_sources', 0)}/{d_st.get('total_sources', 0)} (err {d_st.get('error_sources', 0)})",
            "slices": f"{ds_m.get('classified_slices', 0)}/{ds_m.get('generated_slices', 0)}",
            "time": _fmt_duration(ds_time),
        })

    issues = []
    pred_csv = run_dir / "all_predictions.csv"
    if pred_csv.is_file():
        with pred_csv.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                status = row.get("status", "")
                if status == "ok":
                    continue
                ds_name = row.get("dataset", "")
                sample_id = row.get("sample_id", "")
                sample_dir = run_dir / ds_name / "samples" / sample_id
                reason, log_file = _trace_sample(sample_dir, status, row.get("error", ""))
                issues.append({
                    "dataset": ds_name.upper(),
                    "file_name": row.get("file_name", sample_id),
                    "true_class": row.get("true_class", "?"),
                    "status": status,
                    "reason": reason,
                    "log_path": str(log_file) if log_file and log_file.exists() else str(sample_dir),
                })

    system_alerts = []
    for ds_name in metrics.get("datasets", {}):
        for stage in ("q", "joern", "d"):
            worker_err = _read_json(run_dir / ds_name / f"{stage}_worker_error.json")
            if isinstance(worker_err, dict) and worker_err.get("error"):
                system_alerts.append(f"[{ds_name}/{stage}] {worker_err['error']}")
        pipe_err = _read_json(run_dir / ds_name / "pipeline_error.json")
        if isinstance(pipe_err, dict) and pipe_err.get("error"):
            system_alerts.append(f"[{ds_name}/pipeline] {pipe_err['error']}")

    for log_file in sorted(run_dir.glob("pipeline*.log")):
        text = log_file.read_text(encoding="utf-8", errors="replace")
        for needle in ("OutOfMemoryError", "No space left on device", "TimeoutError"):
            if needle in text:
                system_alerts.append(f"[{log_file.name}] Phat hien {needle}")

    return {
        "run_dir": str(run_dir),
        "stages": stages_summary,
        "issues": issues,
        "system_alerts": system_alerts,
        "timings": timings,
    }


def print_trace_report(run_dir: Path) -> dict:
    trace = collect_trace(run_dir)
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table

        console = Console()
        stage_table = Table(title="TIẾN ĐỘ & THỜI GIAN TỪNG STAGE", box=box.ROUNDED, header_style="bold cyan", padding=(0, 1))
        stage_table.add_column("Dataset", style="bold white", no_wrap=True)
        stage_table.add_column("Stage 1 (Q)", justify="right")
        stage_table.add_column("Stage 2 (Joern)", justify="right")
        stage_table.add_column("Stage 3 (D)", justify="right")
        stage_table.add_column("Slices D/Joern", justify="right")
        stage_table.add_column("Thời gian", justify="right", style="green")
        for row in trace["stages"]:
            stage_table.add_row(row["dataset"].upper(), row["q"], row["joern"], row["d"], row["slices"], row["time"])
        console.print()
        console.print(stage_table)

        if trace["system_alerts"]:
            console.print(Panel("\n".join(trace["system_alerts"]), title="[bold red]CẢNH BÁO HỆ THỐNG[/]", border_style="red"))

        if trace["issues"]:
            issue_table = Table(title=f"TRACE MẪU LỖI / CHƯA PHÂN LOẠI ({len(trace['issues'])} mẫu)", box=box.ROUNDED, header_style="bold yellow", padding=(0, 1))
            issue_table.add_column("File", style="bold white", no_wrap=True)
            issue_table.add_column("Nhãn", justify="center", no_wrap=True)
            issue_table.add_column("Trạng thái", style="bold red", no_wrap=True)
            issue_table.add_column("Nguyên nhân chi tiết", overflow="fold")
            for item in trace["issues"]:
                st_style = "yellow" if item["status"] == "no_paths" else "red"
                issue_table.add_row(
                    item["file_name"],
                    item["true_class"],
                    f"[{st_style}]{item['status']}[/]",
                    item["reason"],
                )
            console.print(issue_table)
            console.print("[bold cyan]Đường dẫn log chi tiết trên máy:[/]")
            for item in trace["issues"]:
                console.print(f"  [dim]• {item['file_name']} ({item['status']}):[/] {item['log_path']}")
        else:
            console.print("[bold green]✔ Không có mẫu lỗi hay no_paths trong lượt chạy này.[/]")
        return trace
    except ImportError:
        pass

    print("\n=== TIẾN ĐỘ TỪNG STAGE ===")
    for row in trace["stages"]:
        print(f"{row['dataset'].upper()}: Q={row['q']} | Joern={row['joern']} | D={row['d']} | Slices={row['slices']} | Time={row['time']}")
    if trace["system_alerts"]:
        print("\n=== CẢNH BÁO HỆ THỐNG ===")
        for alert in trace["system_alerts"]:
            print(" -", alert)
    print(f"\n=== TRACE MẪU LỖI / CHƯA PHÂN LOẠI ({len(trace['issues'])}) ===")
    for item in trace["issues"]:
        print(f" - [{item['status']}] {item['file_name']} (true={item['true_class']}): {item['reason']}")
        print(f"   Log: {item['log_path']}")
    return trace
