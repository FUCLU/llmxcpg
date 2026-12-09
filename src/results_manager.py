"""Manage downloaded runs, multi-run dataset aggregation, Markdown reports, and selective cleanup."""
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil

from src.artifact_io import write_json
from src.result_report import print_result_table, result_table, save_result_table


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def _fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _fmt_pct(val) -> str:
    return "N/A" if val is None else f"{val:.2%}"


def _latest_run_path(results_dir: Path) -> Path | None:
    latest = _read_json(Path(results_dir) / "latest.json")
    if not isinstance(latest, dict):
        return None
    raw = latest.get("run_dir")
    return Path(raw).resolve() if raw and Path(raw).is_dir() else None


def discover_runs(results_dir: Path) -> list[dict]:
    """Find all unique downloaded Kaggle run directories (supporting both current and legacy layouts)."""
    results_dir = Path(results_dir)
    latest_resolved = _latest_run_path(results_dir)
    seen: set[Path] = set()
    runs: list[dict] = []

    search_roots = [results_dir / "kaggle", results_dir / "runs"]
    candidates: list[Path] = []
    for base in search_roots:
        if not base.is_dir():
            continue
        for marker in base.rglob("suite_metrics.json"):
            candidates.append(marker.parent)

    for run_dir in candidates:
        resolved = run_dir.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        metrics = _read_json(run_dir / "suite_metrics.json")
        if not isinstance(metrics, dict):
            continue
        session_dir = run_dir.parent if run_dir.name == "run" else run_dir
        datasets = list(metrics.get("selected_datasets") or metrics.get("datasets", {}).keys())
        ds_map = metrics.get("datasets", {})
        qc = sum(int(v.get("pipeline_stages", {}).get("q", {}).get("completed_sources", 0)) for v in ds_map.values())
        jc = sum(int(v.get("pipeline_stages", {}).get("joern", {}).get("completed_sources", 0)) for v in ds_map.values())
        dc = sum(int(v.get("pipeline_stages", {}).get("d", {}).get("completed_sources", 0)) for v in ds_map.values())
        tot = sum(int(v.get("planned_source_samples", 0)) for v in ds_map.values())
        cm = metrics.get("confusion_matrix") or {}
        fp, tn = cm.get("fp", 0), cm.get("tn", 0)
        fpr = (fp / (fp + tn)) if (fp + tn) else None
        status = (
            "FINISHED" if metrics.get("full_pipeline_completed")
            else ("WITH_GAPS" if metrics.get("processing_completed") else "INCOMPLETE")
        )
        data_type = metrics.get("data_type", "original")
        stage_summary = (
            f"Q:skip J:pre D:{dc}/{tot}"
            if data_type == "slice"
            else f"Q:{qc}/{tot} J:{jc}/{tot} D:{dc}/{tot}"
        )
        runs.append({
            "session_dir": session_dir,
            "run_dir": run_dir,
            "stamp": session_dir.name,
            "mtime": (run_dir / "suite_metrics.json").stat().st_mtime,
            "data_type": data_type,
            "datasets": datasets,
            "status": status,
            "classified": int(metrics.get("successful_labeled_sources", 0)),
            "planned": int(metrics.get("planned_source_samples", 0)),
            "coverage": float(metrics.get("classified_coverage", 0.0)),
            "f1": metrics.get("f1"),
            "fpr": fpr,
            "stages": stage_summary,
            "size_bytes": _dir_size_bytes(session_dir),
            "is_latest": latest_resolved == resolved,
            "metrics": metrics,
        })

    runs.sort(key=lambda r: (r["mtime"], r["stamp"]), reverse=True)
    for idx, item in enumerate(runs, 1):
        item["index"] = idx
    return runs


def collect_combined_metrics(results_dir: Path) -> tuple[dict | None, dict[str, dict]]:
    """Aggregate the latest downloaded metrics for each dataset across separate runs."""
    runs = discover_runs(results_dir)
    if not runs:
        return None, {}

    latest_by_ds: dict[str, dict] = {}
    for run in runs:
        ds_dict = run["metrics"].get("datasets", {})
        for ds_name, ds_metrics in ds_dict.items():
            if ds_name in latest_by_ds:
                continue
            latest_by_ds[ds_name] = {
                "run_dir": str(run["run_dir"]),
                "stamp": run["stamp"],
                "metrics": ds_metrics,
            }

    if not latest_by_ds:
        return None, {}

    order = [d for d in ("primevul", "sven", "formai", "reposvul", "pkco") if d in latest_by_ds]
    for d in latest_by_ds:
        if d not in order:
            order.append(d)

    datasets = {d: latest_by_ds[d]["metrics"] for d in order}
    tp = sum((m.get("confusion_matrix") or {}).get("tp", 0) for m in datasets.values())
    fp = sum((m.get("confusion_matrix") or {}).get("fp", 0) for m in datasets.values())
    fn = sum((m.get("confusion_matrix") or {}).get("fn", 0) for m in datasets.values())
    tn = sum((m.get("confusion_matrix") or {}).get("tn", 0) for m in datasets.values())
    good = tp + fp + fn + tn
    planned = sum(int(m.get("planned_source_samples", 0)) for m in datasets.values())
    classified = sum(int(m.get("classified_source_samples", 0)) for m in datasets.values())

    status_counts: Counter = Counter()
    for m in datasets.values():
        status_counts.update(m.get("status_counts") or {})

    combined = {
        "scope": "combined_latest_per_dataset",
        "training": False,
        "selected_datasets": order,
        "datasets": datasets,
        "planned_source_samples": planned,
        "successful_labeled_sources": good,
        "classified_source_samples": classified,
        "classified_coverage": classified / planned if planned else 0.0,
        "attempted_source_samples": sum(int(m.get("attempted_source_samples", 0)) for m in datasets.values()),
        "unclassified_source_samples": planned - classified,
        "status_counts": dict(sorted(status_counts.items())),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": (tp + tn) / good if good else None,
        "precision": (tp / (tp + fp) if tp + fp else 0.0) if good else None,
        "recall": (tp / (tp + fn) if tp + fn else 0.0) if good else None,
        "f1": (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0) if good else None,
        "fpr": (fp / (fp + tn) if fp + tn else None) if good else None,
        "full_pipeline_completed": all(bool(m.get("full_pipeline_completed")) for m in datasets.values()),
        "processing_completed": all(bool(m.get("processing_completed")) for m in datasets.values()),
        "generated_slices": sum(int(m.get("generated_slices", 0)) for m in datasets.values()),
        "classified_slices": sum(int(m.get("classified_slices", 0)) for m in datasets.values()),
        "sources_by_dataset": {d: {"run_dir": latest_by_ds[d]["run_dir"], "stamp": latest_by_ds[d]["stamp"]} for d in order},
    }
    return combined, latest_by_ds


def _cleanup_empty_result_dirs(results_dir: Path) -> None:
    """Remove empty session/dataset parent folders left behind under results/kaggle or results/runs."""
    for root_name in ("kaggle", "runs"):
        base = results_dir / root_name
        if not base.is_dir():
            continue
        for folder in sorted((p for p in base.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            try:
                if not any(folder.iterdir()):
                    folder.rmdir()
            except OSError:
                pass
        try:
            if not any(base.iterdir()):
                base.rmdir()
        except OSError:
            pass


def _purge_summary_files(results_dir: Path) -> None:
    for name in ("latest.json", "datasets_index.json", "combined_table.json", "RESULTS_SUMMARY.md"):
        p = results_dir / name
        if p.is_file():
            p.unlink(missing_ok=True)


def update_datasets_index(results_dir: Path) -> dict:
    """Persist lightweight index mapping each dataset to its latest run directory, or purge if empty."""
    results_dir = Path(results_dir)
    combined, latest_by_ds = collect_combined_metrics(results_dir)
    if combined is None or not latest_by_ds:
        for name in ("datasets_index.json", "combined_table.json"):
            p = results_dir / name
            if p.is_file():
                p.unlink(missing_ok=True)
        return {"updated_at": datetime.now().astimezone().isoformat(), "datasets": {}}

    index = {
        "updated_at": datetime.now().astimezone().isoformat(),
        "datasets": {
            ds: {
                "run_dir": info["run_dir"],
                "stamp": info["stamp"],
                "data_type": info["metrics"].get("data_type", "original"),
                "classified": info["metrics"].get("successful_labeled_sources", 0),
                "planned": info["metrics"].get("planned_source_samples", 0),
                "coverage": info["metrics"].get("classified_coverage", 0.0),
                "f1": info["metrics"].get("f1"),
                "fpr": info["metrics"].get("fpr"),
            }
            for ds, info in latest_by_ds.items()
        },
    }
    write_json(results_dir / "datasets_index.json", index)
    table = result_table(combined)
    table["sources_by_dataset"] = combined["sources_by_dataset"]
    write_json(results_dir / "combined_table.json", table)
    return index


def generate_markdown_summary(results_dir: Path) -> Path | None:
    """Generate results/RESULTS_SUMMARY.md with combined table, confusion matrix, CWE breakdown, and error trace."""
    results_dir = Path(results_dir)
    summary_path = results_dir / "RESULTS_SUMMARY.md"
    combined, latest_by_ds = collect_combined_metrics(results_dir)
    if not combined:
        if summary_path.is_file():
            summary_path.unlink(missing_ok=True)
        return None

    table = result_table(combined)
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    lines = [
        "# LLMxCPG — Báo Cáo Kết Quả Thực Nghiệm (Tổng Hợp)",
        "",
        f"- **Cập nhật lúc:** `{now_str}`",
        f"- **Trạng thái tổng thể:** `{table['status']}`",
        f"- **Số tập đã có dữ liệu:** `{len(latest_by_ds)}` ({', '.join(d.upper() for d in combined['selected_datasets'])})",
        f"- **Độ phủ phân loại (Coverage):** `{combined['classified_source_samples']}/{combined['planned_source_samples']}` ({_fmt_pct(combined['classified_coverage'])})",
        "",
        "## 1. Bảng Metrics Tổng Hợp (Theo File Nguồn)",
        "",
        "| Dataset | Precision | Recall | F1-Score | Accuracy | FPR | OK / Tổng | Coverage | Nguồn lượt chạy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in table["rows"]:
        ds_key = row["Dataset"].lower()
        src_stamp = latest_by_ds.get(ds_key, {}).get("stamp", "micro-total")
        lines.append(
            f"| {row['Dataset']} | {_fmt_pct(row.get('Precision'))} | {_fmt_pct(row.get('Recall'))} | "
            f"{_fmt_pct(row.get('F1-Score'))} | {_fmt_pct(row.get('Accuracy'))} | {_fmt_pct(row.get('FPR'))} | "
            f"{row['Classified']}/{row['Planned']} | {_fmt_pct(row.get('Coverage'))} | `{src_stamp}` |"
        )

    lines.extend([
        "",
        "## 2. Confusion Matrix & Trạng Thái Từng Stage",
        "",
        "| Dataset | TP | FP | FN | TN | Stage Q | Stage Joern | Stage D | no_paths | q_error | joern_error | d_error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds_name, ds_m in combined["datasets"].items():
        cm = ds_m.get("confusion_matrix") or {}
        sc = ds_m.get("status_counts") or {}
        st = ds_m.get("pipeline_stages") or {}
        q_s = st.get("q") or {}
        j_s = st.get("joern") or {}
        d_s = st.get("d") or {}
        is_slice = ds_m.get("data_type") == "slice" or q_s.get("skipped")
        q_cell = "SKIP (slice)" if is_slice else f"{q_s.get('completed_sources', 0)}/{q_s.get('total_sources', 0)}"
        j_cell = f"PRE-SLICE ({ds_m.get('generated_slices', 0)})" if is_slice else f"{j_s.get('completed_sources', 0)}/{j_s.get('total_sources', 0)}"
        lines.append(
            f"| {ds_name.upper()} | {cm.get('tp', 0)} | {cm.get('fp', 0)} | {cm.get('fn', 0)} | {cm.get('tn', 0)} | "
            f"{q_cell} | {j_cell} | "
            f"{d_s.get('completed_sources', 0)}/{d_s.get('total_sources', 0)} | "
            f"{sc.get('no_paths', 0)} | {sc.get('q_error', 0)} | {sc.get('joern_error', 0)} | {sc.get('d_error', 0)} |"
        )

    # CWE & unclassified breakdown across latest per-dataset runs
    cwe_counts: dict[str, Counter] = {}
    unclassified_rows: list[tuple[str, str, str, str, str]] = []
    for ds_name, info in latest_by_ds.items():
        pred_csv = Path(info["run_dir"]) / ds_name / "predictions.csv"
        if not pred_csv.is_file():
            continue
        with pred_csv.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                cwe = (row.get("cwe") or "N/A").strip() or "N/A"
                st = row.get("status", "")
                bucket = cwe_counts.setdefault(cwe, Counter())
                bucket["total"] += 1
                if st == "ok":
                    t_lbl = row.get("true_label")
                    p_lbl = row.get("predicted_label")
                    if t_lbl == "1" and p_lbl == "1":
                        bucket["tp"] += 1
                    elif t_lbl == "0" and p_lbl == "1":
                        bucket["fp"] += 1
                    elif t_lbl == "1" and p_lbl == "0":
                        bucket["fn"] += 1
                    elif t_lbl == "0" and p_lbl == "0":
                        bucket["tn"] += 1
                else:
                    bucket["gap"] += 1
                    err = (row.get("error") or "").replace("\n", " ")[:120]
                    unclassified_rows.append((ds_name.upper(), row.get("file_name", ""), row.get("true_class", "?"), st, err))

    if cwe_counts:
        lines.extend([
            "",
            "## 3. Phân Bố Theo CWE",
            "",
            "| CWE | Tổng nguồn | TP | FP | FN | TN | Chưa phân loại |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cwe, cnt in sorted(cwe_counts.items()):
            lines.append(f"| {cwe} | {cnt['total']} | {cnt['tp']} | {cnt['fp']} | {cnt['fn']} | {cnt['tn']} | {cnt['gap']} |")

    if unclassified_rows:
        lines.extend([
            "",
            f"## 4. Mẫu Chưa Phân Loại ({len(unclassified_rows)} mẫu)",
            "",
            "| Dataset | File | Nhãn gốc | Trạng thái | Ghi chú |",
            "|---|---|---|---|---|",
        ])
        for ds_u, fname, tcls, st, err in unclassified_rows[:80]:
            lines.append(f"| {ds_u} | `{fname}` | {tcls} | `{st}` | {err or '-'} |")
        if len(unclassified_rows) > 80:
            lines.append(f"\n*... và {len(unclassified_rows) - 80} mẫu khác (xem `unclassified_sources.csv`).*")

    summary_path = results_dir / "RESULTS_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def print_combined_report(results_dir: Path) -> int:
    """Synchronize indexes with disk state, print latest & combined tables, and update RESULTS_SUMMARY.md."""
    results_dir = Path(results_dir)
    sync_results_state(results_dir)
    runs = discover_runs(results_dir)
    if not runs:
        print("Chưa có kết quả nào trong results/.")
        return 1
    summary_path = results_dir / "RESULTS_SUMMARY.md"
    latest_dir = _latest_run_path(results_dir)
    if not latest_dir or not (latest_dir / "suite_metrics.json").is_file():
        combined, _ = collect_combined_metrics(results_dir)
        if not combined:
            print("Chưa có kết quả nào trong results/.")
            return 1
        print_result_table(result_table(combined))
    else:
        latest_table = save_result_table(latest_dir)
        print_result_table(latest_table)
        combined, latest_by_ds = collect_combined_metrics(results_dir)
        if combined and len(latest_by_ds) > 1:
            print("\n=== TỔNG HỢP MỚI NHẤT TRÊN TẤT CẢ DATASET ĐÃ TẢI ===")
            print_result_table(result_table(combined))
            for ds, info in latest_by_ds.items():
                print(f"  • {ds.upper()}: {info['stamp']}")
    if summary_path.is_file():
        print(f"Đã cập nhật báo cáo Markdown: {summary_path}")
    return 0


def list_runs_table(results_dir: Path) -> list[dict]:
    """Render Rich or plain table of all downloaded runs and legacy duplicate folders."""
    results_dir = Path(results_dir)
    sync_results_state(results_dir)
    runs = discover_runs(results_dir)
    dup_dir = results_dir / "datasets"
    dup_bytes = _dir_size_bytes(dup_dir) if dup_dir.is_dir() else 0

    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        console = Console()
        if not runs:
            console.print("[yellow]Chưa có lượt chạy nào trong results/.[/]")
        else:
            tbl = Table(title=f"DANH SÁCH LƯỢT CHẠY ĐÃ TẢI ({len(runs)} lượt)", box=box.ROUNDED, header_style="bold cyan")
            tbl.add_column("#", justify="right", style="yellow")
            tbl.add_column("Lượt chạy", style="bold white")
            tbl.add_column("Data", style="yellow")
            tbl.add_column("Datasets", style="cyan")
            tbl.add_column("Tiến độ Stage")
            tbl.add_column("OK/Tổng", justify="right")
            tbl.add_column("Trạng thái", justify="center")
            tbl.add_column("Dung lượng", justify="right", style="magenta")
            for r in runs:
                mark = " [bold green]★[/]" if r["is_latest"] else ""
                tbl.add_row(
                    str(r["index"]),
                    f"{r['stamp']}{mark}",
                    r.get("data_type", "original"),
                    ", ".join(r["datasets"]),
                    r["stages"],
                    f"{r['classified']}/{r['planned']}",
                    r["status"],
                    _fmt_size(r["size_bytes"]),
                )
            console.print(tbl)
        if dup_bytes:
            console.print(f"[yellow]Phát hiện thư mục copy trùng cũ results/datasets/: {_fmt_size(dup_bytes)} (có thể dọn bằng 'clean').[/]")
    except ImportError:
        for r in runs:
            mark = " *" if r["is_latest"] else ""
            print(f"[{r['index']}] {r['stamp']}{mark} | {r.get('data_type', 'original')} | ds={','.join(r['datasets'])} | {r['stages']} | {r['classified']}/{r['planned']} | {r['status']} | {_fmt_size(r['size_bytes'])}")
        if dup_bytes:
            print(f"Thư mục copy trùng cũ results/datasets/: {_fmt_size(dup_bytes)}")
    return runs


def sync_results_state(results_dir: Path) -> None:
    """Reconcile latest.json, datasets_index.json, combined_table.json, and RESULTS_SUMMARY.md with disk runs."""
    results_dir = Path(results_dir)
    _cleanup_empty_result_dirs(results_dir)
    runs = discover_runs(results_dir)
    if not runs:
        _purge_summary_files(results_dir)
        return

    existing_latest = _read_json(results_dir / "latest.json")
    existing_run = Path(existing_latest["run_dir"]).resolve() if isinstance(existing_latest, dict) and existing_latest.get("run_dir") else None
    valid_dirs = {r["run_dir"].resolve() for r in runs}
    chosen = next((r for r in runs if r["run_dir"].resolve() == existing_run), None) if existing_run in valid_dirs else runs[0]
    if existing_run not in valid_dirs:
        table = save_result_table(chosen["run_dir"])
        archives = sorted((chosen["session_dir"] / "artifacts").glob("*.zip")) if (chosen["session_dir"] / "artifacts").is_dir() else []
        write_json(results_dir / "latest.json", {
            "kernel": existing_latest.get("kernel") if isinstance(existing_latest, dict) else None,
            "data_type": chosen["data_type"],
            "datasets": chosen["datasets"],
            "downloaded_at": datetime.now().astimezone().isoformat(),
            "run_dir": str(chosen["run_dir"].resolve()),
            "archive": str(archives[0].resolve()) if archives else "",
            "pipeline_status": table["status"],
        })
    update_datasets_index(results_dir)
    generate_markdown_summary(results_dir)


def _refresh_latest_pointer(results_dir: Path) -> None:
    sync_results_state(results_dir)


def clean_results(results_dir: Path, mode: str = "interactive", run_indices: list[int] | None = None) -> int:
    """Inspect storage footprint and selectively remove duplicate datasets/ copies, specific runs, or all results."""
    results_dir = Path(results_dir)
    runs = list_runs_table(results_dir)
    dup_dir = results_dir / "datasets"
    dup_bytes = _dir_size_bytes(dup_dir) if dup_dir.is_dir() else 0

    def _confirm(msg: str) -> bool:
        if mode != "interactive":
            return True
        ans = input(f"{msg} (y/N): ").strip().lower()
        return ans in ("y", "yes", "1")

    def _wipe_all_results() -> None:
        for child in list(results_dir.iterdir()):
            if child.name == ".gitkeep":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        _purge_summary_files(results_dir)

    if mode == "prune_duplicates":
        if not dup_dir.is_dir():
            print("Không có thư mục copy trùng results/datasets/.")
            return 0
        shutil.rmtree(dup_dir)
        print(f"✔ Đã xóa bản copy trùng results/datasets/ (giải phóng {_fmt_size(dup_bytes)}).")
        return 0

    if mode == "runs" and run_indices:
        targets = [r for r in runs if r["index"] in run_indices]
        if not targets:
            print("Không có lượt nào khớp chỉ số.")
            return 1
        total_b = sum(r["size_bytes"] for r in targets)
        print(f"Sẽ xóa {len(targets)} lượt chạy ({_fmt_size(total_b)}).")
        if _confirm("Xác nhận xóa"):
            for r in targets:
                shutil.rmtree(r["session_dir"], ignore_errors=True)
            sync_results_state(results_dir)
            print("✔ Đã xóa và đồng bộ lại index/báo cáo.")
        return 0

    if mode == "all":
        total_b = _dir_size_bytes(results_dir)
        print(f"Sẽ xóa toàn bộ dữ liệu trong {results_dir} ({_fmt_size(total_b)}).")
        if _confirm("Xác nhận xóa toàn bộ results/"):
            _wipe_all_results()
            print("✔ Đã dọn sạch results/.")
        return 0

    # Interactive menu (only show legacy duplicate option when it actually exists on disk)
    while True:
        has_dups = dup_dir.is_dir() and dup_bytes > 0
        print("\nQuản lý & Dọn dẹp Output (results/):")
        if has_dups:
            print(f"  1. Xóa chọn lọc từng lượt chạy theo số thứ tự (#)")
            print(f"  2. Xóa toàn bộ dữ liệu kết quả (results/)")
            print(f"  3. Xóa bản copy trùng cũ results/datasets/ ({_fmt_size(dup_bytes)})")
        else:
            print("  1. Xóa chọn lọc từng lượt chạy theo số thứ tự (#)")
            print("  2. Xóa toàn bộ dữ liệu kết quả (results/)")
        print("  0. Quay lại")
        pick = input("Chọn thao tác [0]: ").strip() or "0"
        if pick == "0":
            return 0
        if has_dups and pick == "3":
            if _confirm(f"Xóa results/datasets/ ({_fmt_size(dup_bytes)})?"):
                shutil.rmtree(dup_dir)
                print(f"✔ Đã giải phóng {_fmt_size(dup_bytes)}.")
                dup_bytes = 0
        elif pick == "1":
            if not runs:
                print("Không có lượt chạy nào để xóa.")
                continue
            default_raw = "1" if len(runs) == 1 else ""
            prompt_hint = f"Nhập số thứ tự (#) cần xóa (cách nhau bởi dấu cách){' [1]' if default_raw else ''}: "
            raw = input(prompt_hint).strip() or default_raw
            if not raw:
                continue
            idxs = [int(x) for x in raw.split() if x.isdigit()]
            targets = [r for r in runs if r["index"] in idxs]
            if not targets:
                print("Không khớp lượt nào.")
                continue
            for r in targets:
                print(f"  - [{r['index']}] {r['stamp']} ({', '.join(r['datasets'])}, {_fmt_size(r['size_bytes'])})")
            if _confirm(f"Xác nhận xóa {len(targets)} lượt ({_fmt_size(sum(r['size_bytes'] for r in targets))})?"):
                for r in targets:
                    shutil.rmtree(r["session_dir"], ignore_errors=True)
                sync_results_state(results_dir)
                print("✔ Đã xóa và cập nhật lại latest.json / RESULTS_SUMMARY.md.")
                runs = list_runs_table(results_dir)
                if not runs and not (dup_dir.is_dir() and _dir_size_bytes(dup_dir) > 0):
                    return 0
        elif pick == "2":
            total_b = _dir_size_bytes(results_dir)
            if _confirm(f"Xóa TOÀN BỘ results/ ({_fmt_size(total_b)})?"):
                _wipe_all_results()
                print("✔ Đã dọn sạch results/.")
                return 0
        else:
            print("Lựa chọn không hợp lệ.")
