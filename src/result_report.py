"""Small, dependency-free report shared by Kaggle and the local downloader."""
import json
from pathlib import Path

from src.artifact_io import write_json


def _compute_fpr(values):
    """Return FPR from stored metric or confusion matrix when negative samples exist."""
    if values.get("fpr") is not None:
        return values.get("fpr")
    cm = values.get("confusion_matrix") or {}
    fp, tn = cm.get("fp"), cm.get("tn")
    if fp is None or tn is None:
        return None
    denom = fp + tn
    return fp / denom if denom else None


def result_table(metrics):
    rows = []
    for name, values in [*metrics["datasets"].items(), ("TOTAL (micro)", metrics)]:
        is_slice = values.get("evaluation_unit") == "slice" or "successful_labeled_slices" in values
        planned = (values.get("generated_slices") or values["planned_source_samples"]) if is_slice else values["planned_source_samples"]
        classified = values.get("successful_labeled_slices", values["successful_labeled_sources"]) if is_slice else values["successful_labeled_sources"]
        rows.append({"Dataset": name.upper() if name in metrics["datasets"] else name,
                     "Precision": values.get("precision"), "Recall": values.get("recall"),
                     "F1-Score": values.get("f1"), "Accuracy": values.get("accuracy"),
                     "FPR": _compute_fpr(values),
                     "Classified": classified, "Planned": planned,
                     "Coverage": classified / planned if planned else 0,
                     "Confusion": values.get("confusion_matrix") or {},
                     "StatusCounts": values.get("status_counts") or {}})
    return {"scope": "full_pipeline_four_test_sets", "training": False,
            "evaluation_unit": metrics.get("evaluation_unit", "slice"), "status": run_status(metrics),
            "metric_note": "Metrics are evaluated per slice (excluding failed/unclassified slices); read coverage with scores.",
            "rows": rows}


def run_status(metrics):
    if metrics["full_pipeline_completed"]:
        return "FINISHED"
    if metrics["processing_completed"]:
        return "ALL_SOURCES_ATTEMPTED_WITH_GAPS"
    return "INCOMPLETE"


def save_result_table(run_dir):
    run_dir = Path(run_dir)
    metrics = json.loads((run_dir / "suite_metrics.json").read_text(encoding="utf-8-sig"))
    table = result_table(metrics)
    write_json(run_dir / "table_results.json", table)
    return table


def print_result_table(table):
    headers = ["Dataset", "Precision", "Recall", "F1-Score", "Accuracy", "FPR", "Classified", "Coverage"]
    display_headers = ["Dataset", "Prec", "Recall", "F1", "Acc", "FPR", "OK/Tổng", "Cov"]
    rows = []
    notes = []
    for row in table["rows"]:
        scores = ["N/A" if row.get(key) is None else f"{row[key]:.2%}" for key in headers[1:6]]
        label = "TOTAL" if row["Dataset"] == "TOTAL (micro)" else row["Dataset"]
        rows.append([label, *scores, f"{row['Classified']}/{row['Planned']}", f"{row['Coverage']:.2%}"])
        cm = row.get("Confusion") or {}
        sc = row.get("StatusCounts") or {}
        if cm:
            gaps = [f"{k}={sc[k]}" for k in ("no_paths", "q_error", "joern_error", "d_error") if sc.get(k)]
            gap_str = (" | Thiếu: " + ", ".join(gaps)) if gaps else ""
            notes.append(f"  - {label}: TP={cm.get('tp', 0)}, FP={cm.get('fp', 0)}, FN={cm.get('fn', 0)}, TN={cm.get('tn', 0)}{gap_str}")

    def _grade_pct(val: float | None, good: float, mid: float, higher_is_better: bool = True) -> str:
        if val is None:
            return "N/A"
        if higher_is_better:
            if val >= good:
                return f"{val:.2%} (Tốt)"
            if val >= mid:
                return f"{val:.2%} (TB)"
            return f"{val:.2%} (Kém)"
        if val <= good:
            return f"{val:.2%} (Tốt)"
        if val <= mid:
            return f"{val:.2%} (TB)"
        return f"{val:.2%} (Cảnh báo)"

    verdict_row = next((r for r in table["rows"] if r["Dataset"] == "TOTAL (micro)"), table["rows"][-1] if table["rows"] else None)
    verdict_line = ""
    if verdict_row is not None:
        v_lbl = "Tổng hợp" if verdict_row["Dataset"] == "TOTAL (micro)" else verdict_row["Dataset"]
        verdict_line = (
            f"Đánh giá nhanh ({v_lbl}): "
            f"F1={_grade_pct(verdict_row.get('F1-Score'), 0.75, 0.55)} | "
            f"Acc={_grade_pct(verdict_row.get('Accuracy'), 0.75, 0.55)} | "
            f"FPR={_grade_pct(verdict_row.get('FPR'), 0.15, 0.25, higher_is_better=False)} | "
            f"Cov={_grade_pct(verdict_row.get('Coverage'), 0.90, 0.75)}"
        )
    threshold_guide = [
        "Ngưỡng đánh giá (Mức File): Prec / Recall / F1 / Acc: Tốt >= 75% | TB 55–<75% | Kém < 55% (đọc Acc cùng F1 & FPR khi tập lệch lớp).",
        "  • FPR (báo nhầm file sạch): Tốt <= 15% | TB >15–25% | Cảnh báo > 25%.",
        "  • Coverage (OK/Tổng): Tốt >= 90% | TB 75–<90% | Cảnh báo < 75% (mẫu lỗi/no_paths nhiều sẽ gây thiên lệch kết quả).",
    ]
    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        console = Console()
        rich_table = Table(title="KẾT QUẢ LLMxCPG (theo file nguồn)", box=box.ROUNDED, header_style="bold cyan", padding=(0, 1))
        for idx, h in enumerate(display_headers):
            rich_table.add_column(h, justify="left" if idx == 0 else "right",
                                  style="bold white" if idx == 0 else None, no_wrap=True)
        for row in rows:
            rich_table.add_row(*row)
        console.print()
        console.print(rich_table)
        for line in notes:
            console.print(f"[dim]{line}[/]")
        status_color = "green" if table["status"] == "FINISHED" else "yellow"
        console.print(f"Trạng thái: [{status_color}]{table['status']}[/] | [dim]Metrics tính trên mẫu OK; mẫu lỗi/no_paths thể hiện qua Coverage.[/]")
        if verdict_line:
            console.print(f"[cyan]{verdict_line}[/]")
        for g_line in threshold_guide:
            console.print(f"[dim]{g_line}[/]")
        return
    except ImportError:
        pass
    widths = [max(len(str(row[i])) for row in [display_headers, *rows]) for i in range(len(display_headers))]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print("\nKẾT QUẢ LLMxCPG (theo file nguồn)")
    print(border)
    print("| " + " | ".join(value.ljust(width) for value, width in zip(display_headers, widths)) + " |")
    print(border)
    for row in rows:
        print("| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |")
    print(border)
    for line in notes:
        print(line)
    print("Trạng thái:", table["status"])
    print("Metrics tính trên mẫu OK; mẫu lỗi/no_paths thể hiện qua Coverage.")
    if verdict_line:
        print(verdict_line)
    for g_line in threshold_guide:
        print(g_line)
