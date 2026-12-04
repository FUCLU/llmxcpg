"""Small, dependency-free report shared by Kaggle and the local downloader."""
import json
from pathlib import Path

from reproduction.artifact_io import write_json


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
        planned = values["planned_source_samples"]
        classified = values["successful_labeled_sources"]
        rows.append({"Dataset": name.upper() if name in metrics["datasets"] else name,
                     "Precision": values.get("precision"), "Recall": values.get("recall"),
                     "F1-Score": values.get("f1"), "Accuracy": values.get("accuracy"),
                     "FPR": _compute_fpr(values),
                     "Classified": classified, "Planned": planned,
                     "Coverage": classified / planned if planned else 0,
                     "Confusion": values.get("confusion_matrix") or {},
                     "StatusCounts": values.get("status_counts") or {}})
    return {"scope": "full_pipeline_four_test_sets", "training": False,
            "evaluation_unit": "source record", "status": run_status(metrics),
            "metric_note": "Metrics exclude failed/unclassified sources; read coverage with scores.",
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
    rows = []
    for row in table["rows"]:
        scores = ["N/A" if row.get(key) is None else f"{row[key]:.2%}" for key in headers[1:6]]
        rows.append([row["Dataset"], *scores, f"{row['Classified']}/{row['Planned']}", f"{row['Coverage']:.2%}"])
    widths = [max(len(str(row[i])) for row in [headers, *rows]) for i in range(len(headers))]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    print("\nKẾT QUẢ LLMxCPG TỪ KAGGLE (theo bản ghi nguồn)")
    print(border)
    print("| " + " | ".join(value.ljust(width) for value, width in zip(headers, widths)) + " |")
    print(border)
    for row in rows:
        print("| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |")
    print(border)
    print("Pipeline:", table["status"])
    print("Metrics chỉ tính mẫu phân loại thành công; N/A = chưa có số liệu.")
