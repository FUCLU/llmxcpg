"""Manage downloaded runs, multi-run dataset aggregation, Markdown reports, and selective cleanup."""
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil

from src.artifact_io import write_json
from src.paper_metrics import build_paper_report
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


def _active_target_meta() -> dict:
    """Safely read current active notebook target (data_type/datasets/stages) from config.json."""
    try:
        from src.kaggle_bridge import current_notebook_target
        return current_notebook_target()
    except Exception:
        return {"data_type": None, "datasets": [], "stages": []}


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


def _build_combined_metrics(latest_by_ds: dict[str, dict], scope: str = "combined_latest_per_dataset") -> dict | None:
    """Aggregate per-dataset source metrics into one unified summary dict."""
    if not latest_by_ds:
        return None

    order = [d for d in ("primevul", "sven", "formai", "reposvul", "pkco25", "pkco") if d in latest_by_ds]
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

    modes_present = sorted({latest_by_ds[d].get("data_type") or datasets[d].get("data_type", "original") for d in order})
    return {
        "scope": scope,
        "training": False,
        "modes_present": modes_present,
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
        "sources_by_dataset": {
            d: {
                "run_dir": latest_by_ds[d]["run_dir"],
                "stamp": latest_by_ds[d]["stamp"],
                "data_type": latest_by_ds[d].get("data_type") or datasets[d].get("data_type", "original"),
            }
            for d in order
        },
    }


def collect_combined_metrics(results_dir: Path, data_type: str | None = None) -> tuple[dict | None, dict[str, dict]]:
    """Aggregate the latest downloaded metrics for each dataset (optionally filtered to one data_type)."""
    runs = discover_runs(results_dir)
    if data_type in ("original", "slice"):
        runs = [r for r in runs if r.get("data_type", "original") == data_type]
    if not runs:
        return None, {}

    latest_by_ds: dict[str, dict] = {}
    for run in runs:
        dt = run.get("data_type", "original")
        ds_dict = run["metrics"].get("datasets", {})
        for ds_name, ds_metrics in ds_dict.items():
            if ds_name in latest_by_ds:
                continue
            latest_by_ds[ds_name] = {
                "run_dir": str(run["run_dir"]),
                "stamp": run["stamp"],
                "data_type": dt,
                "metrics": ds_metrics,
            }

    scope = f"combined_{data_type}" if data_type in ("original", "slice") else "combined_latest_per_dataset"
    return _build_combined_metrics(latest_by_ds, scope=scope), latest_by_ds


def collect_runs_by_mode(results_dir: Path) -> dict[str, dict[str, dict]]:
    """Return latest run per (data_type, dataset) so original vs slice runs never overwrite each other."""
    runs = discover_runs(results_dir)
    by_mode: dict[str, dict[str, dict]] = {"original": {}, "slice": {}}
    for run in runs:
        dt = run.get("data_type", "original")
        bucket = by_mode.setdefault(dt, {})
        for ds_name, ds_metrics in (run["metrics"].get("datasets") or {}).items():
            if ds_name in bucket:
                continue
            bucket[ds_name] = {
                "run_dir": str(run["run_dir"]),
                "stamp": run["stamp"],
                "data_type": dt,
                "metrics": ds_metrics,
            }
    return by_mode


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
    for name in ("latest.json", "datasets_index.json", "combined_table.json", "paper_metrics.json", "RESULTS_SUMMARY.md"):
        p = results_dir / name
        if p.is_file():
            p.unlink(missing_ok=True)


def update_datasets_index(results_dir: Path) -> dict:
    """Persist lightweight index mapping each dataset (and mode) to its latest run directory, plus paper_metrics.json."""
    results_dir = Path(results_dir)
    combined, latest_by_ds = collect_combined_metrics(results_dir)
    if combined is None or not latest_by_ds:
        for name in ("datasets_index.json", "combined_table.json", "paper_metrics.json"):
            p = results_dir / name
            if p.is_file():
                p.unlink(missing_ok=True)
        return {"updated_at": datetime.now().astimezone().isoformat(), "datasets": {}}

    by_mode = collect_runs_by_mode(results_dir)
    active_meta = _active_target_meta()
    active_dt = active_meta.get("data_type")
    mode_combined = {
        dt: _build_combined_metrics(ds_map, scope=f"combined_{dt}")
        for dt, ds_map in by_mode.items()
        if ds_map
    }
    primary_combined = mode_combined.get(active_dt) or combined

    index = {
        "updated_at": datetime.now().astimezone().isoformat(),
        "active_data_type": active_dt,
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
        "by_mode": {
            dt: {
                ds: {
                    "run_dir": info["run_dir"],
                    "stamp": info["stamp"],
                    "classified": info["metrics"].get("successful_labeled_sources", 0),
                    "planned": info["metrics"].get("planned_source_samples", 0),
                    "coverage": info["metrics"].get("classified_coverage", 0.0),
                    "f1": info["metrics"].get("f1"),
                    "accuracy": info["metrics"].get("accuracy"),
                    "fpr": info["metrics"].get("fpr"),
                }
                for ds, info in ds_map.items()
            }
            for dt, ds_map in by_mode.items()
            if ds_map
        },
    }
    write_json(results_dir / "datasets_index.json", index)
    table = result_table(primary_combined)
    table["active_data_type"] = active_dt
    table["modes_present"] = primary_combined.get("modes_present", [])
    table["sources_by_dataset"] = primary_combined["sources_by_dataset"]
    table["by_mode"] = {
        dt: {**result_table(mc), "sources_by_dataset": mc["sources_by_dataset"]}
        for dt, mc in mode_combined.items()
        if mc
    }
    write_json(results_dir / "combined_table.json", table)
    paper = build_paper_report(latest_by_ds, by_mode)
    paper["active_data_type"] = active_dt
    write_json(results_dir / "paper_metrics.json", paper)
    return index


def _paper_legend_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """Return structured Vietnamese legend sections explaining every report column, formula, and evaluation thresholds."""
    return [
        (
            "1. Nhóm chỉ số chung & Ngưỡng đánh giá (Mức File, Mức Slice, CWE)",
            [
                ("OK/Tổng", "Ở bảng File nguồn / CWE: số file phân loại thành công (status='ok') / tổng file test. Ở bảng Mức Slice: số slice chấm thành công / tổng slice cắt ra."),
                ("Cov (Coverage)", "Tỷ lệ OK / Tổng (% mẫu ra được nhãn Yes/No). Ngưỡng: Tốt >= 90% | Trung bình 75–<90% | Cảnh báo < 75% (nhiều mẫu lỗi/no_paths sẽ gây thiên lệch chọn mẫu)."),
                ("Precision (Prec)", "TP/(TP+FP) — tỷ lệ dự đoán VULNERABLE đúng thật. Ngưỡng: Tốt >= 75% | Trung bình 55–<75% | Kém < 55% (báo động giả cao)."),
                ("Recall", "TP/(TP+FN) — tỷ lệ bắt trúng lỗ hổng thật. Ngưỡng: Tốt >= 75% | Trung bình 55–<75% | Kém < 55% (bỏ sót nhiều lỗ hổng FN)."),
                ("F1-Score (F1)", "2*TP/(2*TP+FP+FN) — trung bình điều hòa Precision & Recall. Ngưỡng: Tốt >= 75% | Trung bình 55–<75% | Kém < 55%."),
                ("Accuracy (Acc)", "(TP+TN)/OK — độ chính xác tổng thể trên mẫu OK. Ngưỡng: Tốt >= 75% | Trung bình 55–<75% | Kém < 55% (luôn đọc kèm F1 và FPR khi tập dữ liệu lệch lớp)."),
                ("FPR", "FP/(FP+TN) — tỷ lệ báo nhầm file/slice sạch thành có lỗi. Ngưỡng: Tốt <= 15% | Trung bình >15–25% | Cảnh báo > 25% (gây quá tải triage)."),
                ("TP / FP / FN / TN & Support CWE", "TP (bắt đúng lỗi), FP (báo nhầm sạch), FN (bỏ sót lỗi), TN (đoán đúng sạch). Ở bảng CWE: OK >= 20 đáng tin cậy | 5–19 tham khảo | < 5 quá ít mẫu (dễ nhảy %)."),
            ],
        ),
        (
            "2. Bảng Chất lượng Stage Q/Joern & Tỷ lệ Nén Code (Paper Sec 4.3.1)",
            [
                ("Mode", "Chế độ chạy — original (từ data_original) hoặc slice (từ data_slice)."),
                ("Stage Q", "Số file sinh query CPGQL OK / tổng file, kèm (e=...) là q_error. Ngưỡng: Tốt >= 95% (e <= 5%) | Trung bình 85–<95% | Cảnh báo < 85% (kiểm tra prompt/model Q). Nếu data_slice: SKIP."),
                ("Joern", "Số file cắt được >= 1 slice / tổng file, kèm (0p=...) là no_paths. Ngưỡng: Tốt >= 80% (0p <= 20%) | Trung bình 65–<80% | Cảnh báo < 65% (query CPGQL quá hẹp hoặc mất luồng dữ liệu). Nếu data_slice: PRE-SLICE."),
                ("Slices & LOC (Gốc / Sl)", "Tổng slice sinh ra; LOC Gốc / LOC Sl là số dòng code thực thi TB (đã bỏ dòng trống & comment). Nên thấy LOC Sl giảm rõ rệt so với LOC Gốc."),
                ("Giảm Dòng (%)", "1 - (LOC_slice / LOC_gốc). Ngưỡng: Tối ưu >= 60% (đạt mục tiêu Paper ~70–90%) | Trung bình 30–<60% | Cảnh báo < 30% (ít tác dụng cắt) hoặc > 95% kèm Recall thấp (cắt quá cụt)."),
                ("Giảm Ký Tự (%)", "1 - (Chars_slice / Chars_gốc). Ngưỡng: Tối ưu >= 60% | Trung bình 30–<60% | Cảnh báo < 30% (tiết kiệm ít token cho LLM Stage D)."),
            ],
        ),
        (
            "3. Bảng So sánh data_original vs data_slice (Paper Appendix C)",
            [
                ("File OK", "Giống OK/Tổng theo file nguồn ở từng chế độ (original vs slice)."),
                ("Acc(File) / F1(File) / FPR(File)", "Chỉ số mức file sau khi gộp tất cả slice cùng file_name bằng max P(Yes). Ngưỡng đánh giá giống Nhóm 1 (Acc/F1 >= 75% Tốt, FPR <= 15% Tốt)."),
                ("Acc(Slice) / F1(Slice)", "Chỉ số trực tiếp trên từng slice riêng lẻ (đối chiếu với bảng gốc trong paper)."),
                ("Ngưỡng lệch |Δ| (original vs slice)", "Độ chênh |Acc_orig - Acc_slice| & |F1_orig - F1_slice|: Tốt <= 3% (pipeline Q→Joern tái tạo chuẩn) | Chấp nhận >3–8% | Cảnh báo > 8% (kiểm tra Q/Joern hoặc đối chiếu bảng Tập giao chung nếu lệch mẫu)."),
            ],
        ),
        (
            "4. Bảng Độ phức tạp Code (LOC, CC, Funcs, Branches, Nesting)",
            [
                ("Files", "Số file nguồn gốc đã đo được độ phức tạp."),
                ("LOC TB", "Trung bình số dòng code thực thi/file. Ngưỡng: Ngắn/Đơn giản < 50 | Trung bình 50–150 | Dài/Phức tạp > 150 dòng (rất cần slicing chặt)."),
                ("CC TB", "Độ phức tạp vòng = 1 + số điểm rẽ nhánh. Ngưỡng: Thấp <= 10 | Trung bình >10–20 | Cao > 20 (nhiều nhánh, dễ tăng no_paths hoặc phình slice)."),
                ("Funcs", "Số hàm TB/file. Ngưỡng: <= 2 (mức đơn/hẹp hàm) | > 2 (đa hàm — đòi hỏi truy vết liên hàm inter-procedural)."),
                ("Branches", "Số nhánh rẽ (if/for/while/switch/case/?) TB/file. Ngưỡng: Ít <= 8 | Trung bình >8–20 | Dày > 20 nhánh/file."),
                ("Nesting", "Độ sâu lồng khối { } (mean / max). Ngưỡng: Nông (mean <= 3, max <= 4) | Trung bình (mean 3–4.5 hoặc max 5–6) | Sâu (mean > 4.5 hoặc max >= 7 — dễ sót kiểm tra biên)."),
            ],
        ),
        (
            "5. Bảng Khảo sát Ngưỡng γ (Paper Fig. 7 & Appendix D)",
            [
                ("Level", "Quét ngưỡng xác suất P(Yes) ở mức source (gộp max P theo file) hay slice (từng slice riêng lẻ)."),
                ("γ Paper", "Ngưỡng mặc định từ paper (PrimeVul = 0.594, FormAI = 0.547, SVEN = 0.334, ReposVul = 0.193, PKCO = 0.320)."),
                ("Acc@Paper / F1@Paper", "Accuracy và F1-Score đạt được tại ngưỡng mặc định của bài báo."),
                ("Độ lệch ngưỡng |γ* - γ Paper|", "Độ lệch so với ngưỡng tối ưu thực tế: Ổn định <= 0.10 | Lệch vừa >0.10–0.25 | Cảnh báo lệch mạnh > 0.25 (phân phối P(Yes) dịch nhiều so với paper)."),
                ("Mức tăng Best - @Paper (γ* Acc / γ* F1)", "Chênh Best Acc - Acc@Paper hoặc Best F1 - F1@Paper: < 2% (ngưỡng Paper đã gần tối ưu) | 2–5% (có dư địa tinh chỉnh) | > 5% (nên hiệu chỉnh sang γ* nếu cỡ mẫu đủ lớn)."),
            ],
        ),
    ]


def _fmt_num(val, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val}{suffix}"


def _iter_mode_paper_entries(paper: dict) -> list[tuple[str, str, dict]]:
    """Return ordered (data_type, dataset, paper_entry) across both original and slice modes."""
    by_mode = paper.get("by_mode") or {}
    entries: list[tuple[str, str, dict]] = []
    for dt in ("original", "slice"):
        for ds_name, item in (by_mode.get(dt) or {}).items():
            entries.append((dt, ds_name, item["paper"]))
    if entries:
        return entries
    return [(d_info.get("data_type", "original"), ds_name, d_info) for ds_name, d_info in (paper.get("per_dataset") or {}).items()]


def _build_paper_markdown_sections(paper: dict) -> list[str]:
    lines: list[str] = []
    per_ds = paper.get("per_dataset") or {}
    mode_entries = _iter_mode_paper_entries(paper)
    sl_by_mode = paper.get("slice_total_by_mode") or {}

    # Per-slice metrics (Paper Tables 3, 5, 7)
    if mode_entries:
        lines.extend([
            "",
            "## 2. Kết Quả Mức Slice (Per-Slice — Đối chiếu Paper Tables 3, 5, 7)",
            "",
            "| Dataset | Mode | Precision | Recall | F1-Score | Accuracy | FPR | Slice OK / Tổng | Slice Cov |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for dt, ds_name, d_info in mode_entries:
            sm = d_info["slice_metrics"]
            lines.append(
                f"| {ds_name.upper()} | `{dt}` | {_fmt_pct(sm.get('precision'))} | {_fmt_pct(sm.get('recall'))} | "
                f"{_fmt_pct(sm.get('f1'))} | {_fmt_pct(sm.get('accuracy'))} | {_fmt_pct(sm.get('fpr'))} | "
                f"{sm['classified_slices']}/{sm['generated_slices']} | {_fmt_pct(sm.get('slice_coverage'))} |"
            )
        for dt in ("original", "slice"):
            sl_m = sl_by_mode.get(dt)
            ds_cnt = len((paper.get("by_mode") or {}).get(dt) or {})
            if sl_m and ds_cnt > 1:
                lines.append(
                    f"| **TOTAL ({dt})** | `{dt}` | {_fmt_pct(sl_m.get('precision'))} | {_fmt_pct(sl_m.get('recall'))} | "
                    f"{_fmt_pct(sl_m.get('f1'))} | {_fmt_pct(sl_m.get('accuracy'))} | {_fmt_pct(sl_m.get('fpr'))} | "
                    f"{sl_m['classified_slices']}/{sl_m['generated_slices']} | {_fmt_pct(sl_m.get('slice_coverage'))} |"
                )
        lines.extend([
            "",
            "> **Ngưỡng đánh giá (Mức Slice):** `Prec / Recall / F1 / Acc`: **Tốt** `>= 75%` | **TB** `55–<75%` | **Kém** `< 55%` • "
            "`FPR`: **Tốt** `<= 15%` | **TB** `>15–25%` | **Cảnh báo** `> 25%` • "
            "`Slice Cov`: **Tốt** `>= 90%` | **TB** `75–<90%` | **Cảnh báo** `< 75%`.",
        ])

    # Stage Q / Joern & Code Reduction (Paper Section 4.3.1)
    if mode_entries:
        lines.extend([
            "",
            "## 3. Chất Lượng Stage Q / Joern & Tỷ Lệ Nén Code (Code Reduction %)",
            "",
            "| Dataset | Mode | Stage Q | Stage Joern | Tổng Slice | LOC Gốc TB | LOC Slice TB | Giảm Dòng | Giảm Ký Tự |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for dt, ds_name, d_info in mode_entries:
            sp = d_info["slicing_pipeline"]
            q_txt = "SKIP (slice)" if sp["q_skipped"] else f"{sp['q_ok']}/{sp['q_total']} (err {sp['q_error']})"
            j_txt = f"PRE-SLICE ({sp['generated_slices']})" if sp["pre_sliced"] else f"{sp['joern_ok']}/{sp['joern_total']} (0-path {sp['no_paths']})"
            lines.append(
                f"| {ds_name.upper()} | `{dt}` | {q_txt} | {j_txt} | {sp['generated_slices']} | "
                f"{_fmt_num(sp.get('avg_orig_loc'))} | {_fmt_num(sp.get('avg_slice_loc'))} | "
                f"{_fmt_pct(sp.get('line_reduction_pct'))} | {_fmt_pct(sp.get('char_reduction_pct'))} |"
            )
        lines.extend([
            "",
            "> **Ngưỡng đánh giá (Stage Q/Joern & Nén Code):** `Stage Q OK`: **Tốt** `>= 95%` | **TB** `85–<95%` | **Cảnh báo** `< 85%` • "
            "`Joern OK`: **Tốt** `>= 80%` (`0-path <= 20%`) | **TB** `65–<80%` | **Cảnh báo** `< 65%` • "
            "`Giảm Dòng / Giảm Ký Tự`: **Tối ưu** `>= 60%` | **TB** `30–<60%` | **Cảnh báo** `< 30%` (ít nén) hoặc `> 95%` kèm Recall thấp.",
        ])

    # Original vs Slice comparison (Paper Appendix C)
    comparisons = paper.get("comparisons") or []
    if comparisons:
        lines.extend([
            "",
            "## 4. So Sánh `data_original` (Full Pipeline) vs `data_slice` (Pre-Sliced)",
            "",
            "| Dataset | Chế độ | Nguồn OK/Tổng | Acc (File) | F1 (File) | FPR (File) | Acc (Slice) | F1 (Slice) | Giảm Dòng | Lượt chạy |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        mismatched_comps = []
        for comp in comparisons:
            ds_u = comp["dataset"].upper()
            matched = comp.get("matched") or {}
            if matched.get("is_mismatch"):
                mismatched_comps.append(comp)
            for mode_lbl in ("original", "slice"):
                item = comp[mode_lbl]
                src_m, sl_m, sp_m = item["source"], item["slice"], item["slicing"]
                lines.append(
                    f"| {ds_u} | `{mode_lbl}` | {src_m['successful_labeled_sources']}/{src_m['planned_source_samples']} | "
                    f"{_fmt_pct(src_m.get('accuracy'))} | {_fmt_pct(src_m.get('f1'))} | {_fmt_pct(src_m.get('fpr'))} | "
                    f"{_fmt_pct(sl_m.get('accuracy'))} | {_fmt_pct(sl_m.get('f1'))} | "
                    f"{_fmt_pct(sp_m.get('line_reduction_pct'))} | `{item['stamp']}` |"
                )
        lines.extend([
            "",
            "> **Ngưỡng so sánh (`original` vs `slice`):** Độ lệch `|Δ Acc|` & `|Δ F1|`: **Đồng nhất/Tốt** `<= 3%` | **Chấp nhận** `>3–8%` | **Cảnh báo lệch lớn** `> 8%`.",
        ])
        if mismatched_comps:
            lines.extend([
                "",
                "### Đối Chiếu Công Bằng Trên Tập Mẫu Giao Chung (Khi `LIMIT`/Số Mẫu Lệch Nhau)",
                "",
                "| Dataset | Chế độ | Giao chung (OK/Chung) | Lệch gốc (orig vs slice) | Acc (Chung) | F1 (Chung) | Prec | Recall | FPR |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|",
            ])
            for comp in mismatched_comps:
                ds_u = comp["dataset"].upper()
                m_info = comp["matched"]
                note = f"{m_info['original_total']} vs {m_info['slice_total']}"
                for mode_lbl in ("original", "slice"):
                    sub = m_info.get(mode_lbl)
                    if not sub:
                        continue
                    lines.append(
                        f"| {ds_u} | `{mode_lbl}` | {sub['classified']}/{m_info['common_sources']} | {note} | "
                        f"{_fmt_pct(sub.get('accuracy'))} | {_fmt_pct(sub.get('f1'))} | "
                        f"{_fmt_pct(sub.get('precision'))} | {_fmt_pct(sub.get('recall'))} | {_fmt_pct(sub.get('fpr'))} |"
                    )
            lines.extend([
                "",
                "> **Lưu ý Tập giao chung:** Khi tổng mẫu giữa `original` và `slice` khác nhau, chỉ đối chiếu trực tiếp qua `Acc/F1 (Chung)` ở bảng trên (ngưỡng `|Δ| <= 3%` Tốt | `>3–8%` TB | `> 8%` Cảnh báo).",
            ])

    # CWE Breakdown (Paper Tables 4 & 8)
    cwe_src = paper.get("cwe_source_total") or {}
    cwe_sl = paper.get("cwe_slice_total") or {}
    if cwe_src:
        lines.extend([
            "",
            "## 5. Phân Tích Theo CWE (Paper Tables 4 & 8)",
            "",
            "| CWE | Tổng nguồn | OK | TP | FP | FN | TN | Gaps | Acc (File) | Prec (File) | Recall (File) | F1 (File) | Acc (Slice) | F1 (Slice) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for cwe, st in cwe_src.items():
            sl_st = cwe_sl.get(cwe) or {}
            lines.append(
                f"| {cwe} | {st['total']} | {st['support']} | {st['tp']} | {st['fp']} | {st['fn']} | {st['tn']} | {st['gap']} | "
                f"{_fmt_pct(st.get('accuracy'))} | {_fmt_pct(st.get('precision'))} | {_fmt_pct(st.get('recall'))} | {_fmt_pct(st.get('f1'))} | "
                f"{_fmt_pct(sl_st.get('accuracy'))} | {_fmt_pct(sl_st.get('f1'))} |"
            )
        lines.extend([
            "",
            "> **Ngưỡng đánh giá (Theo CWE):** `Acc/Prec/Recall/F1`: **Tốt** `>= 75%` | **TB** `55–<75%` | **Kém** `< 55%` • "
            "`Cỡ mẫu (OK)`: **Đáng tin cậy** `>= 20` | **Tham khảo** `5–19` | **Quá ít** `< 5` (chỉ quan sát định tính).",
        ])

    # Complexity stats (LOC, CC, Functions, Branches, Nesting)
    comp_items = [(ds_name, d_info["complexity"]) for ds_name, d_info in per_ds.items() if d_info.get("complexity")]
    if comp_items:
        lines.extend([
            "",
            "## 6. Độ Phức Tạp Code Gốc (LOC, CC, Functions, Branches, Nesting)",
            "",
            "| Dataset | File | LOC (Mean / Min–Max) | CC (Mean / Min–Max) | Functions (Mean) | Branches (Mean) | Nesting (Mean / Max) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for ds_name, cx in comp_items:
            st = cx["stats"]
            lines.append(
                f"| {ds_name.upper()} | {cx['files_analyzed']} | "
                f"{st['loc']['mean']} ({st['loc']['min']}–{st['loc']['max']}) | "
                f"{st['cc']['mean']} ({st['cc']['min']}–{st['cc']['max']}) | "
                f"{st['functions']['mean']} | {st['branches']['mean']} | "
                f"{st['nesting']['mean']} (max {st['nesting']['max']}) |"
            )
        lines.extend([
            "",
            "> **Ngưỡng độ phức tạp Code:** `LOC TB`: `< 50` Ngắn | `50–150` TB | `> 150` Dài • "
            "`CC TB`: `<= 10` Thấp | `>10–20` TB | `> 20` Cao • "
            "`Funcs`: `<= 2` Đơn/hẹp hàm | `> 2` Liên hàm • "
            "`Branches`: `<= 8` Ít | `>8–20` TB | `> 20` Dày • "
            "`Nesting`: `mean <= 3, max <= 4` Nông | `mean > 4.5` hoặc `max >= 7` Sâu.",
        ])

    # Threshold calibration (Paper Fig. 7 & Appendix D)
    cal_items = [
        (ds_name, d_info["threshold_calibration"])
        for ds_name, d_info in per_ds.items()
        if (d_info.get("threshold_calibration") or {}).get("source") or (d_info.get("threshold_calibration") or {}).get("slice")
    ]
    if cal_items:
        lines.extend([
            "",
            "## 7. Khảo Sát Ngưỡng γ (Ngưỡng Paper vs Ngưỡng Tối Ưu — Appendix D)",
            "",
            "| Dataset | Level | γ Paper | Acc @ γ Paper | F1 @ γ Paper | γ* (Best Acc) | Best Acc | γ* (Best F1) | Best F1 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ds_name, cal in cal_items:
            for lvl in ("source", "slice"):
                sub = cal.get(lvl)
                if not sub:
                    continue
                p_r, b_a, b_f = sub["paper"], sub["best_accuracy"], sub["best_f1"]
                lines.append(
                    f"| {ds_name.upper()} | {lvl} | {p_r['gamma']} | {_fmt_pct(p_r.get('accuracy'))} | {_fmt_pct(p_r.get('f1'))} | "
                    f"{b_a['gamma']} | {_fmt_pct(b_a.get('accuracy'))} | {b_f['gamma']} | {_fmt_pct(b_f.get('f1'))} |"
                )
        lines.extend([
            "",
            "> **Ngưỡng hiệu chỉnh `γ`:** Độ lệch `|γ* - γ Paper|`: **Ổn định** `<= 0.10` | **Lệch vừa** `>0.10–0.25` | **Cảnh báo lệch mạnh** `> 0.25` • "
            "Mức tăng `Best - @Paper`: `< 2%` (khớp tốt ngưỡng Paper) | `2–5%` (có dư địa chỉnh) | `> 5%` (nên hiệu chỉnh theo `γ*` nếu đủ mẫu).",
        ])

    return lines


def _render_source_summary_md(heading: str, combined_m: dict, src_info_map: dict[str, dict]) -> list[str]:
    """Render Markdown source-level metrics + confusion matrix tables for one mode summary."""
    table = result_table(combined_m)
    out = [
        "",
        heading,
        "",
        f"- **Trạng thái:** `{table['status']}` | **Độ phủ (Coverage):** `{combined_m['classified_source_samples']}/{combined_m['planned_source_samples']}` ({_fmt_pct(combined_m['classified_coverage'])})",
        "",
        "| Dataset | Precision | Recall | F1-Score | Accuracy | FPR | OK / Tổng | Coverage | Nguồn lượt chạy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in table["rows"]:
        ds_key = row["Dataset"].lower()
        src_stamp = src_info_map.get(ds_key, {}).get("stamp", "micro-total")
        out.append(
            f"| {row['Dataset']} | {_fmt_pct(row.get('Precision'))} | {_fmt_pct(row.get('Recall'))} | "
            f"{_fmt_pct(row.get('F1-Score'))} | {_fmt_pct(row.get('Accuracy'))} | {_fmt_pct(row.get('FPR'))} | "
            f"{row['Classified']}/{row['Planned']} | {_fmt_pct(row.get('Coverage'))} | `{src_stamp}` |"
        )
    out.extend([
        "",
        "> **Ngưỡng đánh giá (Mức File):** `Prec / Recall / F1 / Acc`: **Tốt** `>= 75%` | **TB** `55–<75%` | **Kém** `< 55%` • "
        "`FPR`: **Tốt** `<= 15%` | **TB** `>15–25%` | **Cảnh báo** `> 25%` • "
        "`Coverage`: **Tốt** `>= 90%` | **TB** `75–<90%` | **Cảnh báo** `< 75%`.",
        "",
        "### Confusion Matrix & Trạng Thái Từng Stage",
        "",
        "| Dataset | TP | FP | FN | TN | Stage Q | Stage Joern | Stage D | no_paths | q_error | joern_error | d_error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds_name, ds_m in combined_m["datasets"].items():
        cm = ds_m.get("confusion_matrix") or {}
        sc = ds_m.get("status_counts") or {}
        st = ds_m.get("pipeline_stages") or {}
        q_s = st.get("q") or {}
        j_s = st.get("joern") or {}
        d_s = st.get("d") or {}
        is_slice = ds_m.get("data_type") == "slice" or q_s.get("skipped")
        q_cell = "SKIP (slice)" if is_slice else f"{q_s.get('completed_sources', 0)}/{q_s.get('total_sources', 0)}"
        j_cell = f"PRE-SLICE ({ds_m.get('generated_slices', 0)})" if is_slice else f"{j_s.get('completed_sources', 0)}/{j_s.get('total_sources', 0)}"
        out.append(
            f"| {ds_name.upper()} | {cm.get('tp', 0)} | {cm.get('fp', 0)} | {cm.get('fn', 0)} | {cm.get('tn', 0)} | "
            f"{q_cell} | {j_cell} | "
            f"{d_s.get('completed_sources', 0)}/{d_s.get('total_sources', 0)} | "
            f"{sc.get('no_paths', 0)} | {sc.get('q_error', 0)} | {sc.get('joern_error', 0)} | {sc.get('d_error', 0)} |"
        )
    out.extend([
        "",
        "> **Ngưỡng sức khỏe Pipeline:** `Stage Q OK`: **Tốt** `>= 95%` (`q_error <= 5%`) • "
        "`Stage Joern OK`: **Tốt** `>= 80%` (`no_paths <= 20%`) | **Cảnh báo** `< 65%` • "
        "`Stage D OK`: **Tốt** `>= 95%` (`d_error <= 5%`).",
    ])
    return out


def generate_markdown_summary(results_dir: Path) -> Path | None:
    """Generate results/RESULTS_SUMMARY.md with per-mode source/slice metrics, CWE, complexity, comparisons, and threshold sweep."""
    results_dir = Path(results_dir)
    summary_path = results_dir / "RESULTS_SUMMARY.md"
    combined, latest_by_ds = collect_combined_metrics(results_dir)
    if not combined:
        if summary_path.is_file():
            summary_path.unlink(missing_ok=True)
        return None

    by_mode = collect_runs_by_mode(results_dir)
    active_meta = _active_target_meta()
    active_dt = active_meta.get("data_type")
    active_ds = ", ".join(active_meta.get("datasets") or []) or "-"
    paper = build_paper_report(latest_by_ds, by_mode)
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    present_modes = [dt for dt in ("original", "slice") if by_mode.get(dt)]
    lines = [
        "# LLMxCPG — Báo Cáo Kết Quả Thực Nghiệm (Tổng Hợp Theo Paper)",
        "",
        f"- **Cập nhật lúc:** `{now_str}`",
        f"- **Cấu hình đang Active:** `data_{active_dt or 'unknown'}` ({active_ds})",
        f"- **Chế độ dữ liệu hiện có trên máy:** {', '.join(f'`data_{m}`' for m in present_modes) or '`N/A`'}",
    ]
    for dt in present_modes:
        ds_map = by_mode[dt]
        mode_m = _build_combined_metrics(ds_map, scope=f"combined_{dt}")
        if not mode_m:
            continue
        active_tag = " [ACTIVE]" if dt == active_dt else ""
        sec_idx = "1A" if len(present_modes) > 1 and dt == "original" else ("1B" if len(present_modes) > 1 else "1")
        lines.extend(_render_source_summary_md(
            f"## {sec_idx}. Bảng Metrics Mức File Nguồn — Chế độ `data_{dt}`{active_tag} (Max P(Yes))",
            mode_m,
            ds_map,
        ))

    lines.extend(_build_paper_markdown_sections(paper))

    # Unclassified breakdown across latest per-dataset runs
    unclassified_rows: list[tuple[str, str, str, str, str]] = []
    for ds_name, info in latest_by_ds.items():
        pred_csv = Path(info["run_dir"]) / ds_name / "predictions.csv"
        if not pred_csv.is_file():
            continue
        with pred_csv.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                st = row.get("status", "")
                if st != "ok":
                    err = (row.get("error") or "").replace("\n", " ")[:120]
                    unclassified_rows.append((ds_name.upper(), row.get("file_name", ""), row.get("true_class", "?"), st, err))

    if unclassified_rows:
        lines.extend([
            "",
            f"## 8. Mẫu Chưa Phân Loại ({len(unclassified_rows)} mẫu)",
            "",
            "| Dataset | File | Nhãn gốc | Trạng thái | Ghi chú |",
            "|---|---|---|---|---|",
        ])
        for ds_u, fname, tcls, st, err in unclassified_rows[:80]:
            lines.append(f"| {ds_u} | `{fname}` | {tcls} | `{st}` | {err or '-'} |")
        if len(unclassified_rows) > 80:
            lines.append(f"\n*... và {len(unclassified_rows) - 80} mẫu khác (xem `unclassified_sources.csv`).*")

    lines.extend([
        "",
        "## 8. Chú Thích Chi Tiết Các Chỉ Số & Ký Hiệu Đánh Giá",
    ])
    for sec_title, items in _paper_legend_sections():
        lines.extend(["", f"### {sec_title}", ""])
        for term, desc in items:
            lines.append(f"- **`{term}`**: {desc}")

    summary_path = results_dir / "RESULTS_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def _print_paper_tables(paper: dict) -> None:
    """Render paper-aligned slice, code-reduction, comparison, CWE, complexity, and threshold tables."""
    per_ds = paper.get("per_dataset") or {}
    sl_tot = paper.get("slice_total")
    if not per_ds:
        return

    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        console = Console()
        has_rich = True
    except ImportError:
        console = None
        has_rich = False

    def _emit_table(title: str, cols: list[tuple[str, str]], rows: list[list[str]], notes: list[str] | None = None) -> None:
        if not rows:
            return
        if has_rich and console is not None:
            from rich.markup import escape as _esc
            tbl = Table(title=title, box=box.ROUNDED, header_style="bold cyan", padding=(0, 1))
            for idx, (col_name, align) in enumerate(cols):
                tbl.add_column(col_name, justify=align, style="bold white" if idx == 0 else None, no_wrap=True)
            for r in rows:
                tbl.add_row(*r)
            console.print()
            console.print(tbl)
            for line in (notes or []):
                console.print(f"  [dim]{_esc(line)}[/]")
            return
        print(f"\n=== {title} ===")
        headers = [c[0] for c in cols]
        print(" | ".join(headers))
        for r in rows:
            print(" | ".join(r))
        for line in (notes or []):
            print(f"  - {line}")

    mode_entries = _iter_mode_paper_entries(paper)
    sl_by_mode = paper.get("slice_total_by_mode") or {}

    # 1. Per-slice metrics (Paper Tables 3, 5, 7)
    sl_rows = []
    for dt, ds_name, d_info in mode_entries:
        sm = d_info["slice_metrics"]
        sl_rows.append([
            ds_name.upper(), dt,
            _fmt_pct(sm.get("precision")), _fmt_pct(sm.get("recall")),
            _fmt_pct(sm.get("f1")), _fmt_pct(sm.get("accuracy")), _fmt_pct(sm.get("fpr")),
            f"{sm['classified_slices']}/{sm['generated_slices']}", _fmt_pct(sm.get("slice_coverage")),
        ])
    for dt in ("original", "slice"):
        sl_m = sl_by_mode.get(dt)
        ds_cnt = len((paper.get("by_mode") or {}).get(dt) or {})
        if sl_m and ds_cnt > 1:
            sl_rows.append([
                f"TOTAL ({dt})", dt,
                _fmt_pct(sl_m.get("precision")), _fmt_pct(sl_m.get("recall")),
                _fmt_pct(sl_m.get("f1")), _fmt_pct(sl_m.get("accuracy")), _fmt_pct(sl_m.get("fpr")),
                f"{sl_m['classified_slices']}/{sl_m['generated_slices']}", _fmt_pct(sl_m.get("slice_coverage")),
            ])
    _emit_table(
        "KẾT QUẢ MỨC SLICE (Per-Slice — Đối chiếu Paper Tables 3, 5, 7)",
        [("Dataset", "left"), ("Mode", "center"), ("Prec", "right"), ("Recall", "right"), ("F1", "right"),
         ("Acc", "right"), ("FPR", "right"), ("OK/Tổng", "right"), ("Cov", "right")],
        sl_rows,
        notes=[
            "Ngưỡng (Mức Slice): Prec / Recall / F1 / Acc: Tốt >= 75% | TB 55–<75% | Kém < 55% (đọc Acc cùng F1 & FPR).",
            "FPR: Tốt <= 15% | TB >15–25% | Cảnh báo > 25%  |  Cov (Slice): Tốt >= 90% | TB 75–<90% | Cảnh báo < 75%.",
        ],
    )

    # 2. Query & Code Reduction (Paper Sec 4.3.1)
    red_rows = []
    for dt, ds_name, d_info in mode_entries:
        sp = d_info["slicing_pipeline"]
        q_txt = "SKIP" if sp["q_skipped"] else f"{sp['q_ok']}/{sp['q_total']} (e={sp['q_error']})"
        j_txt = "PRE-SLICE" if sp["pre_sliced"] else f"{sp['joern_ok']}/{sp['joern_total']} (0p={sp['no_paths']})"
        red_rows.append([
            ds_name.upper(), dt, q_txt, j_txt, str(sp["generated_slices"]),
            _fmt_num(sp.get("avg_orig_loc")), _fmt_num(sp.get("avg_slice_loc")),
            _fmt_pct(sp.get("line_reduction_pct")), _fmt_pct(sp.get("char_reduction_pct")),
        ])
    _emit_table(
        "CHẤT LƯỢNG STAGE Q/JOERN & TỶ LỆ NÉN CODE (Paper Sec 4.3.1)",
        [("Dataset", "left"), ("Mode", "center"), ("Stage Q", "right"), ("Joern", "right"), ("Slices", "right"),
         ("LOC Gốc", "right"), ("LOC Sl", "right"), ("Giảm Dòng", "right"), ("Giảm Ký Tự", "right")],
        red_rows,
        notes=[
            "Ngưỡng Pipeline: Stage Q OK: Tốt >= 95% (e <= 5%) | TB 85–<95% | Cảnh báo < 85%  |  Joern OK: Tốt >= 80% (0p <= 20%) | TB 65–<80% | Cảnh báo < 65%.",
            "Ngưỡng Nén Code (Giảm Dòng / Giảm Ký Tự): Tối ưu >= 60% (Paper ~70–90%) | TB 30–<60% | Cảnh báo < 30% (ít nén) hoặc > 95% kèm Recall thấp.",
        ],
    )

    # 3. Original vs Slice comparison (if both exist for any dataset)
    cmp_rows = []
    matched_rows = []
    for comp in (paper.get("comparisons") or []):
        ds_u = comp["dataset"].upper()
        for mode_lbl in ("original", "slice"):
            item = comp[mode_lbl]
            src_m, sl_m, sp_m = item["source"], item["slice"], item["slicing"]
            cmp_rows.append([
                ds_u, mode_lbl,
                f"{src_m['successful_labeled_sources']}/{src_m['planned_source_samples']}",
                _fmt_pct(src_m.get("accuracy")), _fmt_pct(src_m.get("f1")), _fmt_pct(src_m.get("fpr")),
                _fmt_pct(sl_m.get("accuracy")), _fmt_pct(sl_m.get("f1")),
                _fmt_pct(sp_m.get("line_reduction_pct")),
            ])
        m_info = comp.get("matched") or {}
        if m_info.get("is_mismatch"):
            note = f"{m_info['original_total']} vs {m_info['slice_total']}"
            for mode_lbl in ("original", "slice"):
                sub = m_info.get(mode_lbl)
                if not sub:
                    continue
                matched_rows.append([
                    ds_u, mode_lbl, f"{sub['classified']}/{m_info['common_sources']}", note,
                    _fmt_pct(sub.get("precision")), _fmt_pct(sub.get("recall")),
                    _fmt_pct(sub.get("f1")), _fmt_pct(sub.get("accuracy")), _fmt_pct(sub.get("fpr")),
                ])
    _emit_table(
        "SO SÁNH DATA_ORIGINAL vs DATA_SLICE (Paper Appendix C)",
        [("Dataset", "left"), ("Mode", "center"), ("File OK", "right"), ("Acc(File)", "right"), ("F1(File)", "right"),
         ("FPR(File)", "right"), ("Acc(Slice)", "right"), ("F1(Slice)", "right"), ("Giảm Dòng", "right")],
        cmp_rows,
        notes=[
            "Ngưỡng lệch |Δ Acc| & |Δ F1| (original vs slice): Đồng nhất/Tốt <= 3% | Chấp nhận >3–8% | Cảnh báo lệch lớn > 8% (xem bảng Tập giao chung nếu lệch mẫu).",
        ],
    )
    if matched_rows:
        _emit_table(
            "⚠ ĐỐI CHIẾU TẬP GIAO CHUNG (Do Số Mẫu Original vs Slice Lệch Nhau)",
            [("Dataset", "left"), ("Mode", "center"), ("OK/Chung", "right"), ("Gốc (O vs S)", "center"),
             ("Prec", "right"), ("Recall", "right"), ("F1", "right"), ("Acc", "right"), ("FPR", "right")],
            matched_rows,
            notes=[
                "Chỉ kết luận so sánh khi đối chiếu trên tập giao chung này (ngưỡng |Δ| <= 3% Tốt | >3–8% TB | > 8% Cảnh báo).",
            ],
        )

    # 4. CWE Breakdown (Paper Tables 4 & 8)
    cwe_src = paper.get("cwe_source_total") or {}
    cwe_sl = paper.get("cwe_slice_total") or {}
    cwe_rows = []
    for cwe, st in cwe_src.items():
        sl_st = cwe_sl.get(cwe) or {}
        cwe_rows.append([
            cwe, f"{st['support']}/{st['total']}",
            f"{st['tp']}/{st['fp']}/{st['fn']}/{st['tn']}",
            _fmt_pct(st.get("accuracy")), _fmt_pct(st.get("precision")),
            _fmt_pct(st.get("recall")), _fmt_pct(st.get("f1")),
            _fmt_pct(sl_st.get("accuracy")), _fmt_pct(sl_st.get("f1")),
        ])
    _emit_table(
        "PHÂN TÍCH THEO CWE (Paper Tables 4 & 8)",
        [("CWE", "left"), ("OK/Tổng", "right"), ("TP/FP/FN/TN", "center"), ("Acc(File)", "right"),
         ("Prec", "right"), ("Recall", "right"), ("F1(File)", "right"), ("Acc(Slice)", "right"), ("F1(Slice)", "right")],
        cwe_rows,
        notes=[
            "Ngưỡng (Theo CWE): Acc/Prec/Recall/F1: Tốt >= 75% | TB 55–<75% | Kém < 55%  |  Độ tin cậy theo cỡ mẫu OK: >= 20 Đáng tin | 5–19 Tham khảo | < 5 Quá ít mẫu.",
        ],
    )

    # 5. Complexity stats (LOC, CC, Functions, Branches, Nesting)
    cx_rows = []
    for dt, ds_name, d_info in mode_entries:
        cx = d_info.get("complexity")
        if not cx:
            continue
        st = cx["stats"]
        cx_rows.append([
            ds_name.upper(), dt, str(cx["files_analyzed"]),
            str(st["loc"]["mean"]), str(st["cc"]["mean"]),
            str(st["functions"]["mean"]), str(st["branches"]["mean"]),
            f"{st['nesting']['mean']} (max {st['nesting']['max']})",
        ])
    _emit_table(
        "ĐỘ PHỨC TẠP CODE GỐC (LOC, CC, Funcs, Branches, Nesting)",
        [("Dataset", "left"), ("Mode", "center"), ("Files", "right"), ("LOC TB", "right"), ("CC TB", "right"),
         ("Funcs", "right"), ("Branches", "right"), ("Nesting", "right")],
        cx_rows,
        notes=[
            "Ngưỡng Complexity: LOC TB: < 50 Ngắn | 50–150 TB | > 150 Dài  •  CC TB: <= 10 Thấp | >10–20 TB | > 20 Cao  •  Funcs: <= 2 Đơn hàm | > 2 Liên hàm.",
            "Branches TB: <= 8 Ít | >8–20 TB | > 20 Dày  •  Nesting: mean <= 3, max <= 4 Nông | mean > 4.5 hoặc max >= 7 Sâu (dễ bỏ sót guard/bounds check).",
        ],
    )

    # 6. Threshold calibration (Paper Fig. 7 & Appendix D)
    cal_rows = []
    for dt, ds_name, d_info in mode_entries:
        cal = d_info.get("threshold_calibration") or {}
        for lvl in ("source", "slice"):
            sub = cal.get(lvl)
            if not sub:
                continue
            p_r, b_a, b_f = sub["paper"], sub["best_accuracy"], sub["best_f1"]
            cal_rows.append([
                ds_name.upper(), dt, lvl,
                str(p_r["gamma"]), _fmt_pct(p_r.get("accuracy")), _fmt_pct(p_r.get("f1")),
                str(b_a["gamma"]), _fmt_pct(b_a.get("accuracy")),
                str(b_f["gamma"]), _fmt_pct(b_f.get("f1")),
            ])
    _emit_table(
        "KHẢO SÁT NGƯỠNG γ (Ngưỡng Paper vs Ngưỡng Tối Ưu — Appendix D)",
        [("Dataset", "left"), ("Mode", "center"), ("Level", "center"), ("γ Paper", "right"), ("Acc@Paper", "right"),
         ("F1@Paper", "right"), ("γ* Acc", "right"), ("Best Acc", "right"), ("γ* F1", "right"), ("Best F1", "right")],
        cal_rows,
        notes=[
            "Ngưỡng (Khảo sát γ): Độ lệch |γ* - γ Paper|: Ổn định <= 0.10 | Lệch vừa >0.10–0.25 | Cảnh báo lệch phân phối mạnh > 0.25.",
            "Mức cải thiện (Best - @Paper): < 2% (ngưỡng Paper đã gần tối ưu) | 2–5% (có dư địa tinh chỉnh) | > 5% (nên hiệu chỉnh sang γ* nếu cỡ mẫu đủ lớn).",
        ],
    )

    sections = _paper_legend_sections()
    section_colors = [
        "bold bright_green",
        "bold bright_yellow",
        "bold bright_cyan",
        "bold bright_magenta",
        "bold bright_red",
    ]
    if has_rich and console is not None:
        from rich.markup import escape as _esc
        console.print()
        console.print("[bold bright_white underline]CHÚ THÍCH CHI TIẾT CÁC CHỈ SỐ ĐÁNH GIÁ[/]")
        for idx, (sec_title, items) in enumerate(sections):
            sec_style = section_colors[idx % len(section_colors)]
            console.print(f"\n[{sec_style}]{_esc(sec_title)}[/]")
            for term, desc in items:
                console.print(f"  [{sec_style}]•[/] [bold white]{_esc(term)}:[/] {_esc(desc)}")
    else:
        print("\n=== CHÚ THÍCH CHI TIẾT CÁC CHỈ SỐ ĐÁNH GIÁ ===")
        for sec_title, items in sections:
            print(f"\n{sec_title}")
            for term, desc in items:
                print(f"  • {term}: {desc}")


def _runs_to_maps(runs: list[dict], dataset_filter: str | None = None) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """Build (latest_by_ds, by_mode) dictionaries from an ordered run list (optionally restricted to one dataset)."""
    ds_target = dataset_filter.strip().lower() if dataset_filter else None
    latest_by_ds: dict[str, dict] = {}
    by_mode: dict[str, dict[str, dict]] = {"original": {}, "slice": {}}
    for run in runs:
        dt = run.get("data_type", "original")
        ds_dict = run["metrics"].get("datasets", {})
        for ds_name, ds_metrics in ds_dict.items():
            if ds_target and ds_name.lower() != ds_target:
                continue
            entry = {
                "run_dir": str(run["run_dir"]),
                "stamp": run["stamp"],
                "data_type": dt,
                "metrics": ds_metrics,
            }
            if ds_name not in latest_by_ds:
                latest_by_ds[ds_name] = entry
            bucket = by_mode.setdefault(dt, {})
            if ds_name not in bucket:
                bucket[ds_name] = entry
    return latest_by_ds, by_mode


def print_combined_report(
    results_dir: Path,
    run_idx: int | None = None,
    data_type: str | None = None,
    dataset: str | None = None,
) -> int:
    """Synchronize indexes, render report tables (full workspace or filtered to a specific run/mode/dataset)."""
    results_dir = Path(results_dir)
    sync_results_state(results_dir)
    all_runs = discover_runs(results_dir)
    if not all_runs:
        print("Chưa có kết quả nào trong results/.")
        return 1

    ds_norm = dataset.strip().lower() if dataset else None
    dt_norm = data_type.strip().lower() if data_type else None
    is_filtered = any(x is not None for x in (run_idx, dt_norm, ds_norm))

    if is_filtered:
        selected_runs = list(all_runs)
        if run_idx is not None:
            selected_runs = [r for r in selected_runs if r["index"] == run_idx]
            if not selected_runs:
                print(f"✘ Không tìm thấy lượt chạy #{run_idx} trong results/. (Dùng 'runs' để xem danh sách.)")
                return 1
        if dt_norm in ("original", "slice"):
            selected_runs = [r for r in selected_runs if r.get("data_type", "original") == dt_norm]
        if ds_norm:
            selected_runs = [r for r in selected_runs if ds_norm in (r["metrics"].get("datasets") or {})]
        if not selected_runs:
            print(f"✘ Không có kết quả nào khớp bộ lọc (run={run_idx}, mode={dt_norm}, dataset={ds_norm}).")
            return 1

        latest_by_ds, by_mode = _runs_to_maps(selected_runs, dataset_filter=ds_norm)
        active_meta = _active_target_meta()
        active_dt = active_meta.get("data_type")
        if run_idx is not None:
            picked = selected_runs[0]
            print(f"\n• Đang xem Report riêng của phiên #{picked['index']}: {picked['stamp']} (data_{picked['data_type']} | {', '.join(picked['datasets'])} | {picked['status']})")
            if picked["status"] != "FINISHED":
                print("  ⚠ Lưu ý: Lượt chạy này chưa hoàn tất 100% stage (có thể dùng 'resume' hoặc 'clean' nếu cần bản sạch).")
        else:
            print(f"\n• Đang xem Report đã lọc (mode={dt_norm or 'all'}, dataset={ds_norm or 'all'}, số lượt khớp={len(selected_runs)})")

        present_modes = [dt for dt in ("original", "slice") if by_mode.get(dt)]
        for dt in present_modes:
            ds_map = by_mode[dt]
            mode_m = _build_combined_metrics(ds_map, scope=f"filtered_{dt}")
            if not mode_m:
                continue
            active_lbl = " [ACTIVE]" if dt == active_dt else ""
            title_lbl = "KẾT QUẢ PHIÊN ĐÃ CHỌN" if run_idx is not None else "TỔNG HỢP THEO BỘ LỌC"
            print(f"\n=== {title_lbl} · DATA_{dt.upper()}{active_lbl} (MỨC FILE NGUỒN) ===")
            print_result_table(result_table(mode_m))
            for ds, info in ds_map.items():
                print(f"  • {ds.upper()} ({dt}): {info['stamp']}")

        paper = build_paper_report(latest_by_ds, by_mode)
        _print_paper_tables(paper)
        print("\n(Chế độ xem lọc/từng phiên — không ghi đè RESULTS_SUMMARY.md tổng hợp chung trên đĩa.)")
        return 0

    summary_path = results_dir / "RESULTS_SUMMARY.md"
    paper_path = results_dir / "paper_metrics.json"
    latest_dir = _latest_run_path(results_dir)
    latest_meta = _read_json(results_dir / "latest.json") or {}
    active_meta = _active_target_meta()
    active_dt = active_meta.get("data_type")
    active_ds = ", ".join(active_meta.get("datasets") or []) or "-"
    combined, latest_by_ds = collect_combined_metrics(results_dir)
    by_mode = collect_runs_by_mode(results_dir)

    print(f"\n• Cấu hình đang Active: data_{active_dt or 'unknown'} ({active_ds})")
    if latest_meta.get("data_type"):
        lds = ", ".join(latest_meta.get("datasets") or [])
        print(f"• Lượt tải mới nhất (latest.json): data_{latest_meta['data_type']} ({lds})")

    if latest_dir and (latest_dir / "suite_metrics.json").is_file():
        print(f"\n=== KẾT QUẢ LƯỢT MỚI NHẤT TRÊN ĐĨA ({latest_dir.parent.name}) ===")
        latest_table = save_result_table(latest_dir)
        print_result_table(latest_table)
    elif combined:
        print_result_table(result_table(combined))
    else:
        print("Chưa có kết quả nào trong results/.")
        return 1

    present_modes = [dt for dt in ("original", "slice") if by_mode.get(dt)]
    for dt in present_modes:
        ds_map = by_mode[dt]
        mode_m = _build_combined_metrics(ds_map, scope=f"combined_{dt}")
        if not mode_m:
            continue
        active_lbl = " [ACTIVE]" if dt == active_dt else ""
        print(f"\n=== TỔNG HỢP CHẾ ĐỘ DATA_{dt.upper()}{active_lbl} (MỨC FILE NGUỒN) ===")
        print_result_table(result_table(mode_m))
        for ds, info in ds_map.items():
            print(f"  • {ds.upper()} ({dt}): {info['stamp']}")

    paper = _read_json(paper_path) or build_paper_report(latest_by_ds, by_mode)
    _print_paper_tables(paper)
    if summary_path.is_file():
        print(f"\nĐã cập nhật báo cáo Markdown: {summary_path}")
    if paper_path.is_file():
        print(f"Đã cập nhật số liệu JSON theo paper: {paper_path}")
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
