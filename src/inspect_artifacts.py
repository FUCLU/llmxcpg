"""Inspect intermediate Stage 1/2/3 artifacts and diagnose stage-aware resume state."""
import csv
import json
from pathlib import Path


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def latest_run_dir(results_dir: Path, dataset: str | None = None) -> Path | None:
    results_dir = Path(results_dir)
    if dataset:
        idx_data = _read_json(results_dir / "datasets_index.json")
        if isinstance(idx_data, dict):
            raw = idx_data.get("datasets", {}).get(dataset, {}).get("run_dir")
            if raw and Path(raw).is_dir():
                return Path(raw)
        from src.results_manager import discover_runs
        for run in discover_runs(results_dir):
            if dataset in run["datasets"]:
                return Path(run["run_dir"])
        return None
    latest = _read_json(results_dir / "latest.json")
    if not isinstance(latest, dict):
        return None
    raw = latest.get("run_dir")
    return Path(raw) if raw and Path(raw).is_dir() else None


def diagnose_resume_state(results_dir: Path, dataset: str | None = None) -> dict:
    """Inspect latest downloaded run (or latest run for a given dataset) to see remaining stages."""
    run_dir = latest_run_dir(results_dir, dataset=dataset)
    if not run_dir:
        target_msg = f"cho dataset '{dataset}'" if dataset else "trong results/latest.json"
        return {
            "has_run": False,
            "run_dir": None,
            "datasets": [],
            "stages_done": {},
            "pending_stages": ["q", "joern", "d"],
            "q_errors": 0,
            "no_paths": 0,
            "reason": f"Chưa có lượt chạy nào {target_msg}.",
        }
    metrics = _read_json(run_dir / "suite_metrics.json")
    if not isinstance(metrics, dict):
        return {
            "has_run": False,
            "run_dir": str(run_dir),
            "datasets": [],
            "stages_done": {},
            "pending_stages": ["q", "joern", "d"],
            "q_errors": 0,
            "no_paths": 0,
            "reason": f"Thiếu suite_metrics.json trong {run_dir}.",
        }

    data_type = metrics.get("data_type", "original")
    datasets = list(metrics.get("selected_datasets") or metrics.get("datasets", {}).keys())
    ds_map = metrics.get("datasets", {})
    q_comp = sum(int(v.get("pipeline_stages", {}).get("q", {}).get("completed_sources", 0)) for v in ds_map.values())
    q_err = sum(int(v.get("pipeline_stages", {}).get("q", {}).get("error_sources", 0)) for v in ds_map.values())
    q_tot = sum(int(v.get("pipeline_stages", {}).get("q", {}).get("total_sources", 0)) for v in ds_map.values())

    j_comp = sum(int(v.get("pipeline_stages", {}).get("joern", {}).get("completed_sources", 0)) for v in ds_map.values())
    j_err = sum(int(v.get("pipeline_stages", {}).get("joern", {}).get("error_sources", 0)) for v in ds_map.values())
    no_paths = sum(int(v.get("status_counts", {}).get("no_paths", 0)) for v in ds_map.values())

    d_comp = sum(int(v.get("pipeline_stages", {}).get("d", {}).get("completed_sources", 0)) for v in ds_map.values())
    d_err = sum(int(v.get("pipeline_stages", {}).get("d", {}).get("error_sources", 0)) for v in ds_map.values())
    gen_slices = int(metrics.get("generated_slices", 0))
    cls_slices = int(metrics.get("classified_slices", 0))

    if data_type == "slice":
        pending = ["d"] if (cls_slices < gen_slices or d_err > 0 or d_comp < q_tot) else []
        if pending:
            reason = f"Data cắt (data_slice): Stage 3 (D) mới chấm {cls_slices}/{gen_slices} slice ({d_comp}/{q_tot} file); tiếp tục Stage D."
        else:
            reason = "Data cắt (data_slice): Stage 3 (D) đã hoàn tất toàn bộ."
        stages_done = {
            "q": "Bỏ qua (data_slice)",
            "joern": f"Cắt sẵn ({gen_slices} slices)",
            "d": f"{d_comp}/{q_tot} ({cls_slices}/{gen_slices} slices, err {d_err})",
        }
    else:
        pending = []
        if (q_comp + q_err) < q_tot:
            pending.append("q")
        if pending or (j_comp + j_err) < q_comp:
            pending.append("joern")
        if pending or cls_slices < gen_slices or d_err > 0:
            pending.append("d")
        if not pending:
            pending = ["q", "joern", "d"] if q_err > 0 else []

        if (q_comp + q_err) < q_tot:
            reason = f"Stage 1 (Q) mới xong {q_comp}/{q_tot} (lỗi {q_err}); tiếp tục từ Stage Q → Joern → D."
        elif (j_comp + j_err) < q_comp:
            reason = f"Stage 1 (Q) đã xong ({q_comp}/{q_tot}), Stage 2 (Joern) mới xong {j_comp}/{q_comp}; tiếp tục từ Stage Joern → D."
        elif cls_slices < gen_slices or d_err > 0:
            reason = f"Stage 2 (Joern) đã xong ({gen_slices} slices), Stage 3 (D) mới chấm {cls_slices}/{gen_slices}; tiếp tục Stage D."
        elif q_err > 0:
            reason = f"Đã chạy qua cả 3 stage nhưng còn {q_err} mẫu q_error (và {no_paths} mẫu no_paths). Có thể bật retry_q_errors để thử lại q_error."
        else:
            reason = "Tất cả dataset & stage của lượt gần nhất đã hoàn tất."
        stages_done = {
            "q": f"{q_comp}/{q_tot} (err {q_err})",
            "joern": f"{j_comp}/{q_comp} (0-path {no_paths}, err {j_err}, {gen_slices} slices)",
            "d": f"{d_comp}/{q_tot} ({cls_slices}/{gen_slices} slices, err {d_err})",
        }

    return {
        "has_run": True,
        "run_dir": str(run_dir),
        "data_type": data_type,
        "datasets": datasets,
        "stages_done": stages_done,
        "pending_stages": pending,
        "q_errors": q_err,
        "no_paths": no_paths,
        "completed_all": bool(metrics.get("full_pipeline_completed")),
        "reason": reason,
    }


def _load_sample_rows(run_dir: Path, dataset: str | None = None, status_filter: str | None = None) -> list[dict]:
    pred_csv = run_dir / "all_predictions.csv"
    if not pred_csv.is_file():
        raise FileNotFoundError(f"Không tìm thấy all_predictions.csv trong {run_dir}")
    rows = []
    with pred_csv.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ds = row.get("dataset", "")
            st = row.get("status", "")
            if dataset and ds.lower() != dataset.lower():
                continue
            if status_filter and st.lower() != status_filter.lower():
                continue
            sdir = run_dir / ds / "samples" / row.get("sample_id", "")
            q_data = _read_json(sdir / "queries.json")
            s_data = _read_json(sdir / "slices.json")
            c_data = _read_json(sdir / "classification.json")
            rows.append({
                "index": len(rows) + 1,
                "dataset": ds,
                "sample_id": row.get("sample_id", ""),
                "file_name": row.get("file_name", ""),
                "true_class": row.get("true_class") or "?",
                "status": st,
                "prob": row.get("probability_vulnerable") or "",
                "pred_class": row.get("predicted_class") or "-",
                "q_count": len(q_data.get("queries", [])) if isinstance(q_data, dict) else 0,
                "slice_count": len(s_data.get("slices", [])) if isinstance(s_data, dict) else 0,
                "cls_count": len(c_data.get("slices", [])) if isinstance(c_data, dict) else 0,
                "sdir": sdir,
                "error": row.get("error") or "",
            })
    return rows


def _show_single_sample_detail(item: dict) -> None:
    sdir: Path = item["sdir"]
    print(f"\n=== CHI TIẾT MẪU [{item['index']}] {item['dataset'].upper()} / {item['file_name']} ===")
    print(f"Sample ID : {item['sample_id']}")
    print(f"Nhãn gốc  : {item['true_class']} | Trạng thái: {item['status']} | Dự đoán: {item['pred_class']} (P={item['prob'] or '-'})")

    src_files = sorted((sdir / "source").glob("*")) if (sdir / "source").is_dir() else []
    if src_files:
        src_lines = src_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"\n--- [Stage 0] Code gốc ({len(src_lines)} dòng: {src_files[0].name}) ---")
        for ln, line in enumerate(src_lines[:15], 1):
            print(f"  {ln:>3}: {line}")
        if len(src_lines) > 15:
            print(f"  ... (+{len(src_lines) - 15} dòng nữa)")

    s_data = _read_json(sdir / "slices.json")
    is_pre_sliced = isinstance(s_data, dict) and bool(s_data.get("pre_sliced"))

    q_data = _read_json(sdir / "queries.json")
    print("\n--- [Stage 1 - LLMxCPG-Q] CPGQL Queries ---")
    if isinstance(q_data, dict) and q_data.get("queries"):
        for idx, q in enumerate(q_data["queries"], 1):
            print(f"  [{idx}] {q}")
    elif (_read_json(sdir / "q_error.json")):
        q_err = _read_json(sdir / "q_error.json")
        print(f"  LỖI Q: {q_err.get('error')}")
    elif is_pre_sliced:
        print("  (Bỏ qua Stage 1 — dùng dữ liệu data_slice đã cắt sẵn)")
    else:
        print("  (Chưa có queries.json)")

    print("\n--- [Stage 2 - Joern] Backward Slices ---")
    if isinstance(s_data, dict):
        slices = s_data.get("slices", [])
        if is_pre_sliced:
            print(f"  Nguồn slice: data_slice (cắt sẵn) | Tổng số slice: {len(slices)}")
        else:
            print(f"  Trạng thái Joern: {s_data.get('status')} | Tổng số slice: {len(slices)}")
        for sl in slices[:3]:
            lines_list = sl.get("context_lines", [])
            print(f"\n  [Slice path-{sl.get('path_index')}] ({len(lines_list)} dòng: {lines_list[:12]}{'...' if len(lines_list) > 12 else ''})")
            for line in str(sl.get("input", "")).splitlines()[:18]:
                print(f"    | {line}")
            if len(str(sl.get("input", "")).splitlines()) > 18:
                print("    | ...")
        if len(slices) > 3:
            print(f"\n  ... (còn {len(slices) - 3} slice nữa trong {sdir})")
    elif (_read_json(sdir / "joern_error.json")):
        print(f"  LỖI JOERN: {_read_json(sdir / 'joern_error.json').get('error')}")
    else:
        print("  (Chưa chạy Stage 2 Joern)")

    c_data = _read_json(sdir / "classification.json")
    print("\n--- [Stage 3 - LLMxCPG-D] Xác suất & Logits ---")
    if isinstance(c_data, dict) and c_data.get("slices"):
        for pred in c_data["slices"][:10]:
            print(
                f"  path-{pred.get('path_index')}: P(Yes)={pred.get('probability_vulnerable'):.4f} "
                f"| pred={'Yes' if pred.get('predicted_label') else 'No'} "
                f"| tokens={pred.get('token_count')} | logits(No,Yes)={pred.get('logits_no_yes')}"
            )
        if len(c_data["slices"]) > 10:
            print(f"  ... (còn {len(c_data['slices']) - 10} slice nữa)")
    elif (_read_json(sdir / "d_error.json")):
        print(f"  LỖI D: {_read_json(sdir / 'd_error.json').get('error')}")
    else:
        print("  (Chưa chạy Stage 3 D)")


def inspect_run_samples(results_dir: Path, dataset: str | None = None,
                        status_filter: str | None = None, sample_query: str | None = None,
                        interactive: bool = False) -> int:
    """List samples and inspect Stage 1 queries, Stage 2 slices, and Stage 3 logits."""
    run_dir = latest_run_dir(results_dir)
    if dataset:
        ds_ok = False
        if run_dir:
            m = _read_json(run_dir / "suite_metrics.json")
            ds_ok = isinstance(m, dict) and any(k.lower() == dataset.lower() for k in (m.get("datasets") or {}))
        if not ds_ok:
            run_dir = latest_run_dir(results_dir, dataset=dataset) or run_dir
    if not run_dir:
        print("Chưa có lượt chạy nào trong results/latest.json.")
        return 1
    rows = _load_sample_rows(run_dir, dataset=dataset, status_filter=status_filter)
    if not rows:
        print("Không có mẫu nào khớp bộ lọc.")
        return 0

    try:
        from rich import box
        from rich.console import Console
        from rich.table import Table
        tbl = Table(title=f"DANH SÁCH MẪU & ARTIFACT TRUNG GIAN ({len(rows)} mẫu)", box=box.ROUNDED, header_style="bold cyan")
        tbl.add_column("#", justify="right", style="yellow")
        tbl.add_column("Dataset", style="cyan")
        tbl.add_column("File", style="bold white")
        tbl.add_column("Nhãn", justify="center")
        tbl.add_column("Trạng thái", justify="center")
        tbl.add_column("Queries", justify="right")
        tbl.add_column("Slices", justify="right")
        tbl.add_column("Max P(Yes)", justify="right")
        tbl.add_column("Dự đoán", justify="center")
        for r in rows:
            p_str = f"{float(r['prob']):.3f}" if r["prob"] else "-"
            tbl.add_row(str(r["index"]), r["dataset"].upper(), r["file_name"], r["true_class"],
                        r["status"], str(r["q_count"]), str(r["slice_count"]), p_str, r["pred_class"])
        Console().print(tbl)
    except ImportError:
        for r in rows:
            p_str = f"{float(r['prob']):.3f}" if r["prob"] else "-"
            print(f"[{r['index']:>3}] {r['dataset'].upper():<8} {r['file_name']:<26} true={r['true_class']:<3} status={r['status']:<13} q={r['q_count']} sl={r['slice_count']} P={p_str} pred={r['pred_class']}")

    def _find_match(query: str) -> dict | None:
        q = query.strip()
        if q.isdigit():
            idx = int(q)
            if 1 <= idx <= len(rows):
                return rows[idx - 1]
        for r in rows:
            if q in (r["file_name"], r["sample_id"]) or q.lower() in r["file_name"].lower():
                return r
        return None

    if sample_query:
        hit = _find_match(sample_query)
        if not hit:
            print(f"Không tìm thấy mẫu '{sample_query}'.")
            return 1
        _show_single_sample_detail(hit)
        return 0

    if interactive:
        while True:
            pick = input("\nNhập số thứ tự (#) hoặc tên file để xem chi tiết Query/Slice/Logits (Enter để quay lại): ").strip()
            if not pick:
                break
            hit = _find_match(pick)
            if not hit:
                print(f"Không tìm thấy '{pick}'.")
                continue
            _show_single_sample_detail(hit)
    return 0
