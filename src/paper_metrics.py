"""Paper-aligned evaluation metrics for LLMxCPG (per-slice, CWE, code reduction, complexity, and threshold calibration)."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from reproduction.evaluation_data import KNOWN_DATASET_ORDER, THRESHOLDS, discover_data_catalog

ROOT = Path(__file__).resolve().parents[1]

_COMMENT_BLOCK_RE = re.compile(r"/\*[\s\S]*?\*/")
_COMMENT_LINE_RE = re.compile(r"//[^\n]*")
_STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_BRANCH_TOKEN_RE = re.compile(r"\b(?:if|for|while|switch|case)\b|\?")
_DECISION_OP_RE = re.compile(r"\b(?:if|else\s+if|for|while|case)\b|\?|\&\&|\|\|")
_FUNC_DEF_RE = re.compile(
    r"(?m)^[ \t]*(?:[A-Za-z_][\w\s\*&:<>~]*?)\s+([A-Za-z_~]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?\{"
)
_CONTROL_KW = frozenset({"if", "for", "while", "switch", "else", "catch"})


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def compute_binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Compute Accuracy, Precision, Recall, F1-score, and FPR from confusion counts."""
    good = tp + fp + fn + tn
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support": good,
        "accuracy": (tp + tn) / good if good else None,
        "precision": (tp / (tp + fp) if (tp + fp) else 0.0) if good else None,
        "recall": (tp / (tp + fn) if (tp + fn) else 0.0) if good else None,
        "f1": (2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0) if good else None,
        "fpr": (fp / (fp + tn) if (fp + tn) else None) if good else None,
    }


def _strip_slice_wrapper(text: str) -> str:
    cleaned = text or ""
    if cleaned.startswith("### Source Code:"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = re.sub(r"^```(?:c|cpp)?\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned


def _strip_comments_and_strings(code: str) -> str:
    no_str = _STRING_LIT_RE.sub('""', code)
    no_blk = _COMMENT_BLOCK_RE.sub("", no_str)
    return _COMMENT_LINE_RE.sub("", no_blk)


def measure_c_complexity(code: str) -> dict:
    """Compute paper Appendix A metrics: LOC, CC, Functions, Branches, and Nesting Depth."""
    normalized = re.sub(r"(?m)^(File number \d+:)[ \t]*$", r"// \1", _strip_slice_wrapper(code))
    no_blk = _COMMENT_BLOCK_RE.sub(lambda m: "\n" * m.group(0).count("\n"), normalized)
    no_comments = _COMMENT_LINE_RE.sub("", no_blk)
    loc = sum(1 for ln in no_comments.splitlines() if ln.strip())

    clean = _strip_comments_and_strings(normalized)
    branches = len(_BRANCH_TOKEN_RE.findall(clean))
    decisions = len(_DECISION_OP_RE.findall(clean))
    cc = 1 + decisions

    func_names = [m.group(1) for m in _FUNC_DEF_RE.finditer(clean) if m.group(1) not in _CONTROL_KW]
    functions = len(func_names)

    depth = 0
    max_depth = 0
    for ch in clean:
        if ch == "{":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch == "}":
            depth = max(0, depth - 1)

    return {
        "loc": loc,
        "cc": cc,
        "functions": functions,
        "branches": branches,
        "nesting": max_depth,
    }


def _load_original_code_lookup(data_root: Path | None = None) -> dict[str, dict[str, str]]:
    """Map dataset -> {file_name: original_code} from data/data_original/*.json for reduction/complexity baselines."""
    catalog = discover_data_catalog(data_root or (ROOT / "data"))
    orig_entry = catalog.get("original") or {}
    lookup: dict[str, dict[str, str]] = {}
    for ds_name, spec in (orig_entry.get("datasets") or {}).items():
        rows = _read_json(Path(spec["path"]))
        if not isinstance(rows, list):
            continue
        by_fn: dict[str, str] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            fn = str(r.get("file_name") or "").strip()
            code = r.get("code") if isinstance(r.get("code"), str) else r.get("input")
            if fn and isinstance(code, str) and code.strip():
                by_fn[fn] = code
        if by_fn:
            lookup[ds_name] = by_fn
    return lookup


def _load_slice_predictions(ds_dir: Path) -> list[dict]:
    """Read per-slice predictions from slice_predictions.json or fallback to sample classification.json files."""
    sp = _read_json(ds_dir / "slice_predictions.json")
    if isinstance(sp, list):
        return sp
    rows: list[dict] = []
    samples_dir = ds_dir / "samples"
    if not samples_dir.is_dir():
        return rows
    for c_file in sorted(samples_dir.glob("*/classification.json")):
        data = _read_json(c_file)
        if isinstance(data, dict) and isinstance(data.get("slices"), list):
            rows.extend(data["slices"])
    return rows


def _load_source_rows(ds_dir: Path) -> list[dict]:
    pred_csv = ds_dir / "predictions.csv"
    if not pred_csv.is_file():
        return []
    with pred_csv.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _update_cm(cm: Counter, true_lbl: int | None, pred_lbl: int | None) -> None:
    if true_lbl is None or pred_lbl is None:
        return
    if true_lbl == 1 and pred_lbl == 1:
        cm["tp"] += 1
    elif true_lbl == 0 and pred_lbl == 1:
        cm["fp"] += 1
    elif true_lbl == 1 and pred_lbl == 0:
        cm["fn"] += 1
    elif true_lbl == 0 and pred_lbl == 0:
        cm["tn"] += 1


def _parse_cwe_tags(raw_cwe: str | None) -> list[str]:
    text = (raw_cwe or "").strip()
    if not text or text.upper() == "N/A":
        return ["N/A"]
    parts = [p.strip() for p in re.split(r"[;,|]", text) if p.strip()]
    return parts or ["N/A"]


def _threshold_eval(items: list[tuple[int, float]], gamma: float) -> dict:
    tp = fp = fn = tn = 0
    for y_true, prob in items:
        y_pred = 1 if prob >= gamma else 0
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        elif y_true == 1 and y_pred == 0:
            fn += 1
        else:
            tn += 1
    return {"gamma": round(gamma, 4), **compute_binary_metrics(tp, fp, fn, tn)}


def _calibrate_thresholds(items: list[tuple[int, float]], paper_gamma: float) -> dict | None:
    if not items:
        return None
    grid = [round(x * 0.1, 2) for x in range(1, 10)]
    curve = [_threshold_eval(items, g) for g in grid]
    candidates = sorted({round(p, 4) for _, p in items} | {round(paper_gamma, 4)} | set(grid))
    all_evals = [_threshold_eval(items, g) for g in candidates]
    best_acc = max(
        all_evals,
        key=lambda r: (r["accuracy"] if r["accuracy"] is not None else -1.0, r["f1"] or -1.0, -abs(r["gamma"] - paper_gamma)),
    )
    best_f1 = max(
        all_evals,
        key=lambda r: (r["f1"] if r["f1"] is not None else -1.0, r["accuracy"] or -1.0, -abs(r["gamma"] - paper_gamma)),
    )
    paper_row = _threshold_eval(items, paper_gamma)
    return {
        "paper": paper_row,
        "best_accuracy": best_acc,
        "best_f1": best_f1,
        "curve": curve,
    }


def analyze_dataset_run(
    ds_name: str,
    run_dir: Path,
    ds_metrics: dict,
    orig_lookup: dict[str, dict[str, str]] | None = None,
) -> dict:
    """Compute all paper-aligned metrics for a single (dataset, run_dir) pair."""
    run_dir = Path(run_dir)
    ds_dir = run_dir / ds_name
    orig_lookup = orig_lookup if orig_lookup is not None else _load_original_code_lookup()
    data_type = ds_metrics.get("data_type") or (_read_json(run_dir / "suite_config.json") or {}).get("data_type", "original")
    threshold = float(ds_metrics.get("threshold", THRESHOLDS.get(ds_name, 0.5)))

    src_rows = _load_source_rows(ds_dir)
    slice_preds = _load_slice_predictions(ds_dir)

    # 1. Per-slice metrics & map source_id -> metadata
    src_by_id: dict[str, dict] = {}
    for row in src_rows:
        src_by_id[row.get("sample_id", "")] = row

    sl_cm: Counter = Counter()
    sl_items: list[tuple[int, float]] = []
    cwe_slice_cms: dict[str, Counter] = {}
    for sp in slice_preds:
        if sp.get("status") != "ok":
            continue
        t_lbl = sp.get("true_label")
        p_lbl = sp.get("predicted_label")
        prob = sp.get("probability_vulnerable")
        if t_lbl in (0, 1) and p_lbl in (0, 1):
            _update_cm(sl_cm, int(t_lbl), int(p_lbl))
            if isinstance(prob, (int, float)):
                sl_items.append((int(t_lbl), float(prob)))
            s_meta = src_by_id.get(sp.get("source_id", ""), {})
            for tag in _parse_cwe_tags(s_meta.get("cwe")):
                bucket = cwe_slice_cms.setdefault(tag, Counter())
                _update_cm(bucket, int(t_lbl), int(p_lbl))

    gen_slices = int(ds_metrics.get("generated_slices", 0))
    cls_slices = int(ds_metrics.get("classified_slices", len(sl_items)))
    slice_summary = {
        **compute_binary_metrics(sl_cm["tp"], sl_cm["fp"], sl_cm["fn"], sl_cm["tn"]),
        "generated_slices": gen_slices,
        "classified_slices": cls_slices,
        "slice_coverage": (cls_slices / gen_slices) if gen_slices else 0.0,
    }

    # 2. Source-level CWE metrics + source items for threshold sweep
    src_items: list[tuple[int, float]] = []
    cwe_src_cms: dict[str, Counter] = {}
    for row in src_rows:
        tags = _parse_cwe_tags(row.get("cwe"))
        st = row.get("status", "")
        if st == "ok" and row.get("true_label") in ("0", "1") and row.get("predicted_label") in ("0", "1"):
            t_i = int(row["true_label"])
            p_i = int(row["predicted_label"])
            prob_s = row.get("probability_vulnerable")
            if prob_s not in (None, ""):
                try:
                    src_items.append((t_i, float(prob_s)))
                except ValueError:
                    pass
            for tag in tags:
                b = cwe_src_cms.setdefault(tag, Counter())
                b["total"] += 1
                _update_cm(b, t_i, p_i)
        else:
            for tag in tags:
                b = cwe_src_cms.setdefault(tag, Counter())
                b["total"] += 1
                b["gap"] += 1

    cwe_source_table = {
        tag: {
            "total": cnt["total"],
            "gap": cnt["gap"],
            **compute_binary_metrics(cnt["tp"], cnt["fp"], cnt["fn"], cnt["tn"]),
        }
        for tag, cnt in sorted(cwe_src_cms.items())
    }
    cwe_slice_table = {
        tag: compute_binary_metrics(cnt["tp"], cnt["fp"], cnt["fn"], cnt["tn"])
        for tag, cnt in sorted(cwe_slice_cms.items())
    }

    # 3. Query / Slicing stats & Code Reduction Ratio
    st_info = ds_metrics.get("pipeline_stages") or {}
    sc = ds_metrics.get("status_counts") or {}
    q_s = st_info.get("q") or {}
    j_s = st_info.get("joern") or {}

    raw_test = _read_json(ds_dir / "data" / f"{ds_name}_raw_test.json") or []
    raw_by_fn = {r.get("file_name"): r.get("code", "") for r in raw_test if isinstance(r, dict)}
    orig_ds_map = orig_lookup.get(ds_name, {})

    line_reductions: list[float] = []
    char_reductions: list[float] = []
    orig_locs: list[int] = []
    slice_locs: list[int] = []
    complexity_rows: list[dict] = []

    for row in src_rows:
        sid = row.get("sample_id", "")
        fn = row.get("file_name", "")
        sdir = ds_dir / "samples" / sid
        # Resolve full original code for complexity & reduction baseline
        orig_code = ""
        if data_type == "original":
            src_files = sorted((sdir / "source").glob("input.*")) if (sdir / "source").is_dir() else []
            if src_files:
                orig_code = src_files[0].read_text(encoding="utf-8", errors="replace")
            elif fn in raw_by_fn:
                orig_code = raw_by_fn[fn]
        else:
            orig_code = orig_ds_map.get(fn) or raw_by_fn.get(fn, "")

        if orig_code:
            comp = measure_c_complexity(orig_code)
            comp["is_ok"] = row.get("status") == "ok" and row.get("true_label") in ("0", "1") and row.get("predicted_label") in ("0", "1")
            comp["correct"] = comp["is_ok"] and (row.get("true_label") == row.get("predicted_label"))
            comp["true_label"] = int(row["true_label"]) if row.get("true_label") in ("0", "1") else None
            comp["predicted_label"] = int(row["predicted_label"]) if row.get("predicted_label") in ("0", "1") else None
            complexity_rows.append(comp)
            orig_locs.append(comp["loc"])

        sl_json = _read_json(sdir / "slices.json")
        if isinstance(sl_json, dict) and sl_json.get("slices") and orig_code:
            orig_clean = _strip_comments_and_strings(re.sub(r"(?m)^(File number \d+:)[ \t]*$", r"// \1", orig_code))
            orig_nonblank = max(sum(1 for ln in orig_clean.splitlines() if ln.strip()), 1)
            orig_chars = max(len(orig_clean.strip()), 1)
            for sl in sl_json["slices"]:
                sl_text = _strip_slice_wrapper(str(sl.get("input", "")))
                sl_clean = _strip_comments_and_strings(sl_text)
                sl_nonblank = sum(1 for ln in sl_clean.splitlines() if ln.strip())
                sl_chars = len(sl_clean.strip())
                slice_locs.append(sl_nonblank)
                line_reductions.append(1.0 - (sl_nonblank / orig_nonblank))
                char_reductions.append(1.0 - (sl_chars / orig_chars))

    reduction_stats = {
        "samples_measured": len(line_reductions),
        "avg_orig_loc": round(sum(orig_locs) / len(orig_locs), 2) if orig_locs else None,
        "avg_slice_loc": round(sum(slice_locs) / len(slice_locs), 2) if slice_locs else None,
        "line_reduction_pct": (sum(line_reductions) / len(line_reductions)) if line_reductions else None,
        "char_reduction_pct": (sum(char_reductions) / len(char_reductions)) if char_reductions else None,
    }

    slicing_pipeline = {
        "q_ok": int(q_s.get("completed_sources", 0)),
        "q_total": int(q_s.get("total_sources", 0)),
        "q_error": int(q_s.get("error_sources", 0)),
        "q_skipped": bool(q_s.get("skipped")),
        "joern_ok": int(j_s.get("completed_sources", 0)),
        "joern_total": int(j_s.get("total_sources", 0)),
        "no_paths": int(sc.get("no_paths", 0)),
        "joern_error": int(j_s.get("error_sources", 0)),
        "pre_sliced": bool(j_s.get("pre_sliced")),
        "generated_slices": gen_slices,
        "classified_slices": cls_slices,
        **reduction_stats,
    }

    # 4. Complexity stats & accuracy by complexity bins (Paper Table 6 / Sec 4.4.2)
    complexity_summary = None
    if complexity_rows:
        summary_stats = {}
        for key in ("loc", "cc", "functions", "branches", "nesting"):
            vals = [c[key] for c in complexity_rows]
            summary_stats[key] = {
                "mean": round(sum(vals) / len(vals), 2),
                "min": min(vals),
                "max": max(vals),
            }

        def _bin_metrics(pred_fn) -> dict:
            sub = [c for c in complexity_rows if pred_fn(c)]
            ok = [c for c in sub if c["is_ok"]]
            cm = Counter()
            for c in ok:
                _update_cm(cm, c["true_label"], c["predicted_label"])
            return {
                "total_files": len(sub),
                "classified_files": len(ok),
                **compute_binary_metrics(cm["tp"], cm["fp"], cm["fn"], cm["tn"]),
            }

        complexity_summary = {
            "source": "data_original_match" if data_type == "slice" and orig_ds_map else "run_source",
            "files_analyzed": len(complexity_rows),
            "stats": summary_stats,
            "bins": {
                "nesting_le_7": _bin_metrics(lambda c: c["nesting"] <= 7),
                "nesting_gt_7": _bin_metrics(lambda c: c["nesting"] > 7),
                "loc_le_250": _bin_metrics(lambda c: c["loc"] <= 250),
                "loc_251_700": _bin_metrics(lambda c: 251 <= c["loc"] <= 700),
                "loc_gt_700": _bin_metrics(lambda c: c["loc"] > 700),
                "cc_le_50": _bin_metrics(lambda c: c["cc"] <= 50),
                "cc_51_115": _bin_metrics(lambda c: 51 <= c["cc"] <= 115),
                "cc_gt_115": _bin_metrics(lambda c: c["cc"] > 115),
            },
        }

    # 5. Threshold calibration (source-level and slice-level)
    threshold_cal = {
        "paper_gamma": threshold,
        "source": _calibrate_thresholds(src_items, threshold),
        "slice": _calibrate_thresholds(sl_items, threshold),
    }

    return {
        "dataset": ds_name,
        "data_type": data_type,
        "run_dir": str(run_dir),
        "threshold": threshold,
        "slice_metrics": slice_summary,
        "slicing_pipeline": slicing_pipeline,
        "cwe_source": cwe_source_table,
        "cwe_slice": cwe_slice_table,
        "complexity": complexity_summary,
        "threshold_calibration": threshold_cal,
    }


def _aggregate_micro_slice(per_ds: dict[str, dict]) -> dict | None:
    if not per_ds:
        return None
    tp = sum(d["slice_metrics"]["tp"] for d in per_ds.values())
    fp = sum(d["slice_metrics"]["fp"] for d in per_ds.values())
    fn = sum(d["slice_metrics"]["fn"] for d in per_ds.values())
    tn = sum(d["slice_metrics"]["tn"] for d in per_ds.values())
    gen = sum(d["slice_metrics"]["generated_slices"] for d in per_ds.values())
    cls = sum(d["slice_metrics"]["classified_slices"] for d in per_ds.values())
    return {
        **compute_binary_metrics(tp, fp, fn, tn),
        "generated_slices": gen,
        "classified_slices": cls,
        "slice_coverage": (cls / gen) if gen else 0.0,
    }


def _aggregate_cwe_across_datasets(per_ds: dict[str, dict], level: str = "cwe_source") -> dict:
    agg: dict[str, Counter] = {}
    for item in per_ds.values():
        for tag, stats in (item.get(level) or {}).items():
            b = agg.setdefault(tag, Counter())
            for k in ("tp", "fp", "fn", "tn", "total", "gap"):
                b[k] += int(stats.get(k, 0))
    return {
        tag: {
            "total": cnt["total"],
            "gap": cnt["gap"],
            **compute_binary_metrics(cnt["tp"], cnt["fp"], cnt["fn"], cnt["tn"]),
        }
        for tag, cnt in sorted(agg.items())
    }


def _row_match_key(row: dict) -> str:
    """Stable key identifying a source sample across runs (prefers file_name, falls back to sample_id)."""
    fn = str(row.get("file_name") or "").strip()
    return fn or str(row.get("sample_id") or "").strip()


def _eval_source_subset(rows: list[dict], allowed_keys: set[str]) -> dict:
    """Compute source-level binary metrics restricted to rows whose key is in allowed_keys."""
    cm: Counter = Counter()
    total = 0
    ok = 0
    for row in rows:
        if _row_match_key(row) not in allowed_keys:
            continue
        total += 1
        if row.get("status") == "ok" and row.get("true_label") in ("0", "1") and row.get("predicted_label") in ("0", "1"):
            ok += 1
            _update_cm(cm, int(row["true_label"]), int(row["predicted_label"]))
    return {
        "planned": total,
        "classified": ok,
        "coverage": (ok / total) if total else 0.0,
        **compute_binary_metrics(cm["tp"], cm["fp"], cm["fn"], cm["tn"]),
    }


def _compute_matched_source_comparison(ds_name: str, o_run_dir: Path, s_run_dir: Path) -> dict | None:
    """Compare original vs slice runs on their shared source keys and detect sample-count mismatches."""
    o_rows = _load_source_rows(Path(o_run_dir) / ds_name)
    s_rows = _load_source_rows(Path(s_run_dir) / ds_name)
    if not o_rows or not s_rows:
        return None
    o_keys = {_row_match_key(r) for r in o_rows if _row_match_key(r)}
    s_keys = {_row_match_key(r) for r in s_rows if _row_match_key(r)}
    common = o_keys & s_keys
    is_mismatch = (len(o_rows) != len(s_rows)) or (o_keys != s_keys)
    return {
        "is_mismatch": is_mismatch,
        "original_total": len(o_rows),
        "slice_total": len(s_rows),
        "common_sources": len(common),
        "original": _eval_source_subset(o_rows, common) if common else None,
        "slice": _eval_source_subset(s_rows, common) if common else None,
    }


def build_paper_report(latest_by_ds: dict[str, dict], by_mode: dict[str, dict[str, dict]]) -> dict:
    """Build full paper-aligned report across latest per-dataset runs and original-vs-slice comparisons."""
    orig_lookup = _load_original_code_lookup()
    ordered_keys = [d for d in KNOWN_DATASET_ORDER if d in latest_by_ds] + [
        d for d in latest_by_ds if d not in KNOWN_DATASET_ORDER
    ]
    per_ds_latest = {
        ds: analyze_dataset_run(ds, Path(latest_by_ds[ds]["run_dir"]), latest_by_ds[ds]["metrics"], orig_lookup)
        for ds in ordered_keys
    }

    mode_analyses: dict[str, dict[str, dict]] = {"original": {}, "slice": {}}
    for dt in ("original", "slice"):
        ds_map = by_mode.get(dt) or {}
        ds_order = [d for d in KNOWN_DATASET_ORDER if d in ds_map] + [d for d in ds_map if d not in KNOWN_DATASET_ORDER]
        for ds in ds_order:
            info = ds_map[ds]
            mode_analyses[dt][ds] = {
                "stamp": info["stamp"],
                "source_metrics": info["metrics"],
                "paper": analyze_dataset_run(ds, Path(info["run_dir"]), info["metrics"], orig_lookup),
            }

    comparisons: list[dict] = []
    common_ds = [
        d for d in KNOWN_DATASET_ORDER if d in mode_analyses["original"] and d in mode_analyses["slice"]
    ] + [
        d
        for d in mode_analyses["original"]
        if d not in KNOWN_DATASET_ORDER and d in mode_analyses["slice"]
    ]
    for ds in common_ds:
        o_entry = mode_analyses["original"][ds]
        s_entry = mode_analyses["slice"][ds]
        matched = _compute_matched_source_comparison(
            ds, Path(by_mode["original"][ds]["run_dir"]), Path(by_mode["slice"][ds]["run_dir"])
        )
        comparisons.append({
            "dataset": ds,
            "matched": matched,
            "original": {
                "stamp": o_entry["stamp"],
                "source": o_entry["source_metrics"],
                "slice": o_entry["paper"]["slice_metrics"],
                "slicing": o_entry["paper"]["slicing_pipeline"],
            },
            "slice": {
                "stamp": s_entry["stamp"],
                "source": s_entry["source_metrics"],
                "slice": s_entry["paper"]["slice_metrics"],
                "slicing": s_entry["paper"]["slicing_pipeline"],
            },
        })

    slice_total_by_mode = {
        dt: _aggregate_micro_slice({ds: entry["paper"] for ds, entry in ds_map.items()})
        for dt, ds_map in mode_analyses.items()
        if ds_map
    }

    return {
        "per_dataset": per_ds_latest,
        "slice_total": _aggregate_micro_slice(per_ds_latest),
        "slice_total_by_mode": slice_total_by_mode,
        "cwe_source_total": _aggregate_cwe_across_datasets(per_ds_latest, "cwe_source"),
        "cwe_slice_total": _aggregate_cwe_across_datasets(per_ds_latest, "cwe_slice"),
        "by_mode": mode_analyses,
        "comparisons": comparisons,
    }
