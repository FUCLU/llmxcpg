"""Evaluate the published D checkpoint on prepared test slices; no training."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import sys
import traceback
import zipfile

from reproduction.evaluation_data import TEST_DATASETS
from reproduction.pipeline import ROOT, digest, label_number, read_json, write_json


def prepare_run(args):
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive; omit it to evaluate the complete test set.")
    if args.max_input_tokens <= 0:
        raise ValueError("--max-input-tokens must be positive.")
    spec = TEST_DATASETS[args.dataset]
    path = Path(args.input) if args.input else ROOT / "data" / spec["file"]
    if path.name not in (spec["file"], spec["legacy_file"]):
        raise ValueError("Choose the prepared TEST JSON for this dataset, not training/query-generation data.")
    raw = path.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("Test input must be a nonempty JSON list.")
    selected = []
    dataset_sha = digest(raw)
    for index, row in enumerate(records):
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                            for key in ("instruction", "input")):
            raise ValueError(f"Test row {index} needs nonempty instruction and input strings.")
        label = label_number(row.get("output", row.get("gold")))
        if label is None:
            raise ValueError(f"Test row {index} is missing a ground-truth label.")
        if args.limit is None or index < args.limit:
            selected.append({"sample_id": f"{args.dataset}:{dataset_sha[:12]}:{index}",
                             "row_index": index, "input_sha256": digest(row["input"].encode()),
                             "true_label": label, "file_name": row.get("file_name"), "cwe": row.get("cwe")})
    threshold = spec["threshold"] if args.threshold is None else args.threshold
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between 0 and 1.")
    identity = {
        "scope": "D inference on prepared test slices", "training": False, "data_split": "test",
        "dataset": args.dataset, "dataset_sha256": digest(raw), "total_dataset_records": len(records),
        "prompt_sha256": digest((ROOT / "prompts/detect_system_prompt.txt").read_bytes()),
        "selected_samples": selected, "limit": args.limit, "threshold": threshold,
        "d_model": args.d_model, "d_revision": args.d_revision,
        "d_base_model": args.d_base_model, "base_revision": args.base_revision,
        "max_input_tokens": args.max_input_tokens, "batch_size": 1, "use_cache": False,
        "backend": "transformers_peft_explicit_qwen2_gpu_map",
        "evaluator_sha256": digest(Path(__file__).read_bytes()),
        "runtime_sha256": digest((ROOT / "reproduction/runtime_models.py").read_bytes()),
    }
    args.run_dir = Path(args.run_dir).resolve()
    config_path = args.run_dir / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        if config["identity"] != identity:
            raise ValueError("This run has different data/code/settings. Use a new RUN_LABEL / --run-dir.")
    else:
        config = {"identity": identity, "created_utc": datetime.now(timezone.utc).isoformat()}
        write_json(config_path, config)
    args.threshold = threshold
    write_json(args.run_dir / "d_instruction.json", {"instruction": records[0]["instruction"]})
    return records, config


@contextmanager
def run_lock(run_dir):
    """An OS lock is released after a crash; prevent duplicate orphaned workers."""
    path = Path(run_dir) / "run.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b" ")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("A worker is already using this run. Do not start another copy.") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def saved_predictions(run_dir, identity):
    rows = []
    for expected in identity["selected_samples"]:
        path = Path(run_dir) / "samples" / f"{expected['row_index']:06d}.json"
        if not path.exists():
            continue
        row = read_json(path)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Saved prediction does not match the selected test row: {path}")
        if row.get("status") not in ("ok", "error", "cuda_oom", "too_long"):
            raise ValueError(f"Invalid saved status: {path}")
        if row["status"] == "ok":
            probability = row.get("probability_vulnerable")
            if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                    or not math.isfinite(probability) or not 0 <= probability <= 1
                    or row.get("predicted_label") != int(probability >= identity["threshold"])):
                raise ValueError(f"Invalid saved probability/decision: {path}")
        rows.append(row)
    return rows


def export_results(run_dir, *, archive=True):
    """CPU only; recreate exports from atomic per-row files even after a crash."""
    run_dir = Path(run_dir)
    identity = read_json(run_dir / "run_config.json")["identity"]
    rows = saved_predictions(run_dir, identity)
    good = [row for row in rows if row["status"] == "ok"]
    counts = dict.fromkeys(("tp", "fp", "fn", "tn"), 0)
    for row in good:
        key = ("tp" if row["true_label"] else "fp") if row["predicted_label"] else ("fn" if row["true_label"] else "tn")
        counts[key] += 1
    tp, fp, fn, tn = (counts[key] for key in counts)
    planned = len(identity["selected_samples"])
    metrics = {
        "scope": identity["scope"], "training": False, "data_split": "test",
        "dataset": identity["dataset"], "threshold": identity["threshold"],
        "total_dataset_records": identity["total_dataset_records"], "planned_samples": planned,
        "attempted_samples": len(rows), "successful_samples": len(good),
        "failed_or_skipped": len(rows) - len(good), "not_attempted_samples": planned - len(rows),
        "status_counts": {status: sum(row["status"] == status for row in rows)
                          for status in sorted({row["status"] for row in rows})},
        "all_selected_classified": len(good) == planned,
        "full_dataset_processed": identity["limit"] is None and len(good) == identity["total_dataset_records"],
        "confusion_matrix": counts, "accuracy": (tp + tn) / len(good) if good else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "metrics_denominator": "successful test slices only; inspect coverage and errors",
    }
    write_json(run_dir / "metrics.json", metrics)
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    temporary = run_dir / "predictions.jsonl.tmp"
    temporary.write_text(jsonl, encoding="utf-8")
    temporary.replace(run_dir / "predictions.jsonl")
    fields = ["sample_id", "row_index", "true_label", "predicted_label", "probability_vulnerable",
              "status", "token_count", "error", "input_sha256", "file_name", "cwe"]
    with (run_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    if archive:
        target = Path(str(run_dir) + "_export.zip")
        temporary = target.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as output:
            for path in sorted(run_dir.rglob("*")):
                if path.is_file() and path.name != "run.lock" and not path.name.endswith(".tmp"):
                    output.write(path, path.relative_to(run_dir))
        temporary.replace(target)
    return metrics


def evaluate(args, *, model_factory=None):
    with run_lock(args.run_dir):
        records, config = prepare_run(args)
        identity = config["identity"]
        done = {row["row_index"] for row in saved_predictions(args.run_dir, identity) if row["status"] == "ok"}
        pending = [row for row in identity["selected_samples"] if row["row_index"] not in done]
        print(f"D inference only; no training. Saved: {len(done)}/{len(identity['selected_samples'])}; pending: {len(pending)}", flush=True)
        try:
            export_results(args.run_dir)
            if not pending:
                print("All selected test rows already have results; model loading skipped.", flush=True)
                return 0
            if model_factory is None:
                from reproduction.runtime_models import DetectionModel
                model_factory = DetectionModel
            model = model_factory(args)
            for selected in pending:
                row = {**selected, "status": "error", "predicted_label": None,
                       "probability_vulnerable": None, "token_count": None, "error": None}
                try:
                    record = records[selected["row_index"]]
                    row.update(model.predict(record["input"], instruction=record["instruction"]))
                except Exception as error:
                    oom_type = getattr(getattr(getattr(model, "torch", None), "cuda", None), "OutOfMemoryError", ())
                    status = "cuda_oom" if isinstance(error, oom_type) else "too_long" if hasattr(error, "token_count") else "error"
                    row.update(status=status, error=f"{type(error).__name__}: {error}")
                    row["token_count"] = getattr(error, "token_count", None)
                    write_json(args.run_dir / "last_error.json", {"sample_id": selected["sample_id"],
                                                               "error": row["error"], "traceback": traceback.format_exc()})
                write_json(args.run_dir / "samples" / f"{selected['row_index']:06d}.json", row)
                metrics = export_results(args.run_dir, archive=row["status"] != "ok" or (len(done) + 1) % 10 == 0)
                print(f"D {selected['row_index'] + 1}/{len(records)} {row['sample_id']} {row['status']} P(Yes)={row['probability_vulnerable']}", flush=True)
                if row["status"] != "ok":
                    print("Stopped at an error; saved rows will be reused on resume. Inspect last_error.json.", flush=True)
                    return 2
                done.add(selected["row_index"])
        except Exception as error:
            write_json(args.run_dir / "last_error.json", {"error": str(error), "traceback": traceback.format_exc()})
            raise
        finally:
            metrics = export_results(args.run_dir)
            print(json.dumps(metrics, indent=2), flush=True)
            print("Download:", str(args.run_dir) + "_export.zip", flush=True)
            gc.collect()
    return 0 if metrics["all_selected_classified"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(TEST_DATASETS), default="primevul")
    parser.add_argument("--input", type=Path, help="Prepared test JSON; defaults to the selected bundled test set")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "run", "export"), default="run")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=8128)
    parser.add_argument("--d-model", default="QCRI/LLMxCPG-D", help="Published adapter ID or local adapter directory")
    parser.add_argument("--d-revision", default="main")
    parser.add_argument("--d-base-model", default=None, help="Optional local base checkpoint directory")
    parser.add_argument("--base-revision", default="main")
    args = parser.parse_args(argv)
    if args.stage == "export":
        with run_lock(args.run_dir):
            print(json.dumps(export_results(args.run_dir), indent=2))
        return 0
    if args.stage == "prepare":
        with run_lock(args.run_dir):
            _, config = prepare_run(args)
            identity = config["identity"]
            print(f"Prepared {identity['dataset']}: {len(identity['selected_samples'])}/{identity['total_dataset_records']} test rows; threshold={identity['threshold']}; training=False")
            export_results(args.run_dir)
        return 0
    return evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
