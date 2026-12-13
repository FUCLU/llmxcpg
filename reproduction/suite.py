"""Run all four TEST datasets and export per-dataset results plus suite coverage."""
import argparse
import csv
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import zipfile

from reproduction.evaluation_data import ALLOWED_STAGES_BY_DATA_TYPE, DATA_TYPES, available_datasets
from reproduction.pipeline import ROOT, read_json, summarize, summarize_slices, write_json
from reproduction.prepare_run import prepare_run
from reproduction.session import restore_full_run, run_lock
from reproduction.artifact_io import archive_artifacts, atomic_bytes, output_capacity, verify_checkpoint
from reproduction.result_report import save_result_table

DATASETS = ("sven", "reposvul", "formai", "primevul", "pkco25", "pkco")


def share_checkpoint_revisions(jobs):
    """Pin subsequent datasets to the exact revisions already used in this suite."""
    for name in ("q_revision.json", "d_revision.json", "d_base_revision.json"):
        known = [read_json(job["directory"] / name) for job in jobs if (job["directory"] / name).is_file()]
        if not known:
            continue
        if any(value != known[0] for value in known):
            raise ValueError(f"Mixed checkpoint revisions across datasets: {name}")
        for job in jobs:
            write_json(job["directory"] / name, known[0])


def prepare_suite(args):
    manifest = read_json(args.code_dir / "bundle_manifest.json")
    data_type = getattr(args, "data_type", "original")
    identity = {"scope": "full_pipeline_four_test_sets", "data_type": data_type, "release": manifest["release"],
                "bundle_id": manifest["bundle_id"], "datasets": args.datasets, "limit": args.limit,
                "training": False}
    path = args.run_dir / "suite_config.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError("Suite directory belongs to different data/code/data_type. Choose a new RUN_LABEL.")
    jobs = []
    for name in args.datasets:
        directory = args.run_dir / name
        info = prepare_run(args.code_dir, directory, name, args.limit, data_type=data_type)
        command = [sys.executable, "-u", "-m", "reproduction.pipeline", "--input", info["input_path"],
                   "--run-dir", str(directory), "--threshold", str(info["threshold"]),
                   "--joern", args.joern, "--query-attempts", str(args.query_attempts),
                   "--q-model", args.q_model, "--q-revision", args.q_revision,
                   "--d-model", args.d_model, "--d-revision", args.d_revision,
                   "--base-revision", args.base_revision]
        if args.d_base_model:
            command += ["--d-base-model", args.d_base_model]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        # Validate each child identity and create reviewable exports before GPU work.
        if getattr(args, "retry_q_errors", False):
            command += ["--retry-q-errors"]
        result = subprocess.run([*command, "--stage", "status"], cwd=args.code_dir, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        jobs.append({"dataset": name, "directory": directory, "command": command})
    write_json(path, identity)
    return jobs


def export_suite(args, jobs, *, archives=True, quiet=False):
    rows, datasets, all_slices = [], {}, []
    for job in jobs:
        metrics = read_json(job["directory"] / "metrics.json")
        datasets[job["dataset"]] = metrics
        slice_path = job["directory"] / "slice_predictions.json"
        if slice_path.is_file():
            all_slices.extend(read_json(slice_path))
        with (job["directory"] / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            for saved in csv.DictReader(stream):
                row = {"dataset": job["dataset"], **saved}
                rows.append(row)
    normalized = [dict(row, true_label=int(row["true_label"]) if row["true_label"] else None,
                       predicted_label=int(row["predicted_label"]) if row["predicted_label"] else None) for row in rows]
    data_type = getattr(args, "data_type", "original")
    summary = {**summarize(normalized), **summarize_slices(all_slices),
               "scope": "full_pipeline_four_test_sets", "data_type": data_type, "training": False,
               "datasets": datasets, "selected_datasets": args.datasets,
               "prepared_test_records": sum(m["prepared_test_records"] for m in datasets.values()),
               "full_pipeline_completed": all(m["full_pipeline_completed"] for m in datasets.values()),
               "generated_slices": sum(m["generated_slices"] for m in datasets.values()),
               "classified_slices": sum(m["classified_slices"] for m in datasets.values()),
               "label_conflict_sources": sum(m["label_conflict_sources"] for m in datasets.values()),
               "conflict_free_metrics": {
                   **summarize([row for row in normalized if row["label_conflict"] != "True"]),
                   **summarize_slices([s for s in all_slices if not s.get("label_conflict")]),
               },
               "cwe_role": "reference metadata only; predictions are binary Yes/No",
               "evaluation_unit": "slice",
               "micro_metrics_policy": "sum per-slice confusion counts using each dataset's prespecified threshold"}
    summary["classified_coverage"] = summary["successful_labeled_sources"] / summary["planned_source_samples"]
    summary["attempted_source_samples"] = sum(m["attempted_source_samples"] for m in datasets.values())
    summary["classified_source_samples"] = sum(m["classified_source_samples"] for m in datasets.values())
    summary["all_sources_attempted"] = all(m["all_sources_attempted"] for m in datasets.values())
    summary["processing_completed"] = all(m["processing_completed"] for m in datasets.values())
    summary["unclassified_source_samples"] = summary["planned_source_samples"] - summary["classified_source_samples"]
    timings_path = args.run_dir / "stage_timings.json"
    if timings_path.is_file():
        summary["stage_timings"] = read_json(timings_path)
    write_json(args.run_dir / "suite_metrics.json", summary)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(args.run_dir / "all_predictions.csv", stream.getvalue().encode("utf-8"))
    missing_stream = io.StringIO(newline="")
    missing_writer = csv.DictWriter(missing_stream, fieldnames=list(rows[0]))
    missing_writer.writeheader()
    missing_writer.writerows(row for row in rows if row["status"] != "ok")
    atomic_bytes(args.run_dir / "unclassified_sources.csv", missing_stream.getvalue().encode("utf-8"))
    columns = ("dataset", "planned_source_samples", "successful_labeled_sources", "generated_slices", "classified_slices",
               "accuracy", "precision", "recall", "f1", "fpr", "threshold", "label_conflict_sources", "full_pipeline_completed",
               "attempted_source_samples", "classified_source_samples", "processing_completed")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for name, metrics in datasets.items():
        writer.writerow({"dataset": name, **{key: metrics[key] for key in columns if key != "dataset"}})
    atomic_bytes(args.run_dir / "dataset_metrics.csv", stream.getvalue().encode("utf-8"))
    save_result_table(args.run_dir)
    for suffix in (("_export.zip", "_summary.zip") if archives else ()):
        path = Path(str(args.run_dir) + suffix)
        if suffix == "_export.zip":
            archive_artifacts(args.run_dir, path)
            continue
        temporary = path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(args.run_dir.rglob("*")):
                if not item.is_file() or item.name == "run.lock" or item.suffix in (".zip", ".tmp"):
                    continue
                relative = item.relative_to(args.run_dir)
                if suffix == "_summary.zip" and (len(relative.parts) > 2 or item.name.endswith(".log")):
                    continue
                archive.write(item, relative)
        temporary.replace(path)
    status = ("FINISHED" if summary["full_pipeline_completed"] else
              "ALL_SOURCES_ATTEMPTED_WITH_GAPS" if summary["processing_completed"] else "INCOMPLETE")
    if not quiet:
        print("Suite:", status,
              f"| attempted {summary['attempted_source_samples']}/{summary['planned_source_samples']}"
              f"| classified {summary['successful_labeled_sources']}/{summary['planned_source_samples']} sources", flush=True)
    return summary


def restore_suite(source, destination):
    """Restore each dataset with the existing checked full-run path remapping."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return
    with tempfile.TemporaryDirectory(prefix="llmxcpg-suite-restore-") as temporary:
        if source.is_file():
            root = Path(temporary)
            with zipfile.ZipFile(source) as archive:
                names = archive.namelist()
                if "checkpoint_manifest.json" in names:
                    verify_checkpoint(source)
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate members in suite ZIP.")
                for name in names:
                    p = PurePosixPath(name)
                    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
                        raise ValueError(f"Unsafe suite path: {name}")
                archive.extractall(root)
        else:
            root = source
            checkpoint_manifest = root / "checkpoint_manifest.json"
            if checkpoint_manifest.is_file():
                import hashlib
                for name, expected in read_json(checkpoint_manifest)["files"].items():
                    relative = PurePosixPath(name)
                    if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                        raise ValueError("Unsafe checkpoint path")
                    raw = (root / name).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
                        raise ValueError(f"Checkpoint checksum mismatch: {name}")
        config = read_json(root / "suite_config.json")
        if config.get("scope") != "full_pipeline_four_test_sets":
            raise ValueError("RESUME_FROM requires the full four-dataset export ZIP.")
        existing = destination / "suite_config.json"
        if existing.exists() and read_json(existing) != config:
            raise ValueError("Existing suite differs from the saved export. Choose a new RUN_LABEL.")
        for name in config["datasets"]:
            if name not in DATASETS:
                raise ValueError("Unknown dataset in saved suite.")
            restore_full_run(root / name, destination / name)
        for item in root.rglob("*"):
            if not item.is_file():
                continue
            relative = item.relative_to(root)
            if relative.parts[0] in config["datasets"] or item.name == "run.lock" or item.suffix == ".tmp":
                continue
            target = destination / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(item.read_bytes())
        write_json(destination / "suite_config.json", config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, default=ROOT)
    parser.add_argument("--data-type", choices=DATA_TYPES, default="original")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--stage", choices=("all", "prepare", "q", "joern", "d", "export"), default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--joern", default="/tmp/llmxcpg_joern/joern-cli/joern")
    parser.add_argument("--query-attempts", type=int, default=3)
    parser.add_argument("--q-model", default="QCRI/LLMxCPG-Q")
    parser.add_argument("--q-revision", default="main")
    parser.add_argument("--d-model", default="QCRI/LLMxCPG-D")
    parser.add_argument("--d-revision", default="main")
    parser.add_argument("--d-base-model")
    parser.add_argument("--base-revision", default="main")
    parser.add_argument("--checkpoint-seconds", type=float, default=600)
    parser.add_argument("--checkpoint-dataset", help="Existing dedicated private Kaggle Dataset owner/slug; opt-in remote backup")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--retry-q-errors", action="store_true")
    args = parser.parse_args(argv)
    args.run_dir = args.run_dir.resolve()
    args.code_dir = args.code_dir.resolve()
    if not args.datasets:
        args.datasets = available_datasets(args.data_type, args.code_dir / "data")
    if not args.datasets or len(args.datasets) != len(set(args.datasets)):
        parser.error("datasets must be non-empty and unique")
    if args.stage in ("q", "joern") and args.stage not in ALLOWED_STAGES_BY_DATA_TYPE[args.data_type]:
        parser.error(f"data_type='{args.data_type}' chỉ cho phép chạy stage {list(ALLOWED_STAGES_BY_DATA_TYPE[args.data_type])}, không hỗ trợ --stage {args.stage}.")
    with run_lock(args.run_dir):
        jobs = prepare_suite(args)
        share_checkpoint_revisions(jobs)
        if args.stage in ("prepare", "export"):
            export_suite(args, jobs, archives=True, quiet=(args.stage == "prepare"))
            return 0
        export_suite(args, jobs, archives=False, quiet=True)
        from reproduction.checkpoints import ProgressCheckpointer
        import time
        checkpointer = ProgressCheckpointer(args.run_dir, args.checkpoint_seconds,
                            args.checkpoint_dataset, args.checkpoint_dir,
                            refresh=lambda: export_suite(args, jobs, archives=False, quiet=True))
        checkpointer.start()
        worker_failed = False
        stage_args = (["--stage", "d"] if (args.stage == "all" and args.data_type == "slice")
                      else ([] if args.stage == "all" else ["--stage", args.stage]))
        timings_path = args.run_dir / "stage_timings.json"
        timings = read_json(timings_path) if timings_path.is_file() else {}
        stage_started = time.monotonic()
        try:
            output_capacity(args.run_dir)
            for job in jobs:
                share_checkpoint_revisions(jobs)
                print(f"\n[Dataset: {job['dataset']} | Stage: {args.stage}]", flush=True)
                ds_started = time.monotonic()
                try:
                    result = subprocess.run([*job["command"], *stage_args], cwd=args.code_dir, check=False)
                    print(f"Dataset {job['dataset']} worker exit: {result.returncode}", flush=True)
                    if result.returncode:
                        worker_failed = True
                finally:
                    elapsed_ds = round(time.monotonic() - ds_started, 2)
                    stage_entry = timings.setdefault(args.stage, {"datasets": {}, "total_seconds": 0.0})
                    stage_entry["datasets"][job["dataset"]] = elapsed_ds
                    stage_entry["total_seconds"] = round(sum(stage_entry["datasets"].values()), 2)
                    write_json(timings_path, timings)
                    export_suite(args, jobs, archives=False, quiet=True)
                    checkpointer.save()
        finally:
            timings.setdefault(args.stage, {"datasets": {}, "total_seconds": 0.0})["wall_seconds"] = round(time.monotonic() - stage_started, 2)
            write_json(timings_path, timings)
            checkpointer.stop()
        if args.stage == "all":
            summary = export_suite(args, jobs)
            return 0 if summary["full_pipeline_completed"] else 2
        return 2 if worker_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
