#!/usr/bin/env python3
"""
run_pipeline.py: Master local runner & architecture dashboard for LLMxCPG.
Provides stage-by-stage status, Git commit identity management, dataset inventory,
bundle build, and evaluation report (with FPR & Coverage).
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from build_bundle import check_bundle, rebuild_bundle
from src.kaggle_bridge import current_notebook_target
from src.kaggle_pull import main as kaggle_cli_main
from src.result_report import print_result_table, save_result_table
from src.status_dashboard import render_full_status

RESULTS_DIR = ROOT / "results"


def _latest_run_dir() -> Path | None:
    latest = RESULTS_DIR / "latest.json"
    if not latest.is_file():
        return None
    data = json.loads(latest.read_text(encoding="utf-8"))
    run_dir = data.get("run_dir")
    return Path(run_dir) if run_dir and Path(run_dir).is_dir() else None


def cmd_status() -> int:
    return render_full_status(RESULTS_DIR, check_remote=False)


def cmd_report(run_idx: int | None = None, mode: str | None = None, dataset: str | None = None) -> int:
    from src.results_manager import print_combined_report
    return print_combined_report(RESULTS_DIR, run_idx=run_idx, data_type=mode, dataset=dataset)


def cmd_trace() -> int:
    run_dir = _latest_run_dir()
    if not run_dir or not (run_dir / "suite_metrics.json").is_file():
        print("Chưa có kết quả nào trong results/latest.json.", file=sys.stderr)
        return 1
    from src.trace_report import print_trace_report

    print_trace_report(run_dir)
    return 0


def cmd_audit() -> int:
    import tempfile
    import zipfile

    run_dir = _latest_run_dir()
    if not run_dir:
        print("Chưa có kết quả nào trong results/latest.json.", file=sys.stderr)
        return 1
    from reproduction.audit_results import audit

    bundle = ROOT / "data/llmxcpg_full_pipeline_bundle.zip"
    if not bundle.is_file():
        rebuild_bundle()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_code = Path(tmp)
        with zipfile.ZipFile(bundle, "r") as zf:
            for member in zf.namelist():
                if member.startswith(("data/", "prompts/")) and not member.endswith("/"):
                    dest = tmp_code / member
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))
        report = audit(run_dir, code_dir=tmp_code)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="LLMxCPG Pipeline Controller (Local Inspection, Bundle Sync & Kaggle Bridge)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--step",
        choices=["status", "flow", "build", "check", "preflight", "report", "runs", "clean", "reset", "inspect", "trace", "audit", "resume", "identity", "sync", "repl"],
        default="status",
        help="Action to run:\n"
             "  status   : Show environment, Git commit identity, 4-stage progress, and FPR table\n"
             "  flow     : Draw the LLMxCPG dataflow diagram (inputs & outputs of each stage)\n"
             "  build    : Repack reproduction/, prompts/, queries/ into data/llmxcpg_full_pipeline_bundle.zip\n"
             "  check    : Verify bundle SHA-256 and workspace sync without writing\n"
             "  preflight: Verify notebook, bundle ZIP, dataset, Kaggle auth & HF models\n"
             "  report   : Print latest & combined multi-dataset table + write RESULTS_SUMMARY.md\n"
             "  runs     : List all downloaded Kaggle runs and disk usage\n"
             "  clean    : Remove duplicate results/datasets/ copies or old runs safely\n"
             "  inspect  : Inspect Stage 1 queries, Stage 2 slices, and Stage 3 logits per sample\n"
             "  trace    : Inspect stage progress, timings, and exact error/no_paths causes\n"
             "  audit    : Verify hashes, slices, prompts, and logits on the latest downloaded run\n"
             "  resume   : Diagnose latest run and push remaining stages/samples with AUTO_RESUME\n"
             "  identity : View or change Git commit author (user.name/user.email) & gh account\n"
             "  sync     : Verify Git commit identity, commit changes, and push to GitHub\n"
             "  repl     : Open interactive Kaggle push/pull console (python cli.py)",
    )
    parser.add_argument("--run", type=int, help="Run index (# from --step runs) to filter --step report")
    parser.add_argument("--mode", choices=("original", "slice"), help="Filter --step report by data_type")
    parser.add_argument("--dataset", help="Filter --step report by dataset name (e.g. primevul, sven, reposvul)")
    args = parser.parse_args(argv)
    if args.step == "status":
        return cmd_status()
    if args.step == "flow":
        from src.status_dashboard import render_flow_diagram
        return render_flow_diagram()
    if args.step == "build":
        from src.git_identity import auto_sync_github
        info = rebuild_bundle()
        print(json.dumps(info, indent=2))
        auto_sync_github("rebuild bundle ZIP")
        return 0
    if args.step == "check":
        info = check_bundle()
        print(json.dumps(info, indent=2))
        return 0 if info["workspace_in_sync"] else 2
    if args.step == "preflight":
        return kaggle_cli_main(["preflight"])
    if args.step == "report":
        from src.git_identity import auto_sync_github
        rc = cmd_report(run_idx=args.run, mode=args.mode, dataset=args.dataset)
        if rc == 0 and not any((args.run, args.mode, args.dataset)):
            auto_sync_github("update evaluation report")
        return rc
    if args.step == "runs":
        from src.results_manager import list_runs_table
        list_runs_table(RESULTS_DIR)
        return 0
    if args.step == "clean":
        from src.results_manager import clean_results
        return clean_results(RESULTS_DIR, mode="interactive")
    if args.step == "reset":
        return kaggle_cli_main(["reset"])
    if args.step == "inspect":
        from src.inspect_artifacts import inspect_run_samples
        return inspect_run_samples(RESULTS_DIR, interactive=sys.stdin.isatty())
    if args.step == "trace":
        return cmd_trace()
    if args.step == "audit":
        return cmd_audit()
    if args.step == "resume":
        return kaggle_cli_main(["resume"])
    if args.step == "identity":
        from src.git_identity import manage_git_identity
        manage_git_identity(repo_dir=ROOT, interactive=True)
        return 0
    if args.step == "sync":
        from src.git_identity import sync_github_repo
        return 0 if sync_github_repo(repo_dir=ROOT, interactive=True) else 1
    if args.step == "repl":
        return kaggle_cli_main(["repl"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
