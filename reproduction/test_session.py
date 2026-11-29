"""Crash recovery and partial-stage coverage for the full pipeline, without GPU downloads."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import runpy

build_full = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kaggle/build_full_pipeline.py"))["main"]
from reproduction.bundle_io import unpack_bundle
from reproduction import pipeline as p
from reproduction.prepare_run import prepare_run
from reproduction.session import restore_full_run, run_lock, run_logged


class FullSessionTests(unittest.TestCase):
    def test_partial_path_prediction_is_reused_after_detector_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "raw_test.json"
            run = root / "run"
            p.write_json(source, [{"code": "int test(void) {return 1;}", "label": 1}])
            argv = ["--input", str(source), "--run-dir", str(run), "--threshold", "0.594"]
            with contextlib.redirect_stdout(io.StringIO()):
                p.main([*argv, "--stage", "export"])
            samples, _ = p.load_sources(source)
            folder = p.artifact_dir(run, samples[0])
            records = [{"sample_id": f"slice-{index}", "source_id": samples[0]["sample_id"], "true_label": 1,
                        "input_sha256": p.digest(f"slice {index}".encode()), "path_index": index,
                        "input": f"slice {index}"} for index in range(2)]
            p.write_json(folder / "slices.json", {"status": "sliced", "slices": records})
            calls = []

            class Detector:
                failed_once = False
                def __init__(self, args): pass
                def predict(self, code):
                    calls.append(code)
                    if code == "slice 1" and not Detector.failed_once:
                        Detector.failed_once = True
                        raise RuntimeError("fixture crash on second path")
                    return {"status": "ok", "probability_vulnerable": 0.8, "predicted_label": 1}

            with patch.dict("sys.modules", {"reproduction.runtime_models": types.SimpleNamespace(DetectionModel=Detector)}), contextlib.redirect_stdout(io.StringIO()):
                p.main([*argv, "--stage", "d"])
                first = (folder / "prediction-0.json").read_bytes()
                partial = p.read_json(run / "metrics.json")
                self.assertEqual(partial["status_counts"], {"d_error": 1})
                self.assertEqual(partial["classified_slices"], 1)
                p.main([*argv, "--stage", "d"])
                self.assertEqual((folder / "prediction-0.json").read_bytes(), first)
            self.assertEqual(calls, ["slice 0", "slice 1", "slice 1"])
            metrics = p.read_json(run / "metrics.json")
            self.assertTrue(metrics["all_sources_classified"])
            self.assertFalse(metrics["full_pipeline_completed"], "Classification alone is not evidence Q also completed")
            self.assertEqual((metrics["generated_slices"], metrics["classified_slices"]), (2, 2))

    def test_restore_real_test_sources_rebases_paths_and_keeps_newer_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ready, code, run = root / "ready", root / "code", root / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                build_full(["--output-dir", str(ready)])
                unpack_bundle(ready, code)
                info = prepare_run(code, run, "primevul")
            command = [sys.executable, "-m", "reproduction.pipeline", "--input", info["input_path"],
                       "--run-dir", str(run), "--threshold", str(info["threshold"]), "--stage", "export"]
            completed = subprocess.run(command, cwd=code, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            selected, _ = p.load_sources(info["input_path"])
            folder = p.artifact_dir(run, selected[0])
            p.write_json(folder / "queries.json", {"queries": ["sink.reachableByFlows(source).l"]})
            completed = subprocess.run(command, cwd=code, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            restored = root / "restored"
            restore_full_run(Path(str(run) + "_export.zip"), restored)
            with contextlib.redirect_stdout(io.StringIO()):
                restored_info = prepare_run(code, restored, "primevul")
            self.assertEqual(p.read_json(restored / "pipeline_config.json")["input_path"], restored_info["input_path"])
            self.assertTrue((restored / "samples" / selected[0]["sample_id"] / "queries.json").is_file())
            completed = subprocess.run([sys.executable, "-m", "reproduction.pipeline", "--input", restored_info["input_path"],
                                        "--run-dir", str(restored), "--threshold", str(info["threshold"]), "--stage", "export"],
                                       cwd=code, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            metrics = p.read_json(restored / "metrics.json")
            self.assertEqual(metrics["pipeline_stages"]["q"]["completed_sources"], 1)
            self.assertFalse(metrics["all_sources_classified"])
            newer = restored / "newer_progress.json"
            p.write_json(newer, {"preserved": True})
            with contextlib.redirect_stdout(io.StringIO()):
                restore_full_run(Path(str(run) + "_export.zip"), restored)
            self.assertTrue(newer.is_file())

    def test_d_only_result_zip_cannot_resume_full_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "d-only.zip"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("run_config.json", '{"identity":{"scope":"D inference on prepared test slices"}}')
            with self.assertRaisesRegex(ValueError, "D-only"):
                restore_full_run(source, root / "restore")
            self.assertFalse((root / "restore").exists())

    def test_duplicate_orchestrator_is_blocked_and_logged_worker_preserves_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            with run_lock(run), self.assertRaisesRegex(RuntimeError, "already using"):
                p.main(["--input", str(root / "unused.json"), "--run-dir", str(run), "--threshold", "0.594"])
            log = root / "worker.log"
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = run_logged([sys.executable, "-c", "import sys; print('fixture stdout'); print('fixture stderr', file=sys.stderr); sys.exit(7)"], root, log)
            self.assertEqual(exit_code, 7)
            self.assertIn("fixture stdout", log.read_text(encoding="utf-8"))
            self.assertIn("fixture stderr", log.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
