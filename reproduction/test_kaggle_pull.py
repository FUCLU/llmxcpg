"""Local pull tests with explicit synthetic results; no Kaggle/GPU predictions."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from reproduction import kaggle_pull as pull
from reproduction.result_report import result_table, print_result_table


def fixture_zip(path, *, partial=False, summary=False, extra=None):
    counts = {"sven": 41, "reposvul": 120, "formai": 96, "primevul": 12}
    datasets = {}
    for name, count in counts.items():
        datasets[name] = {"planned_source_samples": count,
                          "successful_labeled_sources": 0 if partial else count,
                          "precision": None if partial else 0.8,
                          "recall": None if partial else 0.75,
                          "f1": None if partial else 0.774193548,
                          "accuracy": None if partial else 0.7}
    metrics = {"scope": "full_pipeline_four_test_sets", "training": False,
               "datasets": datasets, "planned_source_samples": 269,
               "successful_labeled_sources": 0 if partial else 269,
               "precision": None if partial else 0.8,
               "recall": None if partial else 0.75,
               "f1": None if partial else 0.774193548,
               "accuracy": None if partial else 0.7,
               "full_pipeline_completed": not partial, "processing_completed": not partial}
    payload = {"suite_config.json": json.dumps({"scope": metrics["scope"], "training": False, "datasets": list(counts)}),
               "suite_metrics.json": json.dumps(metrics),
               "all_predictions.csv": "dataset,sample_id,predicted_label\nsven,fixture,1\n",
               "dataset_metrics.csv": "dataset,f1\nsven,0.774193548\n",
               "unclassified_sources.csv": "dataset,sample_id,status\n",
               "pipeline.log": "EXPLICIT FIXTURE; not a real model run\n"}
    if not summary:
        for name in counts:
            payload[name + "/samples/source-000000-fixture/source/input.c"] = "/* explicit fixture */\n"
            payload[name + "/samples/source-000000-fixture/q_response.txt"] = "explicit fixture\n"
    payload.update(extra or {})
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, raw in payload.items():
            member = zipfile.ZipInfo(name)
            # ZipInfo normalizes backslashes on Windows; force the actual hostile bytes.
            member.filename = name
            archive.writestr(member, raw)
    return metrics


class KagglePullTests(unittest.TestCase):
    def test_kernel_url_version_and_reject_unrelated_urls(self):
        for value in ("tester/run", "tester/run/2", "https://www.kaggle.com/code/tester/run/",
                      "https://www.kaggle.com/code/tester/run/edit"):
            self.assertTrue(pull.normalize_kernel(value).startswith("tester/run"))
        for value in ("https://example.com/code/tester/run", "../run", "-o", "tester/run/0",
                      "https://www.kaggle.com/code/tester/run?scriptVersionId=123"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pull.normalize_kernel(value)

    def test_partial_report_has_na_and_never_claims_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics = fixture_zip(Path(tmp) / "fixture.zip", partial=True)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_result_table(result_table(metrics))
        self.assertIn("N/A", output.getvalue())
        self.assertIn("0/269", output.getvalue())
        self.assertIn("INCOMPLETE", output.getvalue())
        self.assertNotIn("FINISHED", output.getvalue())
        metrics["processing_completed"] = True
        self.assertEqual(result_table(metrics)["status"], "ALL_SOURCES_ATTEMPTED_WITH_GAPS")

    def test_offline_cli_preserves_zip_samples_and_previous_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, results = root / "fixture_export.zip", root / "results"
            fixture_zip(source)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pull.main(["pull", "--from-zip", str(source), "--results-dir", str(results)]), 0)
            first = json.loads((results / "latest.json").read_text())
            run = Path(first["run_dir"])
            self.assertTrue((run / "sven/samples/source-000000-fixture/q_response.txt").is_file())
            self.assertEqual(Path(first["archive"]).read_bytes(), source.read_bytes())
            self.assertEqual(json.loads((results / "table_results.json").read_text())["status"], "FINISHED")
            fixture_zip(source, partial=True)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(pull.main(["pull", "--from-zip", str(source), "--results-dir", str(results)]), 0)
            self.assertIn("INCOMPLETE", output.getvalue())
            self.assertTrue(run.is_dir())
            self.assertEqual(json.loads((run / "table_results.json").read_text())["status"], "FINISHED")
            self.assertEqual(json.loads((results / "latest.json").read_text())["pipeline_status"], "INCOMPLETE")

    def test_cloud_wait_download_and_remembered_kernel_use_official_cli_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, results = root / "fixture_export.zip", root / "results"
            fixture_zip(source)
            states = iter(["queued", "running", "complete", "complete"])
            commands = []

            def fake_cli(command, **kwargs):
                commands.append(command)
                if command[1:3] == ["kernels", "status"]:
                    return subprocess.CompletedProcess(command, 0, f'Kernel tester/run has status "{next(states)}"', "")
                self.assertEqual(command[1:4], ["kernels", "output", "tester/run"])
                self.assertNotIn("shell", kwargs)
                destination = Path(command[command.index("-p") + 1])
                shutil.copyfile(source, destination / source.name)
                self.assertEqual(command[-2:], ["--file-pattern", pull.OUTPUT_PATTERN])
                return subprocess.CompletedProcess(command, 0, "Downloaded explicit fixture", "")

            with patch.object(pull, "kaggle_command", return_value=["kaggle"]), \
                 patch.object(pull.subprocess, "run", side_effect=fake_cli), \
                 patch.object(pull.time, "sleep") as sleep, \
                 patch.dict("os.environ", {"KAGGLE_KERNEL": ""}), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(pull.main(["pull", "--kernel", "tester/run", "--wait", "--results-dir", str(results)]), 0)
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(pull.main(["pull", "--results-dir", str(results)]), 0)
            self.assertEqual(len(commands), 6)
            self.assertEqual(json.loads((results / "kaggle/connection.json").read_text()), {"kernel": "tester/run"})

    def test_wait_failure_does_not_download_or_update_existing_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "latest.json").write_text('{"keep": true}')
            with patch.object(pull, "kaggle_command", return_value=["kaggle"]), \
                 patch.object(pull, "call_kaggle", return_value='Kernel tester/run has status "running"') as cli, \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pull.main(["pull", "--kernel", "tester/run", "--results-dir", str(root)]), 1)
            self.assertEqual(cli.call_count, 1)
            self.assertEqual((root / "latest.json").read_text(), '{"keep": true}')
            self.assertFalse((root / "kaggle").exists())

    def test_archive_selection_uses_manifest_and_rejects_ambiguous_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("old_export.zip", "new_export.zip"):
                (root / name).touch()
            with self.assertRaisesRegex(ValueError, "nhiều lượt"):
                pull.select_archive(root)
            self.assertEqual(pull.select_archive(root, "old").name, "old_export.zip")
            (root / "llmxcpg_download.json").write_text('{"export_file":"new_export.zip"}')
            self.assertEqual(pull.select_archive(root).name, "new_export.zip")
            (root / "llmxcpg_download.json").write_text('{"export_file":"missing_export.zip"}')
            (root / "checkpoint_latest.zip").touch()
            with self.assertRaisesRegex(FileNotFoundError, "manifest"):
                pull.select_archive(root)

    def test_reject_summary_and_input_bundle_without_modifying_latest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "summary.zip"
            fixture_zip(source, summary=True)
            with self.assertRaisesRegex(ValueError, "tổng hợp"):
                pull.extract_run(source, root / "run")
            self.assertFalse((root / "run").exists())
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("bundle_manifest.json", "{}")
            with self.assertRaisesRegex(ValueError, "thiếu kết quả"):
                pull.extract_run(source, root / "run")

    def test_reject_windows_traversal_duplicates_and_symlinks_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "fixture.zip"
            for name in ("../outside.txt", "/outside.txt", "C:/outside.txt", "sven\\outside.txt", "CON.txt",
                         "sven./bad.txt", "SUITE_CONFIG.JSON"):
                fixture_zip(source, extra={name: "bad"})
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pull.extract_run(source, root / "run")
                self.assertFalse((root / "run").exists())
            fixture_zip(source)
            with zipfile.ZipFile(source, "a") as archive:
                member = zipfile.ZipInfo("link")
                member.create_system = 3
                member.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(member, "../outside.txt")
            with self.assertRaisesRegex(ValueError, "không an toàn"):
                pull.extract_run(source, root / "run")

    def test_error_run_still_attempts_to_download_partial_artifacts(self):
        with patch.object(pull, "call_kaggle", return_value='Kernel tester/run has status "error"'), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pull.wait_for_run(["kaggle"], "tester/run", wait=True), "error")

    def test_missing_login_gives_actionable_message_without_echoing_auth_help(self):
        failure = subprocess.CompletedProcess(["kaggle"], 1, "Authentication required to call the Kaggle API.", "")
        with patch.object(pull.subprocess, "run", return_value=failure):
            with self.assertRaisesRegex(RuntimeError, "kaggle auth login"):
                pull.call_kaggle(["kaggle"], ["kernels", "status", "tester/run"])

    def test_unsaved_run_explains_save_version_instead_of_requesting_login_again(self):
        failure = subprocess.CompletedProcess(["kaggle"], 1, "404 Client Error: Not Found", "")
        with patch.object(pull.subprocess, "run", return_value=failure):
            with self.assertRaisesRegex(RuntimeError, "Save Version"):
                pull.call_kaggle(["kaggle"], ["kernels", "status", "tester/run"])


if __name__ == "__main__":
    unittest.main()
