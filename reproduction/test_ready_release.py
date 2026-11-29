"""Exercise the shipped notebook/Input preflight on real bundled TEST source bytes, without GPUs."""
import contextlib
import io
import json
import runpy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from reproduction.bundle_io import file_inventory_id, unpack_bundle
from reproduction.pipeline import digest, read_json, write_json
from reproduction.prepare_run import prepare_run
# The installed Kaggle CLI owns the kaggle package; load our local builder by path.
_builder = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kaggle/build_full_pipeline.py"))
build_full, build_notebook = _builder["main"], _builder["build_notebook"]
from reproduction.suite import main as run_suite, restore_suite
from reproduction.import_progress import import_v5

ROOT = Path(__file__).resolve().parents[1]


class ReadyReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = tempfile.TemporaryDirectory()
        cls.ready = Path(cls.output.name)
        with contextlib.redirect_stdout(io.StringIO()):
            build_full(["--output-dir", str(cls.ready)])

    @classmethod
    def tearDownClass(cls):
        cls.output.cleanup()

    def make_input(self, root):
        attached = root / "input"
        attached.mkdir()
        shutil.copyfile(self.ready / "llmxcpg_full_pipeline_bundle.zip", attached / "llmxcpg_full_pipeline_bundle.zip")
        return attached

    def test_only_referenced_original_test_sources_and_all_file_hashes(self):
        with zipfile.ZipFile(self.ready / "llmxcpg_full_pipeline_bundle.zip") as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("bundle_manifest.json"))
            self.assertEqual(manifest["bundle_id"], file_inventory_id(manifest["files"]))
            self.assertEqual(set(archive.namelist()), set(manifest["files"]) | {"bundle_manifest.json"})
            for name, expected in manifest["files"].items():
                self.assertEqual(digest(archive.read(name)), expected, name)
            self.assertFalse(any("query_generation.json" in name or "_train.json" in name for name in archive.namelist()))
            provenance = json.loads(archive.read("test_source_manifest.json"))
            selected = {item["bundle_path"] for entry in provenance["datasets"].values() for item in entry["sources"]}
            bundled_sources = {name for name in archive.namelist() if name.startswith("data/test_sources/")}
            self.assertEqual(selected, bundled_sources)
            self.assertEqual(len(selected), 269)
            self.assertNotIn("all_source_code.zip", archive.namelist())
            self.assertNotIn("data/pkco_test.json", archive.namelist())
            self.assertEqual(set(provenance['datasets']), {'sven', 'reposvul', 'formai', 'primevul'})
        self.assertEqual(read_json(self.ready / "llmxcpg_full_pipeline.ipynb"), build_notebook())

    def test_zip_and_kaggle_extracted_input_both_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attached = self.make_input(root)
            zipped = unpack_bundle(attached, root / "from_zip")
            with zipfile.ZipFile(attached / "llmxcpg_full_pipeline_bundle.zip") as archive:
                archive.extractall(root / "extracted")
            extracted = unpack_bundle(root / "extracted", root / "from_directory")
            self.assertEqual(zipped, extracted)
            self.assertEqual((root / "from_zip/data/test_sources/primevul/primevul_test_safe_101.c").read_bytes(),
                             (root / "from_directory/data/test_sources/primevul/primevul_test_safe_101.c").read_bytes())

    def test_corrupt_or_old_inputs_fail_before_writing_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            attached = self.make_input(root)
            with zipfile.ZipFile(attached / "llmxcpg_full_pipeline_bundle.zip") as archive:
                payload = {name: archive.read(name) for name in archive.namelist()}
            payload["reproduction/pipeline.py"] += b"\n# corrupted\n"
            with zipfile.ZipFile(attached / "llmxcpg_full_pipeline_bundle.zip", "w") as archive:
                for name, raw in payload.items():
                    archive.writestr(name, raw)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                unpack_bundle(attached, root / "code")
            self.assertFalse((root / "code").exists())
            with zipfile.ZipFile(attached / "llmxcpg_full_pipeline_bundle.zip", "w") as archive:
                archive.writestr("bundle_manifest.json", '{"scope":"old_source_pool"}')
            with self.assertRaisesRegex(FileNotFoundError, "NEW"):
                unpack_bundle(attached, root / "code")

    def test_four_real_test_sets_prepare_and_resume_without_state_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code"
            unpack_bundle(self.make_input(root), code)
            expected = {"primevul": (12, 80, 0.594), "formai": (96, 383, 0.547), "sven": (41, 254, 0.334),
                        "reposvul": (120, 120, 0.193)}
            for name, (programs, slices, threshold) in expected.items():
                run = root / name
                with contextlib.redirect_stdout(io.StringIO()):
                    info = prepare_run(code, run, name)
                self.assertEqual((info["selected_source_programs"], info["prepared_test_records"], info["threshold"]),
                                 (programs, slices, threshold))
                rows = read_json(info["input_path"])
                self.assertEqual(sorted(i for row in rows for i in row["reference_row_indices"]), list(range(slices)))
                self.assertEqual({row["split"] for row in rows}, {"test"})
                self.assertEqual(digest(Path(info["input_path"]).read_bytes()), read_json(run / "test_input_manifest.json")["raw_test_sha256"])
                before = {path.name: path.read_bytes() for path in run.rglob("*.json")}
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(prepare_run(code, run, name), info)
                self.assertEqual(before, {path.name: path.read_bytes() for path in run.rglob("*.json")})
            for name in ("pkco",):
                with self.assertRaisesRegex(ValueError, "cannot run the full pipeline"):
                    prepare_run(code, root / name, name)
                self.assertFalse((root / name).exists())

    def test_unmapped_sets_and_modified_source_fail_before_run_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = root / "code"
            unpack_bundle(self.make_input(root), code)
            for name in ("pkco",):
                with self.assertRaisesRegex(ValueError, "cannot run the full pipeline"):
                    prepare_run(code, root / name, name)
                self.assertFalse((root / name).exists())
            source = next((code / "data/test_sources/primevul").glob("*.c"))
            source.write_bytes(source.read_bytes() + b"\n// modified\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                prepare_run(code, root / "primevul")
            self.assertFalse((root / "primevul").exists())

    def test_notebook_default_preflight_subprocess_and_real_export(self):
        notebook = read_json(self.ready / "llmxcpg_full_pipeline.ipynb")
        cells = {cell["metadata"]["tags"][0]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
        for source in cells.values():
            compile(source, "notebook-cell", "exec")
        self.assertNotIn("getOrElse", cells["joern_check"])
        self.assertNotIn("fix_joern", cells["joern_check"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ns = {}
            with patch.dict("os.environ", {}, clear=False):
                exec(cells["config"], ns)
                self.assertIsNone(ns["LIMIT"])
                self.assertEqual(ns["DATASETS"], ["sven", "reposvul", "formai", "primevul"])
                self.assertFalse(ns["AUTO_RESUME"])
                self.assertEqual(ns["RUN_LABEL"], "full_test_final")
                self.assertIsNone(ns["CHECKPOINT_DATASET"])
                self.assertEqual(len(ns["Q_REVISION"]), 40)
                ns.update(CODE_DIR=root / "code", INPUT_ROOT=self.make_input(root), WORK_ROOT=root / "working")
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(cells["bundle"], ns)
            info = read_json(ns["RUN_DIR"] / "suite_config.json")
            self.assertEqual(info["datasets"], ["sven", "reposvul", "formai", "primevul"])
            command = [*ns["pipeline_command"], "--stage", "export"]
            result = subprocess.run(command, cwd=ns["CODE_DIR"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            metrics = read_json(ns["RUN_DIR"] / "suite_metrics.json")
            self.assertFalse(metrics["full_pipeline_completed"])
            self.assertEqual(metrics["status_counts"], {"not_attempted": 269})
            self.assertEqual(metrics["prepared_test_records"], 837)
            with zipfile.ZipFile(str(ns["RUN_DIR"]) + "_summary.zip") as summary:
                self.assertTrue({"suite_metrics.json", "all_predictions.csv", "dataset_metrics.csv", "suite_config.json", "table_results.json"}.issubset(summary.namelist()))
            # Import the REAL prepared 269-source export through the public local CLI.
            # No models have run: scores must remain unavailable, not synthetic accuracy.
            result = subprocess.run([sys.executable, str(ROOT / "cli.py"), "pull", "--from-zip",
                                     str(ns["RUN_DIR"]) + "_export.zip", "--results-dir", str(root / "local_results")],
                                    capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("N/A", result.stdout)
            self.assertIn("0/269", result.stdout)
            self.assertIn("INCOMPLETE", result.stdout)
            table = read_json(root / "local_results/table_results.json")
            self.assertEqual(len(table["rows"]), 5)
            self.assertTrue(all(row["F1-Score"] is None for row in table["rows"]))

    def test_suite_exports_all_records_and_restores_four_dataset_paths(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, run = root / 'code', root / 'run'
            unpack_bundle(self.make_input(root), code)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_suite(['--code-dir', str(code), '--run-dir', str(run), '--stage', 'prepare']), 0)
            metrics = read_json(run / 'suite_metrics.json')
            self.assertEqual(metrics['planned_source_samples'], 269)
            self.assertEqual(metrics['prepared_test_records'], 837)
            self.assertEqual(metrics['label_conflict_sources'], 3)
            self.assertEqual(metrics['conflict_free_metrics']['planned_source_samples'], 266)
            self.assertIsNone(metrics['f1'])
            with (run / 'all_predictions.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 269)
            self.assertEqual(sum(row['label_conflict'] == 'True' for row in rows), 3)
            self.assertTrue(any(row['cwe'] for row in rows if row['dataset'] == 'reposvul'))
            restored = root / 'restored'
            restore_suite(str(run) + '_export.zip', restored)
            for name in metrics['selected_datasets']:
                info = read_json(restored / name / 'run_info.json')
                self.assertEqual(info['run_dir'], str((restored / name).resolve()))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_suite(['--code-dir', str(code), '--run-dir', str(restored), '--stage', 'export']), 0)
            self.assertEqual(read_json(restored / 'suite_metrics.json'), metrics)

    def test_suite_continues_all_datasets_and_keeps_each_threshold(self):
        """Explicit CPU fixture: no real Q/Joern/D predictions are made here."""
        from subprocess import CompletedProcess
        original_run = subprocess.run
        visited = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, run = root / 'code', root / 'run'
            unpack_bundle(self.make_input(root), code)

            def fixture_worker(command, **kwargs):
                if 'reproduction.pipeline' not in command or '--stage' in command:
                    return original_run(command, **kwargs)
                directory = Path(command[command.index('--run-dir') + 1])
                visited.append(directory.name)
                threshold = float(command[command.index('--threshold') + 1])
                folder = next((directory / 'samples').iterdir())
                prediction = {'status': 'ok', 'probability_vulnerable': 0.4,
                              'predicted_label': int(0.4 >= threshold), 'fixture': True}
                write_json(folder / 'queries.json', {'queries': ['sink.reachableByFlows(source).l']})
                write_json(folder / 'slices.json', {'status': 'sliced', 'slices': [{'fixture': True}]})
                write_json(folder / 'classification.json', {'status': 'ok', 'slices': [prediction]})
                original_run([*command, '--stage', 'export'], cwd=code, capture_output=True, check=True)
                return CompletedProcess(command, 2)

            with patch('reproduction.suite.subprocess.run', side_effect=fixture_worker), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_suite(['--code-dir', str(code), '--run-dir', str(run)]), 2)
            self.assertEqual(visited, ['sven', 'reposvul', 'formai', 'primevul'])
            metrics = read_json(run / 'suite_metrics.json')
            self.assertEqual(metrics['successful_labeled_sources'], 4)
            self.assertFalse(metrics['full_pipeline_completed'])
            for name, value in metrics['datasets'].items():
                self.assertEqual(value['successful_labeled_sources'], 1)

    def test_v5_import_preserves_predictions_without_reading_large_path_json(self):
        """Explicit synthetic v5 progress; model outputs below are test fixtures."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, old, new = root / 'code', root / 'old', root / 'new'
            unpack_bundle(self.make_input(root), code)
            with contextlib.redirect_stdout(io.StringIO()):
                run_suite(['--code-dir', str(code), '--run-dir', str(old), '--stage', 'prepare'])
            identity = read_json(old / 'suite_config.json')
            identity['release'] = 'full-test-v5'
            write_json(old / 'suite_config.json', identity)
            sample = next((old / 'sven/samples').iterdir())
            write_json(sample / 'queries.json', {'queries': ['sink.reachableByFlows(source).l']})
            write_json(sample / 'slices.json', {'status': 'sliced', 'slices': [{'fixture': True}]})
            write_json(sample / 'classification.json', {'status': 'ok', 'slices': [{'fixture': True,
                       'probability_vulnerable': 0.4, 'predicted_label': 1}]})
            write_json(sample / 'execution_paths.json', {'backward_paths': 'must never be loaded'})
            original_prediction = (sample / 'classification.json').read_bytes()
            original_read = Path.read_bytes

            def bounded_read(path):
                if path.name in ('execution_paths.json', 'validated_paths.json'):
                    raise AssertionError('Legacy path diagnostics must not be loaded into memory')
                return original_read(path)

            with patch.object(Path, 'read_bytes', bounded_read), contextlib.redirect_stdout(io.StringIO()):
                report = import_v5(old, new, code)
                run_suite(['--code-dir', str(code), '--run-dir', str(new), '--stage', 'export'])
            self.assertGreater(report['omitted_bytes'], 0)
            imported = new / 'sven/samples' / sample.name
            self.assertEqual((imported / 'classification.json').read_bytes(), original_prediction)
            self.assertFalse((imported / 'execution_paths.json').exists())
            self.assertEqual(read_json(new / 'suite_metrics.json')['successful_labeled_sources'], 1)
            config = read_json(old / 'sven/pipeline_config.json')
            config['models_code_sha256'] = '0' * 64
            write_json(old / 'sven/pipeline_config.json', config)
            with self.assertRaisesRegex(ValueError, 'model/prompt changes'):
                import_v5(old, root / 'rejected', code)
            self.assertFalse((root / 'rejected').exists())


if __name__ == "__main__":
    unittest.main()
