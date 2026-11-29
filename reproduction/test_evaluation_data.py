"""Test-only dataset provenance, source mapping and pre-model validation."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from reproduction import pipeline
from reproduction.evaluation_data import TEST_DATASETS, inventory
from reproduction.prepare_test_sources import prepare

ROOT = Path(__file__).resolve().parents[1]


class TestOnlyDataTests(unittest.TestCase):
    def test_canonical_test_bytes_match_downloaded_files(self):
        summary = inventory(ROOT / "data")
        counts = {"primevul": 80, "formai": 383, "sven": 254, "reposvul": 120, "pkco": 138}
        for name, spec in TEST_DATASETS.items():
            canonical = (ROOT / "data" / spec["file"]).read_bytes()
            legacy = (ROOT / "llmxcpg-main/llmxcpg-main/data" / spec["legacy_file"]).read_bytes()
            self.assertEqual(canonical, legacy)
            self.assertEqual(summary["datasets"][name]["prepared_test_records"], counts[name])
        self.assertEqual(sum(counts.values()), 975)
        self.assertEqual(summary["datasets"]["pkco"]["records_missing_source_name"], 138)
        self.assertEqual(summary["datasets"]["reposvul"]["embedded_code_hashes_with_conflicting_labels"], 1)

    def test_source_mapping_selects_only_test_references_from_extracted_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test.c").write_text("int test(void) {return 1;}", encoding="utf-8")
            (root / "train.c").write_text("int training(void) {return 2;}", encoding="utf-8")
            refs = [{"file_name": "test.c", "output": "VULNERABLE", "input": "prepared slice"}] * 2
            result = prepare(refs, root, dataset="sven")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]["dataset"], "sven_test_source_programs")
            self.assertEqual(result[0]["split"], "test")
            self.assertEqual(result[0]["reference_row_indices"], [0, 1])
            self.assertEqual(result[0]["code"], "int test(void) {return 1;}")
            self.assertNotIn("training", result[0]["code"])

    def test_missing_names_and_conflicting_raw_code_labels_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "source.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("safe.c", "int identical(void) {return 1;}")
                z.writestr("vul.c", "int identical(void) {return 1;}")
            with self.assertRaisesRegex(ValueError, "no source filename"):
                prepare([{"output": "Yes"}], archive)
            with self.assertRaisesRegex(ValueError, "conflicting test labels"):
                prepare([{"file_name": "safe.c", "output": "No"}, {"file_name": "vul.c", "output": "Yes"}], archive)
            with self.assertRaisesRegex(ValueError, "Missing ground-truth"):
                prepare([{"file_name": "safe.c"}], archive)

    def test_manifest_is_validated_before_loading_a_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "raw_test.json"
            pipeline.write_json(input_path, [{"code": "int f(void) {return 0;}", "label": 0}])
            run = root / "run"
            manifest = {"scope": "full_pipeline_test_only", "dataset": "fixture", "prepared_test_records": 2,
                        "mapped_test_source_programs": 1, "raw_test_sha256": "0" * 64}
            pipeline.write_json(run / "test_input_manifest.json", manifest)
            argv = ["--input", str(input_path), "--run-dir", str(run), "--threshold", "0.594"]
            with patch.object(pipeline, "generate_stage") as generate, self.assertRaisesRegex(ValueError, "manifest does not match"):
                pipeline.main([*argv, "--stage", "q"])
            generate.assert_not_called()
            manifest["raw_test_sha256"] = pipeline.digest(input_path.read_bytes())
            pipeline.write_json(run / "test_input_manifest.json", manifest)
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.main([*argv, "--stage", "export"])
            metrics = pipeline.read_json(run / "metrics.json")
            self.assertEqual(metrics["data_split"], "test")
            self.assertEqual(metrics["prepared_test_records"], 2)
            self.assertEqual(metrics["mapped_test_source_programs"], 1)
            with zipfile.ZipFile(str(run) + "_summary.zip") as z:
                self.assertIn("test_input_manifest.json", z.namelist())



if __name__ == "__main__":
    unittest.main()
