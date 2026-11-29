"""Test resumable evaluation and real tiny-model adapter inference, without downloading weights."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from inference import evaluate
from inference.bundle_io import BUNDLE_NAME, inventory_id, restore_saved_run, unpack_bundle
import runpy

build_release = runpy.run_path(str(Path(__file__).resolve().parents[1] / "kaggle/build_kaggle.py"))["main"]
from reproduction.pipeline import ROOT, digest, read_json, write_json
from reproduction.runtime_models import pin


class EvaluationTests(unittest.TestCase):
    def args(self, root, **overrides):
        values = dict(dataset="primevul", input=None, run_dir=root / "run", limit=3, threshold=None,
                      max_input_tokens=8128, d_model="QCRI/LLMxCPG-D", d_revision="main",
                      d_base_model=None, base_revision="main")
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_resume_after_failure_keeps_successes_and_skips_model_when_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.args(root)
            calls = []

            class Predictor:
                fail = True

                def predict(self, code, instruction=None):
                    calls.append((code, instruction))
                    if len(calls) == 2 and self.fail:
                        raise RuntimeError("fixture failure after one committed prediction")
                    return {"status": "ok", "probability_vulnerable": 0.7, "predicted_label": 1, "token_count": 10}

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.evaluate(args, model_factory=lambda _: Predictor()), 2)
            first = (args.run_dir / "samples/000000.json").read_bytes()
            self.assertEqual(read_json(args.run_dir / "metrics.json")["not_attempted_samples"], 1)
            with zipfile.ZipFile(str(args.run_dir) + "_export.zip") as archive:
                self.assertEqual(archive.read("samples/000000.json"), first)
                self.assertIn("last_error.json", archive.namelist())
            Predictor.fail = False
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.evaluate(self.args(root), model_factory=lambda _: Predictor()), 0)
            self.assertEqual(len(calls), 4)  # first success is never run again
            self.assertEqual((args.run_dir / "samples/000000.json").read_bytes(), first)
            metrics = read_json(args.run_dir / "metrics.json")
            self.assertTrue(metrics["all_selected_classified"])
            self.assertFalse(metrics["full_dataset_processed"])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.evaluate(self.args(root), model_factory=lambda _: self.fail("unnecessary model load")), 0)
            restored = root / "restored"
            restore_saved_run(Path(str(args.run_dir) + "_export.zip"), restored)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.evaluate(self.args(root, run_dir=restored), model_factory=lambda _: self.fail("unnecessary download")), 0)

    def test_changed_threshold_or_input_refuses_to_mix_saved_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evaluate.prepare_run(self.args(root))
            before = (root / "run/run_config.json").read_bytes()
            with self.assertRaisesRegex(ValueError, "different data/code/settings"):
                evaluate.prepare_run(self.args(root, threshold=0.1))
            self.assertEqual((root / "run/run_config.json").read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "TEST JSON"):
                evaluate.prepare_run(self.args(root, input=ROOT / "data/llmxcpg_detect_train.json"))

    def test_metrics_exclude_errors_and_unattempted_rows_and_keep_duplicate_code_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            test = root / "primevul_test.json"
            write_json(test, [{"instruction": "Classify", "input": "identical code", "output": label}
                             for label in ("Yes", "No", "No", "Yes", "No")])
            args = self.args(root, input=test, limit=None, threshold=0.5)
            _, config = evaluate.prepare_run(args)
            for selected, probability in zip(config["identity"]["selected_samples"], (0.8, 0.9, 0.1, None)):
                row = {**selected, "status": "error" if probability is None else "ok",
                       "probability_vulnerable": probability, "predicted_label": None if probability is None else int(probability >= 0.5)}
                write_json(args.run_dir / "samples" / f"{selected['row_index']:06d}.json", row)
            metrics = evaluate.export_results(args.run_dir)
            self.assertEqual(metrics["confusion_matrix"], {"tp": 1, "fp": 1, "fn": 0, "tn": 1})
            self.assertEqual((metrics["successful_samples"], metrics["failed_or_skipped"], metrics["not_attempted_samples"]), (3, 1, 1))
            self.assertAlmostEqual(metrics["f1"], 2 / 3)
            self.assertFalse(metrics["full_dataset_processed"])
            self.assertEqual(len({row["sample_id"] for row in evaluate.saved_predictions(args.run_dir, config["identity"])}), 4)
            # A process killed during atomic writing leaves only a .tmp file, not a valid prediction.
            (args.run_dir / "samples/000004.json.tmp").write_text('{"incomplete":', encoding="utf-8")
            self.assertEqual(evaluate.export_results(args.run_dir)["not_attempted_samples"], 1)

    def test_corrupt_prediction_is_rejected_and_os_lock_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.args(root)
            _, config = evaluate.prepare_run(args)
            selected = config["identity"]["selected_samples"][0]
            write_json(args.run_dir / "samples/000000.json", {**selected, "status": "ok", "probability_vulnerable": float("nan"), "predicted_label": 1})
            with self.assertRaisesRegex(ValueError, "Invalid saved probability"):
                evaluate.export_results(args.run_dir)
            with evaluate.run_lock(args.run_dir):
                with self.assertRaisesRegex(RuntimeError, "already using"):
                    with evaluate.run_lock(args.run_dir):
                        self.fail("second worker acquired lock")
            with evaluate.run_lock(args.run_dir):
                pass

    def test_local_checkpoint_is_fingerprinted_and_modified_weights_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "adapter"
            checkpoint.mkdir()
            (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture original weights")
            write_json(checkpoint / "adapter_config.json", {"base_model_name_or_path": "fixture-base"})
            args = self.args(root)
            args.run_dir.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                sha = pin(args, "d", str(checkpoint), "main")
                self.assertEqual(pin(args, "d", str(checkpoint), "main"), sha)
                (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture changed weights")
                with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                    pin(args, "d", str(checkpoint), "main")

    def test_shipped_bundle_hashes_test_counts_and_notebook_prepare_in_real_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ready = root / "ready"
            with contextlib.redirect_stdout(io.StringIO()):
                build_release(ready)
            with zipfile.ZipFile(ready / BUNDLE_NAME) as archive:
                self.assertIsNone(archive.testzip())
                manifest = json.loads(archive.read("inference_manifest.json"))
                self.assertEqual(manifest["bundle_id"], inventory_id(manifest["files"]))
                for name, expected in manifest["files"].items():
                    self.assertEqual(digest(archive.read(name)), expected)
                self.assertFalse(any("_train.json" in name or "query_generation.json" in name or name.endswith(".safetensors") for name in archive.namelist()))
                for dataset, count in {"primevul": 80, "formai": 383, "sven": 254, "reposvul": 120, "pkco": 138}.items():
                    self.assertEqual(len(json.loads(archive.read(f"data/{dataset}_test.json"))), count)
                archive.extractall(root / "extracted")
            self.assertEqual(unpack_bundle(ready, root / "zip-code"), unpack_bundle(root / "extracted", root / "extracted-code"))
            notebook = read_json(ready / "llmxcpg_inference.ipynb")
            cells = {cell["metadata"]["tags"][0]: "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"}
            for source in cells.values():
                compile(source, "notebook-cell", "exec")
            ns = {}
            with contextlib.redirect_stdout(io.StringIO()), patch.dict("os.environ"):
                exec(cells["config"], ns)
                ns.update(INPUT_ROOT=ready, CODE_DIR=root / "code", WORK_ROOT=root / "working")
                exec(cells["prepare"], ns)
            metrics = read_json(ns["RUN_DIR"] / "metrics.json")
            self.assertEqual((metrics["planned_samples"], metrics["not_attempted_samples"]), (80, 80))
            self.assertFalse(metrics["training"])
            result = subprocess.run([sys.executable, "-c", "import sys; from inference.evaluate import main; main(sys.argv[1:]); assert 'torch' not in sys.modules", "--run-dir", str(ns["RUN_DIR"]), "--stage", "export"], cwd=ns["CODE_DIR"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_corrupt_bundle_and_restore_traversal_fail_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                build_release(root / "input")
            bundle = root / "input" / BUNDLE_NAME
            with zipfile.ZipFile(bundle) as archive:
                payload = {name: archive.read(name) for name in archive.namelist()}
            payload["inference/evaluate.py"] += b"corrupt"
            with zipfile.ZipFile(bundle, "w") as archive:
                for name, raw in payload.items():
                    archive.writestr(name, raw)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                unpack_bundle(root / "input", root / "code")
            self.assertFalse((root / "code").exists())
            malicious = root / "saved.zip"
            with zipfile.ZipFile(malicious, "w") as archive:
                archive.writestr("run_config.json", '{"identity":{}}')
                archive.writestr("../escaped.txt", "invalid")
            with self.assertRaisesRegex(ValueError, "Unsafe bundle path"):
                restore_saved_run(malicious, root / "restore")
            self.assertFalse((root / "restore").exists())

    def test_real_tiny_qwen_adapter_load_is_frozen_and_prediction_uses_record_instruction(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
        from reproduction.runtime_models import DetectionModel, InputTooLongError

        torch.manual_seed(9)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path, adapter_path = root / "base", root / "adapter"
            config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                 num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128)
            base = Qwen2ForCausalLM(config)
            base.save_pretrained(base_path)
            adapted = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM"))
            with torch.no_grad():
                for name, value in adapted.named_parameters():
                    if "lora_B" in name:
                        value.fill_(0.1)
            adapted.save_pretrained(adapter_path)
            loaded_base = AutoModelForCausalLM.from_pretrained(base_path)
            config.quantization_config = {"load_in_4bit": True}
            prompts = []

            class Tokenizer:
                def encode(self, word, **kwargs): return [5 if word == "No" else 6]
                def __call__(self, prompt, **kwargs):
                    prompts.append(prompt)
                    return {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones((1, 4), dtype=torch.long)}

            args = self.args(root, d_model=str(adapter_path), d_base_model=str(base_path))
            evaluate.prepare_run(args)
            with patch("reproduction.runtime_models.gpu_context", return_value=(torch, [])), patch("torch.cuda.device_count", return_value=1), patch("transformers.AutoConfig.from_pretrained", return_value=config), patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=loaded_base), patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer()), contextlib.redirect_stdout(io.StringIO()):
                model = DetectionModel(args)
            self.assertFalse(model.model.training)
            self.assertTrue(all(not value.requires_grad for value in model.model.parameters()))
            result = model.predict("int test;", instruction="A distinct instruction: Single word: VULNERABLE or BENIGN")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["logits_no_yes"]), 2)
            self.assertIn("A distinct instruction: Single word: Yes", prompts[-1])
            self.assertGreater(read_json(args.run_dir / "d_model.json")["nonzero_lora_b_modules"], 0)
            model.args.max_input_tokens = 3
            with self.assertRaises(InputTooLongError):
                model.predict("int test;")


if __name__ == "__main__":
    unittest.main()
