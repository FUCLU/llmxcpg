"""Read-only verification of saved source predictions and their actual D inputs."""
import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from reproduction.evaluation_data import format_d_instruction


def audit(root, code_dir=None):
    root = Path(root)
    code_dir = Path(code_dir) if code_dir else Path(__file__).resolve().parents[1]
    read = lambda path: json.loads(Path(path).read_text(encoding="utf-8-sig"))
    sha = lambda raw: hashlib.sha256(raw).hexdigest()
    suite = read(root / "suite_config.json")
    combined = list(csv.DictReader((root / "all_predictions.csv").open(encoding="utf-8", newline="")))
    report = {"run_directory": str(root.resolve()), "bundle_id": suite["bundle_id"], "datasets": {},
              "validation_scope": "raw/reference hashes, source labels, source-line mapping, D prompt hashes, logits, source aggregation and CSV metrics; large backward-path diagnostics are not loaded"}
    for name in suite["datasets"]:
        folder = root / name
        rows = list(csv.DictReader((folder / "predictions.csv").open(encoding="utf-8", newline="")))
        raw_path = folder / "data" / f"{name}_raw_test.json"
        raw, manifest, config = read(raw_path), read(folder / "test_input_manifest.json"), read(folder / "pipeline_config.json")
        assert sha(raw_path.read_bytes()) == manifest["raw_test_sha256"] == config["input_sha256"], name
        ref_rel = manifest.get("reference_rel_path") or f"data/{name}_test.json"
        assert sha((code_dir / ref_rel).read_bytes()) == manifest["reference_sha256"], name
        selected_raw = raw[:config.get("limit")]
        assert len(rows) == len(selected_raw)
        assert [{k: v for k, v in r.items() if k != "dataset"} for r in combined if r["dataset"] == name] == rows
        instruction = read(folder / "d_instruction.json")["instruction"]
        replaced = format_d_instruction(instruction)
        system = (code_dir / "prompts/detect_system_prompt.txt").read_text(encoding="utf-8")
        d_model_info = read(folder / "d_model.json") if (folder / "d_model.json").is_file() else {}
        is_chat_prompt = d_model_info.get("prompt_format") == "qwen3_chat_no_thinking"
        tokens, probabilities, counts, verified_slices = [], [], Counter(tp=0, fp=0, fn=0, tn=0), 0
        for row, source in zip(rows, selected_raw):
            assert row["file_name"] == source["file_name"] and int(row["true_label"]) == source["label"]
            assert row["code_sha256"] == sha(source["code"].encode("utf-8"))
            if row["status"] != "ok":
                assert row["predicted_label"] == row["probability_vulnerable"] == ""
                continue
            sample = folder / "samples" / row["sample_id"]
            slices, predictions = read(sample / "slices.json")["slices"], read(sample / "classification.json")["slices"]
            assert len(slices) == len(predictions)
            for sl, pred in zip(slices, predictions):
                if sl.get("pre_sliced") or manifest.get("data_type") == "slice":
                    expected = sl["input"]
                    assert (sample / f"slice-{sl['path_index']}.c").read_text(encoding="utf-8") == expected
                else:
                    expected = "\n".join(source["code"].splitlines()[line - 1] for line in sl["context_lines"]) + "\n"
                    assert expected == sl["input"]
                assert sha(expected.encode("utf-8")) == sl["input_sha256"] == pred["input_sha256"]
                assert pred["true_label"] == source["label"]
                if not is_chat_prompt:
                    prompt = f"{system}\n\n## Instruction:\n{replaced}\n## Input:\n{expected}\n## Response:\n"
                    assert sha(prompt.encode("utf-8")) == pred["prompt_sha256"]
                logits = pred["logits_no_yes"]
                probability = 1 / (1 + math.exp(logits[0] - logits[1]))
                assert abs(probability - pred["probability_vulnerable"]) < 1e-6
                assert pred["predicted_label"] == int(pred["probability_vulnerable"] >= config["threshold"])
                assert pred["token_count"] <= config["max_input_tokens"]
                tokens.append(pred["token_count"])
                verified_slices += 1
            probability = max(p["probability_vulnerable"] for p in predictions)
            assert probability == float(row["probability_vulnerable"])
            actual, predicted = int(row["true_label"]), int(row["predicted_label"])
            assert predicted == int(probability >= config["threshold"])
            counts["tp" if actual and predicted else "fp" if predicted else "fn" if actual else "tn"] += 1
            probabilities.append(probability)
        metrics = read(folder / "metrics.json")
        per_slice = metrics.get("evaluation_unit") == "slice"
        if per_slice:
            counts = Counter(tp=0, fp=0, fn=0, tn=0)
            for row, source in zip(rows, selected_raw):
                if row["status"] != "ok":
                    continue
                sample = folder / "samples" / row["sample_id"]
                for pred in read(sample / "classification.json")["slices"]:
                    actual, predicted = int(pred["true_label"]), int(pred["predicted_label"])
                    counts["tp" if actual and predicted else "fp" if predicted else "fn" if actual else "tn"] += 1
            assert sum(counts.values()) == metrics["successful_labeled_slices"]
        else:
            assert sum(counts.values()) == metrics["successful_labeled_sources"]
        assert dict(counts) == metrics["confusion_matrix"]
        good, tp, fp, fn, tn = sum(counts.values()), counts['tp'], counts['fp'], counts['fn'], counts['tn']
        computed = {'accuracy': (tp + tn) / good if good else None,
                    'precision': (tp / (tp + fp) if tp + fp else 0) if good else None,
                    'recall': (tp / (tp + fn) if tp + fn else 0) if good else None,
                    'f1': (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0) if good else None,
                    'fpr': (fp / (fp + tn) if fp + tn else None) if good else None}
        for key, value in computed.items():
            if key == "fpr" and "fpr" not in metrics:
                continue
            assert metrics[key] is None if value is None else abs(metrics[key] - value) < 1e-12
        report["datasets"][name] = {"planned_sources": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
                "classified_sources": len(probabilities), "coverage": len(probabilities) / len(rows),
                "confusion_matrix": dict(counts), "verified_d_slices": verified_slices,
                **{k: metrics.get(k, computed[k]) for k in ("accuracy", "precision", "recall", "f1", "fpr")},
                "d_token_count_range": [min(tokens), max(tokens)] if tokens else None,
                "no_yes_instruction_replacement_applied": instruction != replaced}
    sizes = Counter()
    for path in root.rglob("*"):
        if path.is_file():
            sizes[path.name] += path.stat().st_size
    report["largest_artifact_types_bytes"] = dict(sizes.most_common(10))
    report["checks_passed"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.run_dir)
    raw = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(raw + "\n", encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
