"""Validate checkpoint metadata, tokenizers and all Q source windows before loading weights."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from reproduction.pipeline import load_sources, read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--q-model", default="QCRI/LLMxCPG-Q")
    parser.add_argument("--q-revision", default="main")
    parser.add_argument("--d-model", default="QCRI/LLMxCPG-D")
    parser.add_argument("--d-revision", default="main")
    parser.add_argument("--d-base-model")
    parser.add_argument("--base-revision", default="main")
    args = parser.parse_args(argv)
    cache = Path(os.environ.get("LLMXCPG_CACHE", "/tmp/llmxcpg_hf_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    from transformers import AutoConfig, AutoTokenizer
    from huggingface_hub import hf_hub_download
    from reproduction.runtime_models import QueryModel, pin

    identity = read_json(args.run_dir / "suite_config.json")
    pin_dir = args.run_dir / "model_preflight"
    pin_dir.mkdir(exist_ok=True)
    model_args = SimpleNamespace(run_dir=pin_dir)
    q_sha = pin(model_args, "q", args.q_model, args.q_revision)
    d_sha = pin(model_args, "d", args.d_model, args.d_revision)
    q_config = AutoConfig.from_pretrained(args.q_model, revision=q_sha)
    if q_config.model_type != "qwen2":
        raise ValueError("Q architecture is incompatible with the runner device map")
    tokenizer = AutoTokenizer.from_pretrained(args.q_model, revision=q_sha)
    if not tokenizer.chat_template:
        raise ValueError("Q tokenizer has no chat template")
    adapter_file = (Path(args.d_model) / "adapter_config.json" if Path(args.d_model).is_dir()
                    else Path(hf_hub_download(args.d_model, "adapter_config.json", revision=d_sha)))
    adapter = read_json(adapter_file)
    base_id = args.d_base_model or adapter["base_model_name_or_path"]
    base_sha = pin(model_args, "d_base", base_id, args.base_revision)
    base_config = AutoConfig.from_pretrained(base_id, revision=base_sha)
    quantization = dict(base_config.quantization_config)
    if base_config.model_type != "qwen2" or not quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False)):
        raise ValueError("D base must be the supported Qwen2 4-bit checkpoint")
    d_tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_sha)
    no_ids, yes_ids = (d_tokenizer.encode(word, add_special_tokens=False) for word in ("No", "Yes"))
    if len(no_ids) != 1 or len(yes_ids) != 1 or no_ids == yes_ids:
        raise ValueError("D No/Yes labels must be different single tokens")
    model = QueryModel.__new__(QueryModel)
    model.args = SimpleNamespace(max_input_tokens=8128, q_max_new_tokens=2048)
    model.tokenizer = tokenizer
    report = {"weights_loaded": False, "training": False, "q_revision": q_sha,
              "d_revision": d_sha, "base_revision": base_sha,
              "no_token_id": no_ids[0], "yes_token_id": yes_ids[0], "datasets": {}}
    total = 0
    for name in identity["datasets"]:
        run = args.run_dir / name
        info = read_json(run / "run_info.json")
        samples, _ = load_sources(info["input_path"], info["limit"])
        windows, max_tokens = 0, 0
        for sample in samples:
            chunks = model.code_chunks(sample["code"])
            covered = set()
            for chunk in chunks:
                covered.update(range(chunk["start_line"], chunk["end_line"] + 1))
                tokens = len(tokenizer.encode(model.prompt_for(chunk["code"]), add_special_tokens=False))
                if tokens > 8128 or tokens + 2048 > q_config.max_position_embeddings:
                    raise ValueError(f"Q source window exceeds context: {name}/{sample['sample_id']}")
                max_tokens = max(max_tokens, tokens)
            if covered != set(range(1, len(sample["code"].splitlines()) + 1)):
                raise ValueError(f"Q windows lost source lines: {name}/{sample['sample_id']}")
            windows += len(chunks)
        total += len(samples)
        report["datasets"][name] = {"sources": len(samples), "q_windows": windows,
                                    "max_q_prompt_tokens": max_tokens, "all_source_lines_covered": True}
        print(f"MODEL PREFLIGHT {name}: {len(samples)} sources, {windows} Q windows, max prompt {max_tokens} tokens", flush=True)
        # Use exactly these resolved revisions when the actual GPU workers start.
        for filename in ("q_revision.json", "d_revision.json", "d_base_revision.json"):
            value = read_json(pin_dir / filename)
            target = run / filename
            if target.exists():
                previous = read_json(target)
                # Replacing 'main' with its identical resolved SHA changes no weights.
                if {**previous, "requested_revision": value["requested_revision"]} != value:
                    raise ValueError(f"Saved checkpoint identity differs from this preflight: {target}")
            write_json(target, value)
    report["source_records_checked"] = total
    write_json(args.run_dir / "model_preflight.json", report)
    print(f"PASS: model metadata/tokenizers and all {total} sources checked; no model weights loaded.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
