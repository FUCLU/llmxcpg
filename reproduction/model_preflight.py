"""Validate checkpoint metadata, tokenizers, and source/slice limits before loading weights."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from reproduction.evaluation_data import DATA_TYPES, default_d_instruction, format_d_instruction
from reproduction.pipeline import artifact_dir, load_sources, read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-type", choices=DATA_TYPES, default=None)
    parser.add_argument("--stages", nargs="+", choices=("q", "joern", "d"), default=None)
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
    data_type = args.data_type or identity.get("data_type", "original")
    stages = args.stages or (["d"] if data_type == "slice" else ["q", "joern", "d"])
    check_q = (data_type == "original") and ("q" in stages)
    check_d = ("d" in stages)

    pin_dir = args.run_dir / "model_preflight"
    pin_dir.mkdir(exist_ok=True)
    model_args = SimpleNamespace(run_dir=pin_dir)

    q_sha = None
    q_config = None
    tokenizer = None
    if check_q:
        q_sha = pin(model_args, "q", args.q_model, args.q_revision)
        q_config = AutoConfig.from_pretrained(args.q_model, revision=q_sha)
        if q_config.model_type != "qwen2":
            raise ValueError("Q architecture is incompatible with the runner device map")
        tokenizer = AutoTokenizer.from_pretrained(args.q_model, revision=q_sha)
        if not tokenizer.chat_template:
            raise ValueError("Q tokenizer has no chat template")

    d_sha = None
    base_sha = None
    d_tokenizer = None
    no_ids = [None]
    yes_ids = [None]
    if check_d:
        d_sha = pin(model_args, "d", args.d_model, args.d_revision)
        local_adapter = Path(args.d_model) / "adapter_config.json"
        adapter = None
        if Path(args.d_model).is_dir():
            if local_adapter.is_file():
                adapter = read_json(local_adapter)
        else:
            try:
                adapter = read_json(hf_hub_download(args.d_model, "adapter_config.json", revision=d_sha))
            except Exception:
                adapter = None
        if adapter is not None:
            base_id = args.d_base_model or adapter["base_model_name_or_path"]
            base_sha = pin(model_args, "d_base", base_id, args.base_revision)
        else:
            base_id = args.d_model
            base_sha = pin(model_args, "d_base", base_id, args.d_revision)
        base_config = AutoConfig.from_pretrained(base_id, revision=base_sha)
        quantization = dict(getattr(base_config, "quantization_config", None) or {})
        if base_config.model_type not in ("qwen2", "qwen3"):
            raise ValueError("D base must be a supported Qwen2 or Qwen3 checkpoint")
        if adapter is not None and not quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False)):
            raise ValueError("D LoRA base must be the supported Qwen2 4-bit checkpoint")
        d_tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_sha)
        no_ids, yes_ids = (d_tokenizer.encode(word, add_special_tokens=False) for word in ("No", "Yes"))
        if len(no_ids) != 1 or len(yes_ids) != 1 or no_ids == yes_ids:
            raise ValueError("D No/Yes labels must be different single tokens")

    model = None
    if check_q:
        model = QueryModel.__new__(QueryModel)
        model.args = SimpleNamespace(max_input_tokens=8128, q_max_new_tokens=2048)
        model.tokenizer = tokenizer

    report = {
        "weights_loaded": False,
        "training": False,
        "data_type": data_type,
        "stages": stages,
        "q_revision": q_sha,
        "d_revision": d_sha,
        "base_revision": base_sha,
        "no_token_id": no_ids[0],
        "yes_token_id": yes_ids[0],
        "datasets": {},
    }
    total = 0
    system_prompt = (Path(__file__).resolve().parents[1] / "prompts/detect_system_prompt.txt").read_text(encoding="utf-8")
    for name in identity["datasets"]:
        run = args.run_dir / name
        info = read_json(run / "run_info.json")
        samples, _ = load_sources(info["input_path"], info["limit"])
        if check_q:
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
            report["datasets"][name] = {
                "sources": len(samples),
                "q_windows": windows,
                "max_q_prompt_tokens": max_tokens,
                "all_source_lines_covered": True,
            }
            print(f"MODEL PREFLIGHT {name} [Q]: {len(samples)} sources, {windows} Q windows, max prompt {max_tokens} tokens", flush=True)
        else:
            d_inst_file = run / "d_instruction.json"
            instruction = read_json(d_inst_file)["instruction"] if d_inst_file.is_file() else default_d_instruction()
            replaced = format_d_instruction(instruction)
            slice_count, max_d_tokens = 0, 0
            for sample in samples:
                sl_path = artifact_dir(run, sample) / "slices.json"
                if not sl_path.is_file():
                    continue
                for sl in read_json(sl_path)["slices"]:
                    slice_count += 1
                    if d_tokenizer is not None:
                        prompt = f"{system_prompt}\n\n## Instruction:\n{replaced}\n## Input:\n{sl['input']}\n## Response:\n"
                        tokens = len(d_tokenizer.encode(prompt, add_special_tokens=False))
                        max_d_tokens = max(max_d_tokens, tokens)
            report["datasets"][name] = {
                "sources": len(samples),
                "pre_sliced": data_type == "slice",
                "slices": slice_count,
                "max_d_prompt_tokens": max_d_tokens,
            }
            print(f"MODEL PREFLIGHT {name} [D]: {len(samples)} sources, {slice_count} slices, max D prompt {max_d_tokens} tokens", flush=True)

        total += len(samples)
        pin_files = []
        if check_q:
            pin_files.append("q_revision.json")
        if check_d:
            pin_files.extend(["d_revision.json", "d_base_revision.json"])
        for filename in pin_files:
            value = read_json(pin_dir / filename)
            target = run / filename
            if target.exists():
                previous = read_json(target)
                if {**previous, "requested_revision": value["requested_revision"]} != value:
                    raise ValueError(f"Saved checkpoint identity differs from this preflight: {target}")
            write_json(target, value)
    report["source_records_checked"] = total
    write_json(args.run_dir / "model_preflight.json", report)
    print(f"PASS: model metadata/tokenizers and all {total} sources checked ({data_type}); no model weights loaded.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
