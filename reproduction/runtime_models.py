"""GPU models for the isolated Q and D processes; no mocked predictions."""
import ast
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys

from reproduction.evaluation_data import format_d_instruction
from reproduction.pipeline import ROOT, digest, read_json, write_json


def gpu_context():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    cache = Path(os.environ.get("LLMXCPG_CACHE", "/tmp/llmxcpg_hf_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    import torch
    count = torch.cuda.device_count()
    memory = [{"index": index, "name": torch.cuda.get_device_name(index),
               "free_gib": torch.cuda.mem_get_info(index)[0] / 1024 ** 3} for index in range(count)]
    print(f"CUDA devices: {count}; free memory: {memory}", flush=True)
    if not count or (count == 1 and memory[0]["free_gib"] < 28):
        raise RuntimeError(f"Need two GPUs with >=12 GiB free each, or one GPU with >=28 GiB free. Observed: {memory}. Select T4 x2 and restart the kernel.")
    if count >= 2 and min(row["free_gib"] for row in memory[:2]) < 12:
        raise RuntimeError("Insufficient free VRAM. Use a fresh GPU session; Q and D run in separate processes.")
    torch.manual_seed(42)
    return torch, memory


def device_map(config, count):
    if config.model_type not in ("qwen2", "qwen3"):
        raise ValueError("Only Qwen2 and Qwen3 checkpoints are supported by this device map.")
    if count == 1:
        return {"": 0}
    result = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
    half = (config.num_hidden_layers + 1) // 2
    result.update({f"model.layers.{index}": int(index >= half) for index in range(config.num_hidden_layers)})
    return result


def package_versions():
    return {name: version(name) for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "huggingface_hub")}


def pin(args, stage, model_id, requested):
    """Reuse resolved SHA on resume, even if 'main' changes in the meantime."""
    path = args.run_dir / f"{stage}_revision.json"
    local = Path(model_id)
    if local.is_dir():
        # Hash files incrementally: local Kaggle checkpoints need no Hub download,
        # and a changed snapshot must not be mixed with earlier predictions.
        print(f"Verifying local checkpoint: {local}", flush=True)
        files = {}
        for item in sorted(local.iterdir()):
            if item.is_file() and (item.suffix in (".json", ".safetensors", ".model")
                                   or (item.name.startswith("pytorch_model") and item.suffix == ".bin")
                                   or item.name in ("adapter_model.bin", "merges.txt", "vocab.txt")):
                checksum = hashlib.sha256()
                with item.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                files[item.name] = checksum.hexdigest()
        if not any(name.endswith(".safetensors") or (name.startswith(("pytorch_model", "adapter_model")) and name.endswith(".bin")) for name in files):
            raise ValueError(f"Local checkpoint has no model weights at its root: {local}")
        sha = digest(str(sorted(files.items())).encode())
        value = {"model": model_id, "requested_revision": requested, "sha": sha,
                 "source": "local_checkpoint", "files": files}
        if path.exists() and read_json(path) != value:
            raise ValueError("Local checkpoint changed for a resumed run. Use a new run directory.")
        write_json(path, value)
        return sha
    if path.exists():
        value = read_json(path)
        if value["model"] != model_id or value["requested_revision"] != requested:
            raise ValueError("Checkpoint identity changed for a resumed run.")
        return value["sha"]
    if local.is_absolute():
        raise FileNotFoundError(f"Local checkpoint directory does not exist: {local}")
    from huggingface_hub import HfApi
    sha = HfApi().model_info(model_id, revision=requested).sha
    write_json(path, {"model": model_id, "requested_revision": requested, "sha": sha})
    return sha


def save_environment(args):
    path = args.run_dir / "requirements-freeze.txt"
    if not path.exists():
        path.write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")


def source_q_prompt(code):
    """Reuse just the source prompt function without importing its Docker/API dependencies."""
    path = ROOT / "queries/generate_and_run_queries.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "gen_query_prompt")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["gen_query_prompt"](code)


JOERN_QUERY_RULES = '''
Runtime contract: Joern 4.0.408, Scala 3. Return ONLY valid JSON {"queries": [...]}.
No JSON comments, markdown or explanations. Queries are executed in order in one scope.
Use short executable dataflow queries. End with a traversal of Path objects, never text.
Materialize reusable node traversals with .l, then use .iterator when traversing again.
reachableByFlows requires sources: sinks.iterator.reachableByFlows(sources.iterator).l.
Its result is Path, not a CPG node; never call .caller or reachableByFlows on paths.
Use .filter(n => boolean) for Boolean predicates; .where expects a traversal.
Avoid invented helpers (.isSource, .variable, .isDereference), reserved variable names
such as var, .head on possibly empty lists, and converting nodes to code strings
before dataflow. Do not import code or write files; the runner does that.
Executable shape (choose actual sources and sinks from the provided code):
{"queries":["val sources = cpg.method.parameter.l",
"val sinks = cpg.call.nameExact(\\"strcpy\\").argument(2).l",
"sinks.iterator.reachableByFlows(sources.iterator).l"]}
'''


def generate_with_chunked_prefill(model, inputs, max_new_tokens, pad_token_id, torch_module):
    """Keep the complete prompt while bounding prefill intermediates; retry OOM once."""
    import copy
    import gc

    if not hasattr(model.generation_config, "prefill_chunk_size"):
        raise RuntimeError("Installed Transformers lacks prefill_chunk_size; use the pinned requirements.")
    attempts = []
    for chunk_size in (512, 128):
        config = copy.deepcopy(model.generation_config)
        config.max_new_tokens = max_new_tokens
        config.max_length = None
        config.do_sample = False
        config.use_cache = True
        config.prefill_chunk_size = chunk_size
        config.pad_token_id = pad_token_id
        try:
            with torch_module.inference_mode():
                output = model.generate(**inputs, generation_config=config, logits_to_keep=1)
                output = output.cpu()
            return output, {"prefill_chunk_size": chunk_size, "logits_to_keep": 1,
                            "oom_retries": attempts, "input_truncated": False}
        except torch_module.cuda.OutOfMemoryError as error:
            # Save only text; do not retain the failed forward's tensor traceback.
            attempts.append({"prefill_chunk_size": chunk_size, "error": str(error)})
        gc.collect()
        if inputs["input_ids"].is_cuda:
            torch_module.cuda.empty_cache()
        if chunk_size == 512:
            print("Q CUDA OOM: retrying the complete prompt with prefill chunks of 128 tokens.", flush=True)
    raise torch_module.cuda.OutOfMemoryError(
        "Q still exceeded VRAM after prefill chunks of 512 and 128; input was preserved. " + attempts[-1]["error"])


class QueryModel:
    def __init__(self, args):
        self.args = args
        self.torch, memory = gpu_context()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.set_verbosity_error()
        revision = pin(args, "q", args.q_model, args.q_revision)
        cache_repo = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + args.q_model.replace("/", "--"))
        cached_files = {path.resolve() for path in cache_repo.rglob("*.safetensors") if path.is_file()} if cache_repo.exists() else set()
        cached_bytes = sum(path.stat().st_size for path in cached_files)
        needed = max(0, 66_000_000_000 - cached_bytes) + 2_000_000_000
        free = shutil.disk_usage(Path(os.environ["HF_HOME"])).free
        if not Path(args.q_model).is_dir() and free < needed:
            raise RuntimeError(f"Q download needs approximately {needed / 1024**3:.1f} more GiB including reserve; only {free / 1024**3:.1f} GiB free. D also needs cache space.")
        config = AutoConfig.from_pretrained(args.q_model, revision=revision)
        self.tokenizer = AutoTokenizer.from_pretrained(args.q_model, revision=revision)
        if not self.tokenizer.chat_template:
            raise ValueError("Published Q tokenizer has no chat template.")
        mapping = device_map(config, self.torch.cuda.device_count())
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.torch.float16)
        print("Loading actual published Q weights (merged checkpoint ~65.5 GB download); quantizing on load.", flush=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            args.q_model, revision=revision, config=config, quantization_config=quantization,
            torch_dtype=self.torch.float16, device_map=mapping, low_cpu_mem_usage=True, attn_implementation="sdpa")
        self.model.eval()
        self.model.requires_grad_(False)
        self.input_device = self.model.get_input_embeddings().weight.device
        self.context_limit = config.max_position_embeddings
        write_json(args.run_dir / "q_model.json", {"model": args.q_model, "revision": revision,
                   "checkpoint_kind": "published merged weights, quantized NF4 on load; not base model substitution",
                   "prompt_style": "repository gen_query_prompt plus Joern 4 contract; compiler feedback on repair; tokenizer chat template",
                   "query_rules_sha256": digest(JOERN_QUERY_RULES.encode()),
                   "source_windows": "overlapping line windows covering every line; complete source passed to Joern",
                   "source_prompt_function_sha256": digest((ROOT / "queries/generate_and_run_queries.py").read_bytes()),
                   "device_map": mapping, "gpu_memory_before_load": memory, "packages": package_versions(),
                   "max_input_tokens": args.max_input_tokens, "max_new_tokens": args.q_max_new_tokens,
                   "do_sample": False, "dtype": "float16", "quantization": quantization.to_dict()})
        save_environment(args)

    def prompt_for(self, code, feedback=None, previous_response=None):
        message = source_q_prompt(code) + "\n" + JOERN_QUERY_RULES
        if feedback:
            message += ("\nThe previous attempt failed validation. Correct the queries using these diagnostics."
                        "\nPrevious response:\n" + (previous_response or "")[-3500:]
                        + "\nValidation diagnostics:\n" + feedback[-2500:])
        return self.tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                  tokenize=False, add_generation_prompt=True)

    def code_chunks(self, code):
        """Cover all lines with overlapping windows; the complete source goes to Joern."""
        lines = code.splitlines(keepends=True)
        budget = self.args.max_input_tokens - 1800  # Leave room for repair diagnostics.
        chunks, start = [], 0
        while start < len(lines):
            low, high, best = start + 1, len(lines), None
            while low <= high:
                end = (low + high) // 2
                prompt = self.prompt_for("".join(lines[start:end]))
                length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
                if length <= budget:
                    best, low = end, end + 1
                else:
                    high = end - 1
            if best is None:
                raise ValueError(f"A single source line {start + 1} exceeds the Q window budget; no code was discarded.")
            chunks.append({"code": "".join(lines[start:best]), "start_line": start + 1, "end_line": best})
            if best == len(lines):
                break
            start = max(start + 1, best - min(30, (best - start) // 5))
        return chunks

    def generate(self, code, feedback=None, previous_response=None):
        prompt = self.prompt_for(code, feedback, previous_response)
        # Diagnostics are persisted in full; shorten only feedback, never input code.
        while feedback and len(self.tokenizer.encode(prompt, add_special_tokens=False)) > self.args.max_input_tokens:
            feedback = feedback[-max(0, len(feedback) // 2):] if len(feedback) > 100 else None
            previous_response = (previous_response or "")[:len(previous_response or "") // 2]
            prompt = self.prompt_for(code, feedback, previous_response)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = inputs["input_ids"].shape[1]
        if length > self.args.max_input_tokens or length + self.args.q_max_new_tokens > self.context_limit:
            raise ValueError(f"Q input has {length} tokens; context limit exceeded; no truncation applied.")
        inputs = {key: value.to(self.input_device) for key, value in inputs.items()}
        output, memory_info = generate_with_chunked_prefill(
            self.model, inputs, self.args.q_max_new_tokens, self.tokenizer.eos_token_id, self.torch)
        generated = output[0, length:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text, {"prompt": prompt, "prompt_sha256": digest(prompt.encode("utf-8")),
                      "input_tokens": length, "output_tokens": len(generated),
                      "memory_strategy": memory_info,
                      "truncated": len(generated) >= self.args.q_max_new_tokens and generated[-1].item() != self.tokenizer.eos_token_id}


class InputTooLongError(ValueError):
    def __init__(self, length, limit):
        self.token_count = length
        super().__init__(f"D slice has {length} tokens; limit is {limit}; no truncation applied.")


class DetectionModel:
    def __init__(self, args):
        self.args = args
        self.torch, memory = gpu_context()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, logging as hf_logging
        hf_logging.set_verbosity_error()
        from huggingface_hub import hf_hub_download
        from peft import PeftModel
        d_revision = pin(args, "d", args.d_model, args.d_revision)
        local_adapter = Path(args.d_model) / "adapter_config.json"
        adapter = None
        if Path(args.d_model).is_dir():
            if local_adapter.is_file():
                adapter = read_json(local_adapter)
        else:
            try:
                adapter = read_json(hf_hub_download(args.d_model, "adapter_config.json", revision=d_revision))
            except Exception:
                adapter = None

        if adapter is not None:
            adapter_revision = d_revision
            base_id = getattr(args, "d_base_model", None) or adapter["base_model_name_or_path"]
            base_revision = pin(args, "d_base", base_id, args.base_revision)
        else:
            adapter_revision = None
            base_id = args.d_model
            base_revision = d_revision

        config = AutoConfig.from_pretrained(base_id, revision=base_revision)
        self.model_type = config.model_type
        self.is_standalone = adapter is None
        quantization = getattr(config, "quantization_config", None)
        if quantization:
            quantization = dict(quantization)
            if not quantization.get("load_in_4bit", quantization.get("_load_in_4bit", False)):
                raise ValueError("Expected a 4-bit quantized checkpoint.")
            quantization["bnb_4bit_compute_dtype"] = "float16"
            config.quantization_config = quantization
            bnb_config = None
        elif self.is_standalone:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            raise ValueError("Expected the published prequantized 4-bit D base.")

        mapping = device_map(config, self.torch.cuda.device_count())
        self.tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_revision)
        load_kwargs = dict(
            revision=base_revision,
            config=config,
            torch_dtype=self.torch.float16,
            device_map=mapping,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        if bnb_config is not None:
            load_kwargs["quantization_config"] = bnb_config
        self.model = AutoModelForCausalLM.from_pretrained(base_id, **load_kwargs)
        no_ids = self.tokenizer.encode("No", add_special_tokens=False)
        yes_ids = self.tokenizer.encode("Yes", add_special_tokens=False)
        if len(no_ids) != 1 or len(yes_ids) != 1 or no_ids == yes_ids:
            raise ValueError("No/Yes must be distinct single tokens.")
        head = self.model.get_output_embeddings()
        if head.weight.data_ptr() == self.model.get_input_embeddings().weight.data_ptr():
            raise RuntimeError("Tied embeddings require separate review before head reduction.")
        with self.torch.no_grad():
            indices = self.torch.tensor([no_ids[0], yes_ids[0]], device=head.weight.device)
            head.weight = self.torch.nn.Parameter(head.weight.index_select(0, indices).clone(), requires_grad=False)
            if head.bias is not None:
                head.bias = self.torch.nn.Parameter(head.bias.index_select(0, indices).clone(), requires_grad=False)
            head.out_features = 2
        if adapter is not None:
            self.model = PeftModel.from_pretrained(self.model, args.d_model, revision=adapter_revision,
                                                  is_trainable=False, autocast_adapter_dtype=True)
            self.model.set_adapter("default")
            adapters = [(name, module) for name, module in self.model.named_modules() if hasattr(module, "lora_A") and "default" in module.lora_A]
            if not adapters:
                raise RuntimeError("No loaded LoRA modules found in D.")
            nonzero_b = sum(bool(self.torch.count_nonzero(module.lora_B["default"].weight).item()) for _, module in adapters)
            if not nonzero_b:
                raise RuntimeError("All LoRA B weights are zero; checkpoint updates were not verified.")
        else:
            adapters = []
            nonzero_b = 0
        self.model.requires_grad_(False)
        self.model.eval()
        self.context_limit = config.max_position_embeddings
        self.input_device = self.model.get_input_embeddings().weight.device
        self.system_prompt = (ROOT / "prompts/detect_system_prompt.txt").read_text(encoding="utf-8")
        template_path = args.run_dir / "d_instruction.json"
        if not template_path.exists():
            template_path = ROOT / "data/d_instruction.json"
        if template_path.exists():
            self.instruction = read_json(template_path)["instruction"]
        else:
            from reproduction.evaluation_data import default_d_instruction
            self.instruction = default_d_instruction(ROOT / "data")
        write_json(args.run_dir / "d_model.json", {
                   "adapter": None if adapter is None else args.d_model,
                   "adapter_revision": adapter_revision,
                   "standalone": self.is_standalone,
                   "model_type": self.model_type,
                   "prompt_format": "qwen3_chat_no_thinking" if (self.is_standalone and self.model_type == "qwen3") else "raw_instruction",
                   "base": base_id, "base_revision": base_revision, "adapter_config": adapter,
                   "active_adapters": self.model.active_adapters if adapter is not None else [],
                   "loaded_lora_modules": len(adapters),
                   "nonzero_lora_b_modules": nonzero_b,
                   "first_lora_module": adapters[0][0] if adapters else None,
                   "first_lora_scale": float(adapters[0][1].scaling["default"]) if adapters else None,
                   "device_map": mapping, "gpu_memory_before_load": memory, "packages": package_versions(),
                   "token_order": {"0": "No", "1": "Yes"}, "no_token_id": no_ids[0], "yes_token_id": yes_ids[0],
                   "threshold": args.threshold, "dtype": "float16", "use_cache": False,
                   "training": False, "batch_size": 1,
                   "instruction_sha256": digest(self.instruction.encode("utf-8")),
                   "prompt_style": "qwen3 chat template (enable_thinking=False)" if (self.is_standalone and self.model_type == "qwen3")
                   else "source DataProcessor serialization and replacement; prepared dataset instruction template"})
        save_environment(args)

    def predict(self, code, instruction=None):
        instruction = format_d_instruction(self.instruction if instruction is None else instruction)
        if self.is_standalone and self.model_type == "qwen3":
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"## Instruction:\n{instruction}\n## Input:\n{code}"},
            ]
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
        else:
            prompt = f"{self.system_prompt}\n\n## Instruction:\n{instruction}\n## Input:\n{code}\n## Response:\n"
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        length = inputs["input_ids"].shape[1]
        limit = min(self.args.max_input_tokens, self.context_limit)
        if length > limit:
            raise InputTooLongError(length, limit)
        inputs = {key: value.to(self.input_device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
        if logits.shape != (2,) or not bool(self.torch.isfinite(logits).all().item()):
            raise RuntimeError("D must return two finite No/Yes logits.")
        probability = float(self.torch.softmax(logits, dim=-1)[1].item())
        return {"status": "ok", "probability_vulnerable": probability,
                "predicted_label": int(probability >= self.args.threshold), "token_count": length,
                "logits_no_yes": logits.cpu().tolist(), "prompt_sha256": digest(prompt.encode("utf-8"))}
