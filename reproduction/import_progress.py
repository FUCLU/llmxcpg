"""Import v5 progress without copying multi-GB path diagnostics or changing predictions."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

from reproduction.artifact_io import atomic_bytes, write_json
from reproduction.pipeline import ROOT, digest, read_json
from reproduction.prepare_run import prepare_run


def import_v5(source, destination, code_dir=ROOT):
    source, destination, code_dir = Path(source), Path(destination), Path(code_dir)
    existing = [p for p in destination.rglob("*") if p.is_file() and p.name != "run.lock"] if destination.exists() else []
    if existing:
        raise ValueError("Import needs an empty destination; use a new RUN_LABEL to preserve newer progress")
    context = zipfile.ZipFile(source) if source.is_file() else nullcontext(None)
    with context as archive:
        if archive:
            entries = {p.filename: p.file_size for p in archive.infolist() if not p.is_dir()}
            if len(entries) != len([p for p in archive.infolist() if not p.is_dir()]):
                raise ValueError("Duplicate legacy ZIP members")
        else:
            entries = {p.relative_to(source).as_posix(): p.stat().st_size for p in source.rglob("*")
                       if p.is_file() and not p.is_symlink()}
        for name in entries:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe legacy artifact: {name}")

        def raw(name):
            if entries[name] > 64 * 1024**2:
                raise ValueError(f"Refusing to load legacy large JSON into memory: {name}")
            return archive.read(name) if archive else (source / name).read_bytes()

        def parsed(name):
            return json.loads(raw(name))

        old_suite = parsed("suite_config.json")
        if old_suite.get("release") != "full-test-v5" or old_suite.get("scope") != "full_pipeline_four_test_sets":
            raise ValueError("Use matching-bundle RESUME_FROM for newer releases; IMPORT_V5_FROM accepts a v5 suite only")
        bundle = read_json(code_dir / "bundle_manifest.json")
        immutable = {"models_code_sha256": digest((code_dir / "reproduction/runtime_models.py").read_bytes()),
                     "q_prompt_source_sha256": digest((code_dir / "queries/generate_and_run_queries.py").read_bytes()),
                     "slicing_helpers_sha256": digest(b"".join((code_dir / "queries/Components" / n).read_bytes()
                                                               for n in ("enhancer.py", "c_parser.py"))),
                     "d_prompt_sha256": digest((code_dir / "prompts/detect_system_prompt.txt").read_bytes())}
        identities = {}
        # Verify all model/prompt/source identities before creating destination data.
        for name in old_suite["datasets"]:
            config = parsed(f"{name}/pipeline_config.json")
            manifest = parsed(f"{name}/test_input_manifest.json")
            input_name = f"{name}/data/{name}_raw_test.json"
            if digest(raw(input_name)) != config["input_sha256"] or config["input_sha256"] != manifest["raw_test_sha256"]:
                raise ValueError(f"Legacy input hash mismatch: {name}")
            for key, expected in immutable.items():
                if config[key] != expected:
                    raise ValueError(f"Cannot reuse progress after model/prompt changes: {name}/{key}")
            instruction = parsed(f"{name}/d_instruction.json")["instruction"]
            if digest(instruction.encode("utf-8")) != config["d_instruction_sha256"]:
                raise ValueError(f"Legacy D instruction hash mismatch: {name}")
            if config["q_model"] != "QCRI/LLMxCPG-Q" or config["d_model"] != "QCRI/LLMxCPG-D" or config["d_base_model"] is not None:
                raise ValueError("Import of custom model identities requires matching explicit model configuration")
            identities[name] = config
        skipped_bytes, copied, invalid = 0, 0, []
        for name in old_suite["datasets"]:
            target = destination / name
            info = prepare_run(code_dir, target, name, old_suite["limit"])
            current_input = Path(info["input_path"])
            if digest(current_input.read_bytes()) != identities[name]["input_sha256"]:
                raise ValueError(f"New TEST mapping differs from v5: {name}")
            if info["threshold"] != identities[name]["threshold"]:
                raise ValueError(f"Threshold differs from v5: {name}")
            for member, size in entries.items():
                relative = PurePosixPath(member)
                if relative.parts[0] != name:
                    continue
                leaf = relative.name
                if (leaf in ("pipeline_config.json", "test_input_manifest.json", "run_info.json", "query_validation.json",
                             "window_result.json", "execution_paths.json", "validated_paths.json", "run.lock")
                        or len(relative.parts) > 1 and relative.parts[1] == "data"
                        or relative.suffix in (".tmp", ".zip", ".bin") or size > 64 * 1024**2):
                    skipped_bytes += size
                    continue
                value = raw(member)
                if relative.suffix == ".json":
                    try:
                        data = json.loads(value)
                    except (ValueError, UnicodeError):
                        invalid.append(member)
                        continue
                    if leaf.endswith("_error.json") and "No space left on device" in str(data):
                        continue  # Storage failure is unfinished work, not an exhausted Q attempt.
                atomic_bytes(destination / member, value)
                copied += 1
            write_json(target / "import_v5_origin.json", {"original_config": identities[name],
                       "policy": "reuse exact queries/slices/predictions; rerun Joern only where path cache was omitted",
                       "model_prompt_hashes_verified": True})
        identity = {**old_suite, "release": bundle["release"], "bundle_id": bundle["bundle_id"]}
        write_json(destination / "suite_config.json", identity)
        report = {"source": str(source), "source_bundle_id": old_suite["bundle_id"],
                  "destination_bundle_id": bundle["bundle_id"], "copied_files": copied,
                  "omitted_bytes": skipped_bytes, "invalid_json_omitted": invalid,
                  "prediction_policy": "saved logits, probabilities, slice hashes and supplied labels unchanged",
                  "progress_limit": "only artifacts present in the supplied export/folder can be restored"}
        write_json(destination / "import_v5_report.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--code-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(import_v5(args.source, args.run_dir, args.code_dir), indent=2))


if __name__ == "__main__":
    main()
