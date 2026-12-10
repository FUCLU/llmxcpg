"""Run stages in separate processes so Q and D never occupy VRAM together."""
from __future__ import annotations

import argparse
import ast
import csv
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import zipfile

from reproduction.session import file_digest, resource_snapshot, run_lock
from reproduction.artifact_io import (archive_artifacts, atomic_bytes, output_capacity,
                                     storage_error, write_json)

ROOT = Path(__file__).resolve().parents[1]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def label_number(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip().upper()
    if value in (1, "1", "VULNERABLE", "YES"):
        return 1
    if value in (0, "0", "BENIGN", "SAFE", "NO"):
        return 0
    raise ValueError(f"Unknown ground-truth label: {value!r}")


def load_sources(path, limit=None):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix.lower() in (".c", ".cc", ".cpp", ".cxx"):
        records = [{"file_name": path.name, "code": raw.decode("utf-8-sig")}]
    else:
        records = json.loads(raw)
    if not isinstance(records, list) or not records:
        raise ValueError("Input must be non-empty raw-source JSON or a C/C++ file.")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be positive; omit it to process ALL input records.")
    samples = []
    for index, record in enumerate(records[:limit]):
        code = record.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"Record {index}: missing raw 'code'. Prepared D 'input' slices are not raw source.")
        code_hash = digest(code.encode("utf-8"))
        samples.append({
            "sample_id": f"source-{index:06d}-{code_hash[:12]}", "row_index": index,
            "file_name": record.get("file_name", f"source_{index}.c"), "code": code,
            "code_sha256": code_hash, "true_label": label_number(record.get("label")),
            "cwe": record.get("cwe"), "dataset": record.get("dataset", "unspecified_source_pool"),
            "reference_row_indices": record.get("reference_row_indices"),
            "project": record.get("project"), "url": record.get("url"),
            "label_conflict": bool(record.get("label_conflict", False)),
        })
    return samples, {"input_path": str(path.resolve()), "input_sha256": digest(raw),
                     "total_input_records": len(records), "selected_records": len(samples), "limit": limit}


def parse_queries(text):
    """Accept JSON fences/plain JSON and the Python-literal lists in the Q training data."""
    blocks = re.findall(r"```(?:json|python)?\s*(.*?)```", text, flags=re.S | re.I)
    candidates = list(reversed(blocks)) + [text.strip()]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        # Strip comments only outside quoted strings; keep URLs and Scala // text intact.
        candidate = re.sub(r'''("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|//[^\n]*|/\*[\s\S]*?\*/''',
                           lambda match: match.group(1) or "", candidate)
        objects = []
        try:
            objects.append(json.loads(candidate))
        except (ValueError, TypeError):
            try:
                objects.append(ast.literal_eval(candidate))
            except (ValueError, SyntaxError):
                for match in re.finditer(r"\{", candidate):
                    try:
                        value, _ = decoder.raw_decode(candidate[match.start():])
                        objects.append(value)
                    except ValueError:
                        pass
        for value in objects:
            queries = value.get("queries") if isinstance(value, dict) else None
            if (isinstance(queries, list) and queries
                    and all(isinstance(query, str) and query.strip() for query in queries)
                    and any("reachableByFlows" in query for query in queries)):
                return [query.strip() for query in queries]
    raise ValueError("Q did not produce a valid queries list containing reachableByFlows; raw response saved.")


def joern_script(code_dir, queries, result_path, query_groups=None):
    """Paper listings 2/3: same-line identifiers, then backward reachableByFlows."""
    flow = re.sub(r"^\s*(?:val|var)\s+\w+(?:\s*:[^=]+)?\s*=\s*", "", queries[-1]).rstrip("; \n")
    if re.search(r"\.(?:p|toJson|toJsonPretty)\s*$", flow):
        raise ValueError("Final query formats text instead of returning flow objects.")
    setup = "\n".join(queries[:-1])
    flow_block = f"{{ {setup}\n{flow} }}.toList"
    if query_groups is not None:
        blocks = []
        for group in query_groups:
            final = re.sub(r"^\s*(?:val|var)\s+\w+(?:\s*:[^=]+)?\s*=\s*", "", group[-1]).rstrip("; \n")
            if re.search(r"\.(?:p|toJson|toJsonPretty)\s*$", final):
                raise ValueError("Final query formats text instead of returning flow objects.")
            blocks.append("{ " + "\n".join(group[:-1]) + "\n" + final + " }.toList")
        flow_block = "List(\n" + ",\n".join(blocks) + "\n).flatten"
    return f'''import io.shiftleft.semanticcpg.language.*
import io.shiftleft.codepropertygraph.generated.nodes.CfgNode
import io.joern.dataflowengineoss.language.*
import io.joern.dataflowengineoss.queryengine.EngineContext

@main def exec(): Unit = {{
  implicit val engineContext: EngineContext = EngineContext()
  val cpg = importCode(inputPath = {json.dumps(str(Path(code_dir).resolve()))}, projectName = "llmxcpg")
  run.ossdataflow
  val llmxcpgFlows = {flow_block}
  def describe(node: CfgNode): Map[String, Any] = Map("id" -> node.id, "line_number" -> node.lineNumber.getOrElse(-1), "code" -> node.code)
  val llmxcpgResults = llmxcpgFlows.zipWithIndex.map {{ case (flow, index) =>
    val pathNodes = flow.elements.collect {{ case node: CfgNode => node }}.toList
    val pathLines = pathNodes.flatMap(_.lineNumber).toSet
    val interacters = cpg.identifier.filter(node => node.lineNumber.exists(pathLines.contains)).l
    val seeds = (pathNodes ++ interacters).distinct
    var backwardPathCount = 0L
    val backwardNodes = seeds.iterator.reachableByFlows(cpg.all.collect {{ case node: CfgNode => node }}).flatMap {{ path =>
      backwardPathCount += 1
      path.elements.collect {{ case node: CfgNode => node }}
    }}.toSet.toList
    val sliceNodes = (seeds ++ backwardNodes).distinct
    Map("path_index" -> index, "path" -> pathNodes.map(describe),
        "interacters" -> interacters.map(describe),
        "backward_path_count" -> backwardPathCount, "backward_node_count" -> backwardNodes.size,
        "slice_nodes" -> sliceNodes.map(describe))
  }}
  java.nio.file.Files.writeString(java.nio.file.Paths.get({json.dumps(str(Path(result_path).resolve()))}), llmxcpgResults.iterator.toJsonPretty)
  cpg.close()
}}
'''


def run_joern(command, cwd, log_path, timeout):
    """Keep stdout/stderr and terminate the whole Unix JVM process group on timeout."""
    with Path(log_path).open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            result = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()
            raise TimeoutError(f"Joern exceeded {timeout}s; inspect {log_path}")
    if result:
        raise RuntimeError(f"Joern exited {result}; inspect {log_path}")


def construct_slice(code, analysis):
    """Use real backward-slice lines, plus repository syntax-context boundaries."""
    sys.path.insert(0, str(ROOT / "queries"))
    from Components.enhancer import analyze_c_code, get_context
    lines = code.splitlines()
    selected = {node["line_number"] for node in analysis["slice_nodes"]
                if isinstance(node.get("line_number"), int) and 1 <= node["line_number"] <= len(lines)}
    if not selected:
        raise ValueError("Joern returned a path without usable source line numbers.")
    context = get_context(sorted(selected), analyze_c_code(code))
    selected.update(line for line in context if 1 <= line <= len(lines))
    selected = sorted(selected)
    return "\n".join(lines[line - 1] for line in selected) + "\n", selected


def artifact_dir(run_dir, sample):
    return Path(run_dir) / "samples" / sample["sample_id"]


def record_error(folder, stage, error):
    write_json(folder / f"{stage}_error.json", {"stage": stage, "error": str(error), "traceback": traceback.format_exc()})


def execute_queries(sample, args, queries, target, query_groups=None):
    """Validate with the real compiler and keep its diagnostic log for Q repair."""
    target.mkdir(parents=True, exist_ok=True)
    source = artifact_dir(args.run_dir, sample) / "source"
    output = target / "execution_paths.json"
    script = target / "analysis.sc"
    script.write_text(joern_script(source, queries, output, query_groups), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="llmxcpg-joern-") as workspace:
        try:
            run_joern([str(Path(args.joern).resolve()), f"-J-Xmx{args.joern_heap}", "--script", str(script)],
                      workspace, target / "joern.log", args.joern_timeout)
        except RuntimeError as error:
            log = target / "joern.log"
            if log.exists() and "No space left on device" in log.read_text(encoding="utf-8", errors="replace"):
                raise OSError(errno.ENOSPC, "Joern output filesystem is full", str(target)) from error
            raise
        if not output.is_file():
            raise RuntimeError("Joern did not write execution_paths.json; inspect joern.log.")
        paths = read_json(output)
        if not isinstance(paths, list):
            raise ValueError("Unexpected Joern path output; expected a JSON list.")
        cpg_files = list(Path(workspace).rglob("cpg.bin"))
        graphs = [{"file": str(p.relative_to(workspace)), "bytes": p.stat().st_size, "sha256": file_digest(p)}
                  for p in cpg_files]
        if args.keep_cpg:
            for index, path in enumerate(cpg_files):
                shutil.copy2(path, target / f"cpg-{index}.bin")
        write_json(target / "cpg_metadata.json", {"graphs": graphs, "retained": args.keep_cpg})
    return paths


def generate_stage(samples, args):
    pending = [sample for sample in samples if not (artifact_dir(args.run_dir, sample) / "queries.json").exists()
               and (getattr(args, "retry_q_errors", False)
                    or not (artifact_dir(args.run_dir, sample) / "q_error.json").exists())]
    if not pending:
        return
    from reproduction.runtime_models import QueryModel
    print("Output capacity:", output_capacity(args.run_dir), flush=True)
    model = QueryModel(args)
    for position, sample in enumerate(pending, 1):
        folder = artifact_dir(args.run_dir, sample)
        try:
            chunks = (model.code_chunks(sample["code"]) if hasattr(model, "code_chunks")
                      else [{"code": sample["code"], "start_line": 1, "end_line": len(sample["code"].splitlines())}])
            groups, all_paths, proofs, spans = [], [], [], []
            for chunk_index, chunk in enumerate(chunks):
                feedback, text = None, None
                chunk_folder = folder / "query_attempts" / f"chunk-{chunk_index:03}"
                cached = chunk_folder / "window_result.json"
                if cached.is_file():
                    saved = read_json(cached)
                    path_file = folder / saved["paths_file"]
                    if (saved["window_sha256"] == digest(chunk["code"].encode()) and path_file.is_file()
                            and saved["paths_sha256"] == file_digest(path_file)):
                        groups.append(saved["queries"])
                        all_paths.extend(read_json(path_file))
                        proofs.append(saved["proof"])
                        spans.append({key: chunk[key] for key in ("start_line", "end_line")})
                        continue
                offset = max((int(path.name.split("-")[-1]) for path in chunk_folder.glob("attempt-*")
                              if path.name.split("-")[-1].isdigit()), default=0)
                for attempt in range(1, getattr(args, "query_attempts", 3) + 1):
                    target = chunk_folder / f"attempt-{offset + attempt}"
                    target.mkdir(parents=True, exist_ok=True)
                    try:
                        text, prompt_info = (model.generate(chunk["code"], feedback=feedback, previous_response=text)
                                             if feedback else model.generate(chunk["code"]))
                        (target / "q_response.txt").write_text(text, encoding="utf-8")
                        write_json(target / "q_prompt.json", prompt_info)
                        (folder / "q_response.txt").write_text(text, encoding="utf-8")
                        write_json(folder / "q_prompt.json", prompt_info)
                        if prompt_info.get("truncated"):
                            raise ValueError("Q hit the output token limit; return fewer, shorter queries.")
                        queries = parse_queries(text)
                        paths = execute_queries(sample, args, queries, target)
                    except Exception as error:
                        if storage_error(error):
                            raise
                        log = target / "joern.log"
                        feedback = str(error) + ("\n" + log.read_text(encoding="utf-8", errors="replace") if log.exists() else "")
                        feedback = re.sub(r"\x1b\[[0-9;]*m", "", feedback)
                        write_json(target / "validation_error.json", {"error": feedback})
                        if attempt == getattr(args, "query_attempts", 3):
                            raise ValueError(f"Q query validation failed for chunk {chunk_index + 1} after {attempt} attempts: {error}") from error
                        print(f"[Q] {sample['file_name']} (chunk {chunk_index + 1}): sửa query lần {attempt + 1}", flush=True)
                    else:
                        groups.append(queries)
                        all_paths.extend(paths)
                        proof = {"folder": str(target.relative_to(folder)), "paths_sha256": file_digest(target / "execution_paths.json")}
                        proofs.append(proof)
                        write_json(cached, {"window_sha256": digest(chunk["code"].encode()), "queries": queries,
                                   "paths_file": str((target / "execution_paths.json").relative_to(folder)),
                                   "paths_sha256": proof["paths_sha256"], "proof": proof})
                        spans.append({key: chunk[key] for key in ("start_line", "end_line")})
                        break
            payload = {"queries": groups[0], "query_groups": groups, "source_windows": spans}
            # Cache only compiler-verified paths so the Joern stage need not repeat the work.
            unique = {}
            for path in all_paths:
                signature = tuple((node.get("line_number"), node.get("code"), node.get("id")) for node in path["path"])
                unique.setdefault(signature, path)
            paths = [dict(path, path_index=index) for index, path in enumerate(unique.values())]
            write_json(folder / "execution_paths.json", paths)
            write_json(folder / "query_validation.json", {"code_sha256": sample["code_sha256"],
                       "queries_sha256": digest(json.dumps(payload, sort_keys=True).encode()), "attempts": proofs,
                       "paths_file": "execution_paths.json", "storage_format": "compact_slice_nodes_v2",
                       "paths_sha256": file_digest(folder / "execution_paths.json")})
            write_json(folder / "queries.json", payload)
            # The canonical paths and success marker now exist; attempt copies are redundant.
            for proof in proofs:
                attempt_path = folder / proof["folder"] / "execution_paths.json"
                write_json(attempt_path.with_name("paths_summary.json"), {"sha256": proof["paths_sha256"],
                           "canonical_paths": "execution_paths.json", "consolidated": True})
                attempt_path.unlink(missing_ok=True)
            print(f"[Q {position}/{len(pending)}] {sample['file_name']}: ok", flush=True)
        except Exception as error:
            if storage_error(error):
                raise
            record_error(folder, "q", error)
            print(f"[Q {position}/{len(pending)}] {sample['file_name']}: ERROR ({error})", flush=True)
        export_stage(samples, args, quiet=True)


def joern_stage(samples, args):
    executable = Path(args.joern).resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"Joern executable not found: {executable}")
    for position, sample in enumerate(samples, 1):
        folder = artifact_dir(args.run_dir, sample)
        if (folder / "slices.json").exists() or not (folder / "queries.json").exists():
            continue
        try:
            payload = read_json(folder / "queries.json")
            queries = payload["queries"]
            paths_file = folder / "execution_paths.json"
            validation = folder / "query_validation.json"
            if validation.exists():
                proof = read_json(validation)
                cached_paths = folder / proof.get("paths_file", "validated_paths.json")
                if (proof["code_sha256"] != sample["code_sha256"]
                        or proof["queries_sha256"] != digest(json.dumps(payload, sort_keys=True).encode())
                        or proof["paths_sha256"] != file_digest(cached_paths)):
                    raise ValueError("Validated query/path cache does not match this source.")
                paths = read_json(cached_paths)
                graphs = []
                for item in proof["attempts"]:
                    target = folder / item["folder"]
                    graphs.extend(read_json(target / "cpg_metadata.json")["graphs"])
                write_json(folder / "cpg_metadata.json", {"graphs": graphs, "retained": args.keep_cpg})
            else:
                paths = execute_queries(sample, args, queries, folder, payload.get("query_groups"))
            slices = []
            for analysis in paths:
                code, line_numbers = construct_slice(sample["code"], analysis)
                index = analysis["path_index"]
                slice_id = f"{sample['sample_id']}:path-{index}"
                (folder / f"slice-{index}.c").write_text(code, encoding="utf-8")
                slices.append({"sample_id": slice_id, "source_id": sample["sample_id"], "path_index": index,
                               "input": code, "context_lines": line_numbers, "input_sha256": digest(code.encode("utf-8")),
                               "true_label": sample["true_label"]})
            write_json(folder / "slices.json", {"status": "sliced" if slices else "no_paths", "slices": slices})
            slice_msg = f"{len(slices)} slice" if slices else "no_paths"
            print(f"[Joern {position}/{len(samples)}] {sample['file_name']}: {slice_msg}", flush=True)
        except Exception as error:
            if storage_error(error):
                raise
            record_error(folder, "joern", error)
            print(f"[Joern {position}/{len(samples)}] {sample['file_name']}: ERROR ({error})", flush=True)
        export_stage(samples, args, quiet=True)


def detect_stage(samples, args):
    pending = [sample for sample in samples if (artifact_dir(args.run_dir, sample) / "slices.json").exists()
               and read_json(artifact_dir(args.run_dir, sample) / "slices.json")["slices"]
               and not (artifact_dir(args.run_dir, sample) / "classification.json").exists()]
    if not pending:
        return
    from reproduction.runtime_models import DetectionModel
    model = None
    for position, sample in enumerate(pending, 1):
        folder = artifact_dir(args.run_dir, sample)
        try:
            predictions = []
            for record in read_json(folder / "slices.json")["slices"]:
                path = folder / f"prediction-{record['path_index']}.json"
                expected = {key: record[key] for key in ("sample_id", "source_id", "true_label", "input_sha256", "path_index")}
                if path.exists():
                    result = read_json(path)
                    if any(result.get(key) != value for key, value in expected.items()) or result.get("status") != "ok":
                        raise ValueError(f"Saved path prediction does not match this slice: {path}")
                    probability = result.get("probability_vulnerable")
                    if (not isinstance(probability, (int, float)) or not math.isfinite(probability)
                            or not 0 <= probability <= 1 or result.get("predicted_label") != int(probability >= args.threshold)):
                        raise ValueError(f"Saved path prediction has an invalid probability/decision: {path}")
                else:
                    if model is None:
                        model = DetectionModel(args)
                    result = model.predict(record["input"])
                    result.update(expected)
                    write_json(path, result)
                predictions.append(result)
            write_json(folder / "classification.json", {"status": "ok", "slices": predictions})
            max_prob = max(p["probability_vulnerable"] for p in predictions)
            verdict = "Yes" if max_prob >= args.threshold else "No"
            print(f"[D {position}/{len(pending)}] {sample['file_name']}: {verdict} (p={max_prob:.3f}, {len(predictions)} slice)", flush=True)
        except Exception as error:
            if storage_error(error):
                raise
            record_error(folder, "d", error)
            print(f"[D {position}/{len(pending)}] {sample['file_name']}: ERROR ({error})", flush=True)
        export_stage(samples, args, quiet=True)


def _confusion_metrics(good):
    counts = {key: 0 for key in ("tp", "fp", "fn", "tn")}
    for row in good:
        key = ("tp" if row["true_label"] else "fp") if row["predicted_label"] else ("fn" if row["true_label"] else "tn")
        counts[key] += 1
    tp, fp, fn, tn = (counts[key] for key in ("tp", "fp", "fn", "tn"))
    return {
        "confusion_matrix": counts,
        "accuracy": (tp + tn) / len(good) if good else None,
        "precision": (tp / (tp + fp) if tp + fp else 0.0) if good else None,
        "recall": (tp / (tp + fn) if tp + fn else 0.0) if good else None,
        "f1": (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0) if good else None,
        "fpr": (fp / (fp + tn) if fp + tn else None) if good else None,
    }


def summarize_slices(slice_rows):
    good = [row for row in slice_rows if row.get("status") == "ok" and row.get("true_label") is not None]
    return {
        "successful_labeled_slices": len(good),
        **_confusion_metrics(good),
        "metrics_denominator": "successfully classified labeled slices only; no_paths/errors are excluded",
        "source_aggregation": "none (per-slice evaluation)",
    }


def summarize(rows):
    good = [row for row in rows if row["status"] == "ok" and row["true_label"] is not None]
    return {"planned_source_samples": len(rows), "successful_labeled_sources": len(good),
            "status_counts": {status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})},
            **_confusion_metrics(good),
            "metrics_denominator": "successfully classified labeled source programs only; no_paths/errors are excluded",
            "source_aggregation": "max probability over all extracted slices; declared runner choice"}


def export_stage(samples, args, *, quiet=False):
    rows, slice_rows = [], []
    for sample in samples:
        folder = artifact_dir(args.run_dir, sample)
        row = {key: sample[key] for key in ("sample_id", "row_index", "file_name", "true_label", "code_sha256",
                                          "cwe", "project", "url", "label_conflict")}
        row.update(status="not_attempted", predicted_label=None, probability_vulnerable=None, error=None)
        if (folder / "classification.json").exists():
            values = read_json(folder / "classification.json")["slices"]
            for value in values:
                value.setdefault("label_conflict", sample["label_conflict"])
            slice_rows.extend(values)
            probability = max(value["probability_vulnerable"] for value in values)
            row.update(status="ok", predicted_label=int(probability >= args.threshold), probability_vulnerable=probability)
        elif (folder / "slices.json").exists():
            saved_slices = read_json(folder / "slices.json")
            row["status"] = saved_slices["status"]
            for record in saved_slices["slices"]:
                prediction = folder / f"prediction-{record['path_index']}.json"
                if prediction.is_file():
                    result = read_json(prediction)
                    if result.get("status") == "ok" and result.get("input_sha256") == record["input_sha256"]:
                        result.setdefault("label_conflict", sample["label_conflict"])
                        slice_rows.append(result)
        elif (folder / "queries.json").exists():
            row["status"] = "queries_ready"
        elif (folder / "query_attempts").is_dir():
            row["status"] = "q_partial"
        for stage in ("q", "joern", "d"):
            error_path = folder / f"{stage}_error.json"
            recovered = {"q": folder / "queries.json", "joern": folder / "slices.json", "d": folder / "classification.json"}[stage].exists()
            if error_path.exists() and not recovered:
                row.update(status=f"{stage}_error", error=read_json(error_path)["error"])
        row["true_class"] = None if row["true_label"] is None else ("Yes" if row["true_label"] else "No")
        row["predicted_class"] = None if row["predicted_label"] is None else ("Yes" if row["predicted_label"] else "No")
        rows.append(row)
    metrics = {**summarize(rows), **summarize_slices(slice_rows)}
    metrics.update(scope="full_pipeline", threshold=args.threshold,
                   training=False,
                   all_sources_classified=all(row["status"] == "ok" for row in rows))
    metrics["label_conflict_sources"] = sum(row["label_conflict"] for row in rows)
    metrics["conflict_free_metrics"] = {
        **summarize([row for row in rows if not row["label_conflict"]]),
        **summarize_slices([s for s in slice_rows if not s.get("label_conflict")]),
    }
    metrics["cwe_role"] = "reference metadata only; D predicts binary Yes/No, not CWE"
    metrics["classified_source_samples"] = sum(row["status"] == "ok" for row in rows)
    metrics["classified_coverage"] = metrics["classified_source_samples"] / len(samples)
    metrics["attempted_source_samples"] = sum(row["status"] != "not_attempted" for row in rows)
    metrics["all_sources_attempted"] = metrics["attempted_source_samples"] == len(samples)
    metrics["processing_completed"] = all(row["status"] in ("ok", "no_paths", "q_error", "joern_error", "d_error") for row in rows)
    metrics["unclassified_source_samples"] = len(samples) - metrics["classified_source_samples"]
    test_manifest_path = args.run_dir / "test_input_manifest.json"
    test_manifest = read_json(test_manifest_path) if test_manifest_path.is_file() else None
    data_type = (test_manifest or {}).get("data_type", "original")
    stages = {}
    for stage, name in (("q", "queries.json"), ("joern", "slices.json"), ("d", "classification.json")):
        complete = sum((artifact_dir(args.run_dir, sample) / name).is_file() for sample in samples)
        errors = sum((artifact_dir(args.run_dir, sample) / f"{stage}_error.json").is_file()
                     and not (artifact_dir(args.run_dir, sample) / name).is_file() for sample in samples)
        entry = {"completed_sources": complete, "error_sources": errors, "total_sources": len(samples)}
        if data_type == "slice" and stage == "q":
            entry["skipped"] = True
        if data_type == "slice" and stage == "joern":
            entry["pre_sliced"] = True
        stages[stage] = entry
    metrics["data_type"] = data_type
    metrics["pipeline_stages"] = stages
    if data_type == "slice":
        metrics["full_pipeline_completed"] = (
            metrics["all_sources_classified"]
            and stages["d"]["completed_sources"] == len(samples)
        )
    else:
        metrics["full_pipeline_completed"] = (
            metrics["all_sources_classified"]
            and all(stage["completed_sources"] == len(samples) for stage in stages.values())
        )
    metrics["generated_slices"] = sum(len(read_json(artifact_dir(args.run_dir, sample) / "slices.json")["slices"])
                                      for sample in samples if (artifact_dir(args.run_dir, sample) / "slices.json").is_file())
    metrics["classified_slices"] = len(slice_rows)
    if test_manifest is not None:
        metrics.update(data_split="test", test_dataset=test_manifest["dataset"],
                       prepared_test_records=test_manifest["prepared_test_records"],
                       mapped_test_source_programs=test_manifest["mapped_test_source_programs"],
                       evaluation_unit="slice")
    else:
        metrics["evaluation_unit"] = "slice"
    write_json(args.run_dir / "metrics.json", metrics)
    write_json(args.run_dir / "slice_predictions.json", slice_rows)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(args.run_dir / "predictions.csv", stream.getvalue().encode("utf-8"))
    if quiet:
        return metrics
    archive = Path(str(args.run_dir) + "_export.zip")
    archive_artifacts(args.run_dir, archive)
    summary_path = Path(str(args.run_dir) + "_summary.zip")
    temporary = summary_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as summary:
        for name in ("metrics.json", "predictions.csv", "pipeline_config.json", "q_model.json", "d_model.json",
                     "q_revision.json", "d_revision.json", "d_base_revision.json", "requirements-freeze.txt", "pipeline_error.json",
                     "test_input_manifest.json", "run_info.json", "d_instruction.json", "pipeline_status.json"):
            if (args.run_dir / name).is_file():
                summary.write(args.run_dir / name, name)
    temporary.replace(summary_path)
    if not quiet:
        print(json.dumps(metrics, indent=2), flush=True)
        print("Download output:", archive, flush=True)
        print("Download summary:", summary_path, flush=True)
    return metrics


def _main(argv=None, *, lock_fd=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw code JSON (code/label), or a .c/.cpp file")
    parser.add_argument("--run-dir", type=Path, required=True, help="Reuse this directory to resume the same configuration")
    parser.add_argument("--stage", choices=("all", "q", "joern", "d", "status", "export"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="Omit for ALL source records; no hidden [:50] or five-record limit")
    parser.add_argument("--threshold", type=float, required=True, help="Prespecified D threshold, e.g. 0.594 for PrimeVul")
    parser.add_argument("--joern", default="/tmp/llmxcpg_joern/joern-cli/joern")
    parser.add_argument("--joern-timeout", type=int, default=600)
    parser.add_argument("--joern-heap", default="4G")
    parser.add_argument("--keep-cpg", action="store_true")
    parser.add_argument("--q-model", default="QCRI/LLMxCPG-Q")
    parser.add_argument("--q-revision", default="main")
    parser.add_argument("--d-model", default="QCRI/LLMxCPG-D")
    parser.add_argument("--d-revision", default="main")
    parser.add_argument("--d-base-model", default=None)
    parser.add_argument("--base-revision", default="main")
    parser.add_argument("--max-input-tokens", type=int, default=8128)
    parser.add_argument("--q-max-new-tokens", type=int, default=2048)
    parser.add_argument("--query-attempts", type=int, default=3, help="Q attempts per source window, using real Joern diagnostics")
    parser.add_argument("--retry-q-errors", action="store_true", help="Explicitly retry exhausted Q errors; default resumes unfinished work only")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0,1]")
    if not 1 <= args.query_attempts <= 5:
        parser.error("query-attempts must be in [1,5]")
    args.run_dir = args.run_dir.resolve()
    samples, input_info = load_sources(args.input, args.limit)
    configuration = {**input_info, **{key: value for key, value in vars(args).items() if key not in ("stage", "input", "run_dir", "retry_q_errors")},
                     "scope": "full_pipeline", "pipeline_sha256": digest(Path(__file__).read_bytes()),
                     "models_code_sha256": digest((ROOT / "reproduction/runtime_models.py").read_bytes()),
                     "q_prompt_source_sha256": digest((ROOT / "queries/generate_and_run_queries.py").read_bytes()),
                     "slicing_helpers_sha256": digest(b"".join((ROOT / "queries/Components" / name).read_bytes() for name in ("enhancer.py", "c_parser.py"))),
                     "d_prompt_sha256": digest((ROOT / "prompts/detect_system_prompt.txt").read_bytes())}
    template_path = args.run_dir / "d_instruction.json"
    if not template_path.exists():
        template_path = ROOT / "data/d_instruction.json"
    if template_path.exists():
        instruction = read_json(template_path)["instruction"]
    else:
        from reproduction.evaluation_data import default_d_instruction
        instruction = default_d_instruction(ROOT / "data")
    configuration["d_instruction_sha256"] = digest(instruction.encode("utf-8"))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    test_manifest_path = args.run_dir / "test_input_manifest.json"
    data_type = "original"
    if test_manifest_path.is_file():
        test_manifest = read_json(test_manifest_path)
        if test_manifest["scope"] != "full_pipeline_test_only" or test_manifest["raw_test_sha256"] != input_info["input_sha256"]:
            raise ValueError("Test manifest does not match this original-source input; refusing mixed evaluation data.")
        data_type = test_manifest.get("data_type", "original")
        configuration["data_type"] = data_type
        configuration["data_split"] = "test"
        configuration["test_input_manifest_sha256"] = digest(test_manifest_path.read_bytes())
    config_path = args.run_dir / "pipeline_config.json"
    if config_path.exists() and read_json(config_path) != configuration:
        raise ValueError("Run directory belongs to a different input/configuration/code version. Use a new --run-dir.")
    write_json(config_path, configuration)
    for sample in samples:
        folder = artifact_dir(args.run_dir, sample)
        (folder / "source").mkdir(parents=True, exist_ok=True)
        suffix = Path(sample["file_name"]).suffix.lower()
        suffix = suffix if suffix in (".c", ".cc", ".cpp", ".cxx") else ".c"
        atomic_bytes(folder / "source" / ("input" + suffix), sample["code"].encode("utf-8"))
        write_json(folder / "source_metadata.json", {key: value for key, value in sample.items() if key != "code"})
    if data_type == "slice" and args.stage in ("q", "joern"):
        raise ValueError("Data cắt (data_slice) chỉ chạy từ Stage 3 (d) trở về sau; không hỗ trợ --stage q hoặc --stage joern.")
    if args.stage == "all":
        original = list(argv if argv is not None else sys.argv[1:])
        if "--stage" in original:
            index = original.index("--stage")
            del original[index:index + 2]
        failure = None
        state = {"scope": "full_pipeline", "data_type": data_type, "training": False, "stages": {}}
        stage_order = ("d",) if data_type == "slice" else ("q", "joern", "d")
        try:
            for stage in stage_order:
                print(f"[Stage {stage.upper()}]", flush=True)
                state["current_stage"] = stage
                state["stages"][stage] = {"status": "running"}
                write_json(args.run_dir / "pipeline_status.json", state)
                write_json(args.run_dir / "resources" / f"{stage}_before.json", resource_snapshot())
                try:
                    options = {"pass_fds": (lock_fd,)} if os.name != "nt" and lock_fd is not None else {}
                    subprocess.run([sys.executable, "-m", "reproduction.pipeline", *original, "--stage", stage], cwd=ROOT, check=True, **options)
                except Exception as error:
                    state["stages"][stage] = {"status": "failed", "error": str(error)}
                    failure = error
                    write_json(args.run_dir / f"{stage}_worker_error.json",
                               {"error": str(error), "traceback": traceback.format_exc()})
                    # Continue downstream on already saved artifacts after a failed Q worker.
                    # A full output filesystem is global and cannot be recovered by loading D.
                    output_capacity(args.run_dir)
                    print(f"Stage {stage} worker failed; continuing with saved artifacts.", flush=True)
                else:
                    state["stages"][stage] = {"status": "worker_exited"}
                finally:
                    write_json(args.run_dir / "pipeline_status.json", state)
                    write_json(args.run_dir / "resources" / f"{stage}_after.json", resource_snapshot())
                    export_stage(samples, args, quiet=True)
        except Exception as error:
            failure = error
            write_json(args.run_dir / "pipeline_error.json", {"error": str(error), "traceback": traceback.format_exc()})
        finally:
            state["current_stage"] = None
            write_json(args.run_dir / "pipeline_status.json", state)
            metrics = export_stage(samples, args)
        if failure or not metrics["full_pipeline_completed"]:
            return 2
        return 0
    if args.stage == "status":
        export_stage(samples, args, quiet=True)
    else:
        {"q": generate_stage, "joern": joern_stage, "d": detect_stage, "export": export_stage}[args.stage](samples, args)
    return 0


def main(argv=None):
    # Stage workers inherit the orchestrator's lifetime; only the orchestrator/export
    # locks the run, so a surviving worker chain cannot be launched twice after a restart.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--run-dir", type=Path)
    probe.add_argument("--stage", default="all")
    args, _ = probe.parse_known_args(argv)
    if args.run_dir is not None and args.stage in ("all", "export"):
        with run_lock(args.run_dir) as lock_fd:
            return _main(argv, lock_fd=lock_fd)
    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
