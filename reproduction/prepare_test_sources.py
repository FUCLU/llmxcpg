"""Join prepared test records to original C/C++ files from a user-supplied source ZIP."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
import re
import zipfile

from reproduction.pipeline import digest, label_number, read_json, write_json


def reference_code_lines(record):
    """Remove presentation wrappers, retaining every nonblank reference code line."""
    text = record["input"]
    if text.startswith("### Source Code:"):
        text = text.split("\n", 1)[1]
        text = re.sub(r"^```(?:c|cpp)?(?=\n)", "", text)
        text = text.removeprefix("```").removesuffix("```")
    return [line.strip() for line in text.splitlines() if line.strip()]


def reference_metadata(rows):
    cwes = sorted({str(row["cwe"]) for _, row in rows if row.get("cwe") not in (None, "", "N/A")})
    return {"cwe": ";".join(cwes) or None,
            "project": rows[0][1].get("project"), "url": rows[0][1].get("url")}


def prepare_embedded(reference, dataset="reposvul"):
    """Use original code carried by each record, preserving conflicting supplied labels."""
    output = []
    for index, record in enumerate(reference):
        original = record.get("code")
        name = record.get("file_name")
        if not isinstance(original, str) or not original.strip() or not name:
            raise ValueError(f"Test record {index} requires embedded original code and a filename.")
        # These are dataset presentation headings, not C statements. Keep line numbers.
        code = re.sub(r"(?m)^(File number \d+:)[ \t]*$", r"// \1", original)
        label = label_number(record.get("output", record.get("gold")))
        if label is None:
            raise ValueError(f"Missing ground-truth test label for source {name}")
        if any(line not in original for line in reference_code_lines(record)):
            raise ValueError(f"Prepared slice {index} does not match its embedded original code.")
        output.append({"file_name": name, "code": code, "label": label,
                       "dataset": f"{dataset}_test_source_programs", "split": "test",
                       "reference_row_indices": [index], "source_location": f"{dataset}_test.json[{index}].code",
                       "source_sha256": digest(code.encode()), "embedded_original_sha256": digest(original.encode()),
                       "source_normalization": "comment File number headings; preserve all code and line numbers",
                       **reference_metadata([(index, record)])})
    labels = defaultdict(set)
    for row in output:
        labels[row["source_sha256"]].add(row["label"])
    for row in output:
        row["label_conflict"] = len(labels[row["source_sha256"]]) > 1
    return output


def prepare(reference, source_zip, dataset="primevul"):
    groups = defaultdict(list)
    for index, record in enumerate(reference):
        filename = record.get("file_name")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Test record {index} has no source filename. An explicit record-to-source mapping is required.")
        name = filename.replace("\\", "/").split("/")[-1]
        groups[name].append((index, record))
    output = []
    source_path = Path(source_zip)
    if not source_path.exists():
        raise FileNotFoundError(f"Original test source is missing: {source_path}")
    with (zipfile.ZipFile(source_path) if source_path.is_file() else nullcontext(None)) as archive:
        members = defaultdict(list)
        if archive is not None:
            for info in archive.infolist():
                if not info.is_dir() and PurePosixPath(info.filename).name in groups:
                    members[PurePosixPath(info.filename).name].append(info)
        else:
            for path in source_path.rglob("*"):
                if path.is_file() and path.name in groups:
                    members[path.name].append(path)
        def read_member(member):
            return archive.read(member) if archive is not None else member.read_bytes()
        for name, rows in groups.items():
            matches = members[name]
            if not matches:
                raise ValueError(f"Missing original source file: {name}. Prepared slice text cannot replace raw code.")
            variants = {digest(read_member(info)): info for info in matches}
            if len(variants) != 1:
                raise ValueError(f"Ambiguous source filename with different content: {name}")
            labels = {label_number(record.get("output", record.get("gold"))) for _, record in rows}
            if None in labels:
                raise ValueError(f"Missing ground-truth test label for source {name}")
            if len(labels) != 1:
                raise ValueError(f"Conflicting labels for source {name}; resolve source/slice units before evaluating.")
            info = next(iter(variants.values()))
            original = read_member(info)
            output.append({"file_name": name, "code": original.decode("utf-8-sig"),
                           "label": next(iter(labels)), "dataset": f"{dataset}_test_source_programs", "split": "test",
                           "reference_row_indices": [index for index, _ in rows],
                           "source_location": info.filename if archive is not None else str(info),
                           "source_sha256": digest(original), **reference_metadata(rows)})
    code_labels = defaultdict(set)
    for row in output:
        code_labels[digest(row["code"].encode("utf-8"))].add(row["label"])
    if any(len(labels) > 1 for labels in code_labels.values()):
        raise ValueError("Identical raw code has conflicting test labels. Resolve source/slice evaluation units; no labels were changed.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, required=True, help="Original-source ZIP or an extracted source directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", required=True, help="Test dataset identity, e.g. primevul")
    args = parser.parse_args()
    reference = read_json(args.reference)
    output = prepare(reference, args.source_zip, dataset=args.dataset)
    write_json(args.output, output)
    print(f"Mapped {len(reference)} prepared records to {len(output)} distinct raw source programs.")
    print("Output:", args.output)
    print("Evaluation unit is source program; it is not automatically the paper's per-slice test protocol.")


if __name__ == "__main__":
    main()
