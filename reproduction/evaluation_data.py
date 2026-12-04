"""Canonical prepared test sets and their separately tracked original-source requirements."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path


TEST_DATASETS = {
    "primevul": {"file": "primevul_test.json", "legacy_file": "primevul_avengers_test_instruction.json", "threshold": 0.594},
    "formai": {"file": "formai_test.json", "legacy_file": "formai_avengers_test_instruction.json", "threshold": 0.547},
    "sven": {"file": "sven_test.json", "legacy_file": "sven_avengers_test_instruction.json", "threshold": 0.334},
    "reposvul": {"file": "reposvul_test.json", "legacy_file": "reposvul_avengers_test_100_instruction.json", "threshold": 0.193},
    "pkco": {"file": "pkco_test.json", "legacy_file": "realworld_avengers_concise_test.json", "threshold": 0.32},
}


def inventory(data_dir):
    result = {"scope": "test_only", "datasets": {}}
    for name, spec in TEST_DATASETS.items():
        raw = (Path(data_dir) / spec["file"]).read_bytes()
        rows = json.loads(raw)
        source_labels = defaultdict(set)
        embedded_count = 0
        for row in rows:
            code = row.get("code")
            if isinstance(code, str) and code.strip():
                embedded_count += 1
                source_labels[hashlib.sha256(code.encode("utf-8")).hexdigest()].add(row.get("output", row.get("gold")))
        filenames = {row["file_name"] for row in rows if isinstance(row.get("file_name"), str) and row["file_name"].strip()}
        result["datasets"][name] = {
            **spec, "sha256": hashlib.sha256(raw).hexdigest(), "prepared_test_records": len(rows),
            "unique_named_sources": len(filenames), "records_missing_source_name": sum(not row.get("file_name") for row in rows),
            "records_with_embedded_code": embedded_count,
            "embedded_code_hashes_with_conflicting_labels": sum(len(values) > 1 for values in source_labels.values()),
            "input_role": "prepared_D_slice", "full_pipeline_source": "original test code required; no source-pool fallback",
        }
    return result
