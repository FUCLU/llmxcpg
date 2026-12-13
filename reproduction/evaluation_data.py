"""Canonical data-folder discovery (data_original vs data_slice) and stage policy."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_TYPES = ("original", "slice")
DATA_TYPE_DIRS = {
    "original": "data_original",
    "slice": "data_slice",
}
DATA_TYPE_LABELS = {
    "original": "Data gốc (full source: Q → Joern → D → Export)",
    "slice": "Data cắt (pre-sliced: chỉ Stage 3 D → Export)",
}
ALLOWED_STAGES_BY_DATA_TYPE = {
    "original": ("q", "joern", "d"),
    "slice": ("d",),
}
DEFAULT_STAGES_BY_DATA_TYPE = {
    "original": ["q", "joern", "d"],
    "slice": ["d"],
}

THRESHOLDS = {
    "primevul": 0.762,
    "formai": 0.547,
    "sven": 0.080,
    "reposvul": 0.500,
    "pkco25": 0.32,
    "pkco": 0.32,
}

KNOWN_DATASET_ORDER = ("primevul", "sven", "formai", "reposvul", "pkco25", "pkco")

DEFAULT_D_INSTRUCTION = (
    "You are a security code vulnerability analyzer. Your task is to carefully analyze the provided code snippet. "
    "Note that the provided code snippet might not be complete, but it has all the important context.\n"
    "Your output must be EXACTLY ONE WORD:\n\n"
    "If you detect any potential security vulnerability in the specified code segment, return: VULNERABLE\n"
    "If the code segment appears to be secure and free from obvious vulnerabilities, return: BENIGN\n\n"
    "IMPORTANT GUIDELINES:\n\n"
    "Consider common vulnerability types such as:\n\n"
    "- Buffer overflows\n"
    "- Improper input validation\n"
    "- Integer Overflow\n"
    "- Memory corruption potential\n"
    "- Double free\n"
    "- Use after free\n\n"
    "Your response must be either 'VULNERABLE' or 'BENIGN' - no additional explanation\n\n"
    "Output format:\n"
    "One word: VULNERABLE or BENIGN"
)

TEST_DATASETS = {
    "primevul": {"file": "primevul_test.json", "legacy_file": "primevul_avengers_test_instruction.json", "threshold": 0.762},
    "formai": {"file": "formai_test.json", "legacy_file": "formai_avengers_test_instruction.json", "threshold": 0.547},
    "sven": {"file": "sven_test.json", "legacy_file": "sven_avengers_test_instruction.json", "threshold": 0.080},
    "reposvul": {"file": "reposvul_test.json", "legacy_file": "reposvul_avengers_test_100_instruction.json", "threshold": 0.500},
    "pkco25": {"file": "pkco25_test.json", "legacy_file": "pkco_test.json", "threshold": 0.32},
    "pkco": {"file": "pkco_test.json", "legacy_file": "realworld_avengers_concise_test.json", "threshold": 0.32},
}


def _dataset_key_from_file(path: Path, rows: list[dict]) -> str:
    stem = path.stem.lower()
    for name in KNOWN_DATASET_ORDER:
        if stem == name or stem.startswith(name + "_"):
            return name
    if rows and isinstance(rows[0], dict) and isinstance(rows[0].get("dataset"), str) and rows[0]["dataset"].strip():
        return rows[0]["dataset"].strip().lower()
    return stem.split("_", 1)[0]


def _order_dataset_keys(keys: set[str] | list[str]) -> list[str]:
    ordered = [name for name in KNOWN_DATASET_ORDER if name in keys]
    for name in sorted(keys):
        if name not in ordered:
            ordered.append(name)
    return ordered


def discover_data_catalog(data_root: Path | None = None) -> dict:
    """Scan data/data_original and data/data_slice and return available datasets and metadata."""
    base = Path(data_root) if data_root is not None else (ROOT / "data")
    catalog: dict[str, dict] = {}
    for data_type, folder_name in DATA_TYPE_DIRS.items():
        folder = base / folder_name
        datasets: dict[str, dict] = {}
        if folder.is_dir():
            for json_path in sorted(folder.glob("*.json")):
                try:
                    raw = json_path.read_bytes()
                    rows = json.loads(raw.decode("utf-8-sig"))
                except (OSError, ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(rows, list) or not rows:
                    continue
                ds_key = _dataset_key_from_file(json_path, rows)
                unique_files = {
                    str(r.get("file_name")).strip() if isinstance(r.get("file_name"), str) and r.get("file_name").strip() else f"row_{idx}"
                    for idx, r in enumerate(rows)
                    if isinstance(r, dict)
                }
                datasets[ds_key] = {
                    "dataset": ds_key,
                    "data_type": data_type,
                    "folder": folder_name,
                    "file_name": json_path.name,
                    "rel_path": f"data/{folder_name}/{json_path.name}",
                    "path": str(json_path.resolve()),
                    "records": len(rows),
                    "unique_sources": len(unique_files),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "threshold": THRESHOLDS.get(ds_key, 0.5),
                    "has_instruction": any(isinstance(r.get("instruction"), str) and r["instruction"].strip() for r in rows if isinstance(r, dict)),
                }
        ordered = _order_dataset_keys(datasets.keys())
        catalog[data_type] = {
            "data_type": data_type,
            "folder": folder_name,
            "folder_path": str(folder.resolve()),
            "exists": folder.is_dir() and bool(datasets),
            "label": DATA_TYPE_LABELS[data_type],
            "allowed_stages": list(ALLOWED_STAGES_BY_DATA_TYPE[data_type]),
            "default_stages": list(DEFAULT_STAGES_BY_DATA_TYPE[data_type]),
            "dataset_order": ordered,
            "datasets": {name: datasets[name] for name in ordered},
            "total_records": sum(datasets[name]["records"] for name in ordered),
            "total_unique_sources": sum(datasets[name]["unique_sources"] for name in ordered),
        }
    return catalog


def available_data_types(data_root: Path | None = None) -> list[str]:
    catalog = discover_data_catalog(data_root)
    return [dt for dt in DATA_TYPES if catalog[dt]["exists"]]


def available_datasets(data_type: str | None = None, data_root: Path | None = None) -> list[str]:
    catalog = discover_data_catalog(data_root)
    if data_type is not None:
        if data_type not in catalog:
            raise ValueError(f"data_type phải là một trong {DATA_TYPES}.")
        return list(catalog[data_type]["dataset_order"])
    merged: set[str] = set()
    for entry in catalog.values():
        merged.update(entry["dataset_order"])
    return _order_dataset_keys(merged)


def validate_data_selection(data_type: str, datasets: list[str] | None = None,
                          stages: list[str] | None = None, data_root: Path | None = None) -> dict:
    """Validate that datasets exist in the chosen data folder and stages match that data type."""
    if data_type not in DATA_TYPES:
        raise ValueError(f"data_type không hợp lệ: '{data_type}'. Chọn trong {DATA_TYPES}.")
    catalog = discover_data_catalog(data_root)
    entry = catalog[data_type]
    if not entry["exists"]:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu trong thư mục data/{entry['folder']}/. "
            f"Các loại data hiện có: {available_data_types(data_root) or ['(trống)']}"
        )
    allowed_ds = entry["dataset_order"]
    if datasets is not None:
        if not datasets or len(set(datasets)) != len(datasets):
            raise ValueError("Danh sách datasets không được rỗng hoặc trùng lặp.")
        missing = [d for d in datasets if d not in entry["datasets"]]
        if missing:
            raise ValueError(
                f"Dataset {missing} không có trong data/{entry['folder']}/. "
                f"Hiện có: {allowed_ds}"
            )
    allowed_st = ALLOWED_STAGES_BY_DATA_TYPE[data_type]
    resolved_stages = list(entry["default_stages"]) if stages is None else list(stages)
    if not resolved_stages or len(set(resolved_stages)) != len(resolved_stages):
        raise ValueError("Danh sách stages không được rỗng hoặc trùng lặp.")
    invalid_st = [s for s in resolved_stages if s not in allowed_st]
    if invalid_st:
        if data_type == "slice":
            raise ValueError(
                f"Data cắt (data/data_slice) đã cắt sẵn nên chỉ chạy từ Stage 3 (d) trở về sau; "
                f"không thể chạy stage {invalid_st}. Hãy dùng stages=['d'] hoặc chuyển sang data_original."
            )
        raise ValueError(f"Stages {invalid_st} không hợp lệ cho data/{entry['folder']}/ (cho phép: {list(allowed_st)}).")
    return {
        "data_type": data_type,
        "folder": entry["folder"],
        "datasets": list(datasets) if datasets is not None else list(allowed_ds),
        "stages": resolved_stages,
        "catalog_entry": entry,
    }


def default_d_instruction(data_root: Path | None = None) -> str:
    """Return the canonical LLMxCPG-D instruction template from current data files or fallback."""
    base = Path(data_root) if data_root is not None else (ROOT / "data")
    explicit = base / "d_instruction.json"
    if explicit.is_file():
        try:
            data = json.loads(explicit.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("instruction"), str) and data["instruction"].strip():
                return data["instruction"]
        except (OSError, ValueError):
            pass
    for sub in ("data_slice", "data_original"):
        folder = base / sub
        if not folder.is_dir():
            continue
        for json_path in sorted(folder.glob("*.json")):
            try:
                rows = json.loads(json_path.read_text(encoding="utf-8-sig"))
                if isinstance(rows, list) and rows and isinstance(rows[0], dict):
                    inst = rows[0].get("instruction")
                    if isinstance(inst, str) and inst.strip():
                        return inst
            except (OSError, ValueError):
                continue
    return DEFAULT_D_INSTRUCTION


def format_d_instruction(instruction: str) -> str:
    """Apply the paper's Yes/No output-format replacement to a D instruction."""
    target = "Single word: Yes (if code is VULNERABLE) or No (if code is BENIGN)"
    for marker in ("Single word: VULNERABLE or BENIGN", "One word: VULNERABLE or BENIGN"):
        if marker in instruction:
            return instruction.replace(marker, target)
    return instruction


def inventory(data_dir):
    result = {"scope": "test_only", "datasets": {}}
    for name, spec in TEST_DATASETS.items():
        path = Path(data_dir) / spec["file"]
        if not path.is_file():
            continue
        raw = path.read_bytes()
        rows = json.loads(raw)
        source_labels = defaultdict(set)
        embedded_count = 0
        for row in rows:
            code = row.get("code")
            if isinstance(code, str) and code.strip():
                embedded_count += 1
                source_labels[hashlib.sha256(code.encode("utf-8")).hexdigest()].add(row.get("output", row.get("gold")))
        filenames = {row["file_name"] for row in rows if isinstance(row.get("file_name"), str) and row.get("file_name").strip()}
        result["datasets"][name] = {
            **spec, "sha256": hashlib.sha256(raw).hexdigest(), "prepared_test_records": len(rows),
            "unique_named_sources": len(filenames), "records_missing_source_name": sum(not row.get("file_name") for row in rows),
            "records_with_embedded_code": embedded_count,
            "embedded_code_hashes_with_conflicting_labels": sum(len(values) > 1 for values in source_labels.values()),
            "input_role": "prepared_D_slice", "full_pipeline_source": "original test code required; no source-pool fallback",
        }
    return result
