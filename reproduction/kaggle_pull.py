"""Pull saved Kaggle outputs or import a downloaded full-pipeline ZIP."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.parse import urlparse
import zipfile

from reproduction.artifact_io import atomic_bytes, write_json, verify_checkpoint
from reproduction.result_report import print_result_table, save_result_table

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATTERN = r"(^|/)([^/]+_(export|summary)\.zip|checkpoint_latest\.zip|llmxcpg_download\.json)$"
DATASETS = {"sven", "reposvul", "formai", "primevul"}


def normalize_kernel(value):
    value = value.strip()
    if value.startswith("https://"):
        url = urlparse(value)
        if url.hostname not in ("www.kaggle.com", "kaggle.com") or not url.path.startswith("/code/"):
            raise ValueError("Dùng URL https://www.kaggle.com/code/owner/notebook hoặc owner/notebook.")
        if url.query:
            raise ValueError("Bỏ query khỏi URL; để ghim version, dùng owner/notebook/version.")
        value = url.path[len("/code/"):].rstrip("/")
        if value.endswith("/edit"):
            value = value[:-len("/edit")]
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[1-9][0-9]*)?", value):
        raise ValueError("Kernel phải có dạng owner/notebook hoặc owner/notebook/version.")
    return value


def kaggle_command():
    scripts = Path(sys.executable).parent
    for path in (scripts / "kaggle.exe", scripts / "kaggle", scripts / "Scripts/kaggle.exe"):
        if path.is_file():
            return [str(path)]
    command = shutil.which("kaggle")
    if command:
        return [command]
    raise RuntimeError("Chưa có Kaggle CLI. Chạy: python -m pip install -r kaggle/requirements-local.txt")


def call_kaggle(command, arguments):
    result = subprocess.run([*command, *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace")
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode:
        if "authentication required" in output.lower():
            raise RuntimeError(f"Kaggle chưa đăng nhập trên máy này. Chạy: {command[0]} auth login\n"
                               "Đăng nhập trong trình duyệt, rồi chạy lại pull --wait. Không cần gửi token vào chat.")
        if "404" in output or "not found" in output.lower():
            raise RuntimeError("Kaggle chưa tìm thấy saved run để tải. Mở notebook, kiểm tra đúng owner/slug, "
                               "rồi Save Version → Save & Run All và chạy lại pull --wait. "
                               "Notebook private cần đăng nhập tài khoản có quyền đọc.")
        raise RuntimeError(f"Kaggle CLI thất bại:\n{output}\nKiểm tra đăng nhập Kaggle và quyền đọc notebook. "
                           f"Đăng nhập bằng: {command[0]} auth login")
    return output


def wait_for_run(command, kernel, wait=False, poll_seconds=30, timeout=43200):
    deadline = time.monotonic() + timeout
    while True:
        output = call_kaggle(command, ["kernels", "status", kernel])
        match = re.search(r'has status\s+[\"\x27]?([\w.]+)', output, re.I)
        status = match.group(1).split(".")[-1].lower() if match else ""
        print(f"Kaggle: {status or output}", flush=True)
        if status in ("complete", "completed", "error", "failed", "cancelled", "canceled"):
            if status not in ("complete", "completed"):
                print("Lượt Kaggle bị lỗi/dừng; sẽ thử lấy artifact từng phần đã được Kaggle lưu.")
            return status
        if status not in ("running", "queued"):
            raise RuntimeError("Không đọc được trạng thái Kaggle; chưa tải để tránh lấy nhầm lượt cũ.")
        if not wait:
            raise RuntimeError("Kaggle đang chạy. Thêm --wait để tự chờ và tải khi lượt đã lưu kết thúc.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Hết thời gian chờ; chạy lại pull để tiếp tục theo dõi.")
        time.sleep(min(poll_seconds, remaining))


def select_archive(artifacts, run_name=None):
    archives = sorted(Path(artifacts).rglob("*_export.zip"))
    if run_name:
        archives = [p for p in archives if p.name == run_name + "_export.zip"]
    else:
        manifests = list(Path(artifacts).rglob("llmxcpg_download.json"))
        if len(manifests) > 1:
            raise ValueError("Output có nhiều manifest; chọn đúng lượt bằng --run-name TEN.")
        if len(manifests) == 1:
            manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
            expected = manifest.get("export_file")
            archives = [p for p in archives if p.relative_to(artifacts).as_posix() == expected]
            if not archives:
                raise FileNotFoundError(f"Output thiếu export được ghi trong manifest: {expected}. Thử pull lại khi Kaggle lưu xong.")
    if len(archives) > 1:
        names = ", ".join(p.name.removesuffix("_export.zip") for p in archives)
        raise ValueError(f"Có nhiều lượt chạy: {names}. Chọn đúng lượt bằng --run-name TEN.")
    if archives:
        return archives[0]
    checkpoints = list(Path(artifacts).rglob("checkpoint_latest.zip"))
    if len(checkpoints) == 1 and not run_name:
        print("Chưa có export cuối; nhập checkpoint từng phần đã lưu.")
        return checkpoints[0]
    raise FileNotFoundError("Không có ZIP full pipeline. Hãy Save Version → Save & Run All trên Kaggle, "
                            "đợi version có Output rồi pull lại; Run All trong editor chưa đủ để API lấy file.")


def extract_run(source, destination):
    """Validate the entire archive before writing, including Windows path semantics."""
    source, destination = Path(source), Path(destination)
    with zipfile.ZipFile(source) as archive:
        names, targets = set(), set()
        for member in archive.infolist():
            name = member.orig_filename
            path = PurePosixPath(name)
            if (name != member.filename or path.is_absolute() or not path.parts or ".." in path.parts or "\\" in name or ":" in name
                    or any(part.rstrip(" .") != part or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", part)
                           for part in path.parts) or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Đường dẫn ZIP không an toàn: {name}")
            key = path.as_posix().casefold()
            if key in targets:
                raise ValueError(f"ZIP có tên file trùng: {name}")
            targets.add(key)
            names.add(name)
        required = {"suite_config.json", "suite_metrics.json", "dataset_metrics.csv", "all_predictions.csv", "unclassified_sources.csv"}
        if not required.issubset(names):
            raise ValueError("ZIP thiếu kết quả full pipeline; không dùng ZIP D-only hoặc bundle Input.")
        config = json.loads(archive.read("suite_config.json"))
        metrics = json.loads(archive.read("suite_metrics.json"))
        selected = config.get("datasets", [])
        if (config.get("scope") != "full_pipeline_four_test_sets" or config.get("training") is not False
                or not selected or len(selected) != len(set(selected)) or not set(selected).issubset(DATASETS)
                or set(metrics.get("datasets", {})) != set(selected)
                or metrics.get("scope") != config["scope"] or metrics.get("training") is not False):
            raise ValueError("ZIP không phải kết quả suite LLMxCPG hợp lệ.")
        if not all(any(name.startswith(dataset + "/samples/") for name in names) for dataset in selected):
            raise ValueError("ZIP chỉ có bảng tổng hợp; cần _export.zip đầy đủ để lấy query/slice/log.")
        if "checkpoint_manifest.json" in names:
            verify_checkpoint(source)
        # Validate report fields before extraction or updating the latest local results.
        from reproduction.result_report import result_table
        result_table(metrics)
        destination.mkdir(parents=True, exist_ok=False)
        archive.extractall(destination)
    return save_result_table(destination)


def import_results(source, session, results_dir, kernel=None):
    run_dir = Path(session) / "run"
    table = extract_run(source, run_dir)
    for name in ("table_results.json", "dataset_metrics.csv", "suite_metrics.json", "all_predictions.csv", "unclassified_sources.csv"):
        atomic_bytes(Path(results_dir) / name, (run_dir / name).read_bytes())
    write_json(Path(results_dir) / "latest.json", {"kernel": kernel, "downloaded_at": datetime.now().astimezone().isoformat(),
                                                "run_dir": str(run_dir.resolve()), "archive": str(Path(source).resolve()),
                                                "pipeline_status": table["status"]})
    print_result_table(table)
    print("\nCẤU TRÚC KẾT QUẢ ĐÃ LẤY VỀ MÁY")
    print(str(Path(results_dir).resolve()))
    for name in ("table_results.json", "dataset_metrics.csv", "all_predictions.csv", "suite_metrics.json", "unclassified_sources.csv", "latest.json"):
        path = Path(results_dir) / name
        print(f"  |- {name} ({path.stat().st_size:,} B)")
    print(f"  `- kaggle/{Path(session).name}/")
    print("       |- artifacts/   ZIP gốc tải từ Kaggle")
    print("       `- run/         Kết quả đầy đủ: query, slice, dự đoán, lỗi và log")
    print("\nĐÃ LƯU KẾT QUẢ VỀ MÁY:", run_dir.resolve())
    if table["status"] != "FINISHED":
        print("Lượt pipeline còn thiếu kết quả; xem unclassified_sources.csv và log trong run/.")
    return run_dir


def main(argv=None):
    # Vietnamese output also works when redirected from Windows terminals.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pull = commands.add_parser("pull", help="Kéo Output Kaggle về máy và hiện bảng kết quả")
    source = pull.add_mutually_exclusive_group()
    source.add_argument("--kernel", help="owner/notebook[/version] hoặc URL Kaggle; chỉ cần nhập lần đầu")
    source.add_argument("--from-zip", type=Path, help="Nhập _export.zip/checkpoint tải bằng trình duyệt, không cần API")
    pull.add_argument("--wait", action="store_true", help="Chờ saved run kết thúc rồi tự tải")
    pull.add_argument("--poll-seconds", type=float, default=30)
    pull.add_argument("--timeout", type=float, default=43200, help="Thời gian chờ tối đa, giây")
    pull.add_argument("--run-name", help="Chọn thư mục lượt chạy khi Output chứa nhiều _export.zip")
    pull.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if not 1 <= args.poll_seconds <= 60 or args.timeout <= 0:
        parser.error("poll-seconds phải từ 1 đến 60; timeout phải lớn hơn 0.")
    try:
        results_dir = args.results_dir.resolve()
        config_path = results_dir / "kaggle/connection.json"
        kernel = None
        if not args.from_zip:
            saved = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
            value = args.kernel or os.environ.get("KAGGLE_KERNEL") or saved.get("kernel")
            if not value and sys.stdin.isatty():
                value = input("Notebook Kaggle (owner/notebook hoặc URL): ")
            if not value:
                raise ValueError("Lần đầu dùng: python cli.py pull --kernel owner/notebook --wait")
            kernel = normalize_kernel(value)
            command = kaggle_command()
            wait_for_run(command, kernel, args.wait, args.poll_seconds, args.timeout)
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        session = results_dir / "kaggle" / stamp
        artifacts = session / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=False)
        if args.from_zip:
            original = args.from_zip.resolve()
            archive = artifacts / original.name
            shutil.copyfile(original, archive)
        else:
            print(f"\nKÉO DỮ LIỆU KAGGLE (Pull Results)\nNguồn: {kernel}\nThư mục: {artifacts}", flush=True)
            output = call_kaggle(command, ["kernels", "output", kernel, "-p", str(artifacts), "--file-pattern", OUTPUT_PATTERN])
            if output:
                print(output)
            archive = select_archive(artifacts, args.run_name)
        import_results(archive, session, results_dir, kernel)
        if kernel:
            write_json(config_path, {"kernel": kernel})
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, zipfile.BadZipFile) as error:
        print(f"Không thể lấy kết quả: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Đã dừng chờ/tải; có thể chạy lại pull.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
