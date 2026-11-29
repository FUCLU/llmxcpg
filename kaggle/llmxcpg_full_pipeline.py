# %% [markdown]
# # LLMxCPG — toàn bộ TEST của 4 dataset
#
# **SVEN → ReposVul → FormAI → PrimeVul**, chạy lần lượt bằng checkpoint đã train.
# Mỗi dataset: **code gốc → Q sinh query → Joern kiểm tra/chạy query → path → slice → D → Yes/No**.
# Không train lại. Mặc định không giới hạn: **269 bản ghi nguồn**, ánh xạ **837 slice tham chiếu**.
# Số slice mới do Joern tạo có thể khác 837. Metrics tính theo bản ghi nguồn.
#
# Import notebook và Add Input ZIP trong cùng bộ `kaggle/READY_TO_UPLOAD`.
# Chọn **GPU T4 ×2**, bật **Internet**, rồi **Run All**. Q tải khoảng 65,5 GB;
# cache dùng lại giữa các dataset. Q và D chạy trong process riêng để giải phóng VRAM.
# Q được tối đa 3 lần thử mỗi cửa sổ code, sử dụng lỗi Joern để sửa query.
# Code dài được chia thành các cửa sổ phủ đủ nội dung cho Q; Joern vẫn nhận toàn bộ code.
# Bản v7 lưu tập node slice gọn, không nhân bản mọi backward path. Có checkpoint
# tiến độ mỗi 10 phút; backup ra Dataset riêng chỉ bật khi cấu hình bên dưới.
# Mặc định bắt đầu một lượt full mới từ 0/269, không tự lấy kết quả cũ.
# Để máy cá nhân tự tải khi xong: trên Kaggle chọn **Save Version → Save & Run All**,
# rồi trên máy chạy `python cli.py pull --kernel USER/NOTEBOOK --wait`.
# Run All trong editor chỉ tạo file trong phiên; API cần Output của version đã lưu.

# %% config
from pathlib import Path
import json
import os
import subprocess
import sys

DATASETS = ["sven", "reposvul", "formai", "primevul"]
LIMIT = None                 # None = toàn bộ TEST của MỖI dataset
RUN_LABEL = "full_test_final"
QUERY_ATTEMPTS = 3
RESUME_FROM = None           # ZIP _export của bộ 4 dataset, nếu chuyển phiên
AUTO_RESUME = False          # Lượt full mới; chỉ bật khi chủ động khôi phục checkpoint cùng bản
IMPORT_V5_FROM = None        # Folder/ZIP kết quả v5 cũ; không copy file path khổng lồ
CHECKPOINT_SECONDS = 600
CHECKPOINT_DATASET = None    # Để None để chạy không cần API; tải checkpoint về máy thủ công
RETRY_FAILED_QUERIES = False # False: giữ lỗi Q đã hết lượt, tiếp tục phần còn dang dở

Q_MODEL_SOURCE = "QCRI/LLMxCPG-Q"
D_MODEL_SOURCE = "QCRI/LLMxCPG-D"
D_BASE_MODEL_SOURCE = None
Q_REVISION = "1f48ab60420d90277207394f1254d27d3375b07e"
D_REVISION = "91e6c0d0e8ea645047c237166b1403262d116a92"
BASE_REVISION = "8827dd400f326edcaabd655a8559f9da89f2a6e4"

CODE_DIR = Path("/tmp/llmxcpg_full_test_v7")
INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
os.environ["LLMXCPG_CACHE"] = "/tmp/llmxcpg_hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
JOERN = Path("/tmp/llmxcpg_joern/joern-cli/joern")
JOERN_READY = False

# %% bundle
# The builder embeds the standard-library Input validator above this line.
manifest = unpack_bundle(INPUT_ROOT, CODE_DIR)
if not DATASETS or len(set(DATASETS)) != len(DATASETS) or any(name not in ("sven", "reposvul", "formai", "primevul") for name in DATASETS):
    raise ValueError("DATASETS phải là các tên khác nhau trong sven, reposvul, formai, primevul.")
if not RUN_LABEL or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in RUN_LABEL):
    raise ValueError("RUN_LABEL chỉ dùng chữ, số, dấu gạch dưới hoặc gạch ngang.")
sys.path.insert(0, str(CODE_DIR))
from reproduction.session import run_lock, run_logged, resource_snapshot
from reproduction.suite import restore_suite
from reproduction.checkpoints import newest_checkpoint
from reproduction.import_progress import import_v5

RUN_DIR = WORK_ROOT / f"llmxcpg_full_test_v7_{manifest['bundle_id'][:12]}_{RUN_LABEL}"
if IMPORT_V5_FROM is not None and RESUME_FROM is not None:
    raise ValueError("Chọn IMPORT_V5_FROM hoặc RESUME_FROM, không đặt đồng thời.")
if IMPORT_V5_FROM is not None:
    if (RUN_DIR / "import_v5_report.json").exists():
        print("Đã import v5; giữ tiến độ mới hơn trong thư mục hiện tại.")
    else:
        with run_lock(RUN_DIR):
            print(import_v5(IMPORT_V5_FROM, RUN_DIR, CODE_DIR))
elif AUTO_RESUME and RESUME_FROM is None:
    RESUME_FROM = newest_checkpoint(INPUT_ROOT, manifest["bundle_id"], DATASETS)
if RESUME_FROM is not None:
    with run_lock(RUN_DIR):
        restore_suite(RESUME_FROM, RUN_DIR)
pipeline_command = [sys.executable, "-u", "-m", "reproduction.suite", "--run-dir", str(RUN_DIR),
                    "--datasets", *DATASETS, "--joern", str(JOERN), "--query-attempts", str(QUERY_ATTEMPTS),
                    "--q-model", Q_MODEL_SOURCE, "--q-revision", Q_REVISION,
                    "--d-model", D_MODEL_SOURCE, "--d-revision", D_REVISION, "--base-revision", BASE_REVISION,
                    "--checkpoint-seconds", str(CHECKPOINT_SECONDS)]
if CHECKPOINT_DATASET is not None:
    pipeline_command += ["--checkpoint-dataset", CHECKPOINT_DATASET]
if RETRY_FAILED_QUERIES:
    pipeline_command += ["--retry-q-errors"]
if D_BASE_MODEL_SOURCE is not None:
    pipeline_command += ["--d-base-model", D_BASE_MODEL_SOURCE]
if LIMIT is not None:
    pipeline_command += ["--limit", str(LIMIT)]
subprocess.run([*pipeline_command, "--stage", "prepare"], cwd=CODE_DIR, check=True)
progress = json.loads((RUN_DIR / "suite_metrics.json").read_text(encoding="utf-8"))
for name, metrics in progress["datasets"].items():
    print(name, "| sources:", metrics["planned_source_samples"], "| reference slices:", metrics["prepared_test_records"],
          "| threshold:", metrics["threshold"])
print("Bundle:", manifest["bundle_id"][:12], "| kết quả:", RUN_DIR)
print("Checkpoint định kỳ:", CHECKPOINT_SECONDS, "giây | backup Dataset:", CHECKPOINT_DATASET or "CHƯA BẬT")

# %% install
NEEDS_PIPELINE = not progress["full_pipeline_completed"]

def run_setup(command, name):
    log = RUN_DIR / "setup" / f"{name}.log"
    print(f"Chuẩn bị {name}; log: {log}", flush=True)
    code = run_logged(command, CODE_DIR, log)
    if code:
        subprocess.run([*pipeline_command, "--stage", "export"], cwd=CODE_DIR, check=False)
        raise RuntimeError(f"{name} failed (exit {code}). Xem {log}; giữ Output để kiểm tra.")

if NEEDS_PIPELINE:
    print("Tài nguyên trước khi cài/tải model:", resource_snapshot())
    run_setup([sys.executable, "-c", "from reproduction.runtime_models import gpu_context; gpu_context()"], "gpu_check")
    run_setup([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(CODE_DIR / "reproduction/requirements.txt")], "dependencies")
    if CHECKPOINT_DATASET is not None:
        from kaggle_secrets import UserSecretsClient
        if not os.environ.get("KAGGLE_API_TOKEN"):
            os.environ["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")
        run_setup([sys.executable, "-m", "pip", "install", "--quiet", "kaggle"], "checkpoint_dependency")
        run_setup([sys.executable, "-c", "import sys; from reproduction.checkpoints import KagglePublisher; KagglePublisher(sys.argv[1]); print('Checkpoint API preflight passed')", CHECKPOINT_DATASET], "checkpoint_api_check")
    run_setup([sys.executable, "-m", "reproduction.setup_kaggle"], "java_joern_install")
    java_homes = sorted(Path("/usr/lib/jvm").glob("java-21-openjdk*"))
    if not java_homes:
        raise RuntimeError("Java 21 chưa sẵn sàng; xem setup/java_joern_install.log.")
    os.environ["JAVA_HOME"] = str(java_homes[0])
    os.environ["PATH"] = str(java_homes[0] / "bin") + os.pathsep + os.environ["PATH"]
    preflight_command = [sys.executable, "-m", "reproduction.model_preflight", "--run-dir", str(RUN_DIR),
                         "--q-model", Q_MODEL_SOURCE, "--q-revision", Q_REVISION,
                         "--d-model", D_MODEL_SOURCE, "--d-revision", D_REVISION,
                         "--base-revision", BASE_REVISION]
    if D_BASE_MODEL_SOURCE is not None:
        preflight_command += ["--d-base-model", D_BASE_MODEL_SOURCE]
    run_setup(preflight_command, "model_preflight")
else:
    print("Toàn bộ dataset đã hoàn tất; chuyển tới phần export.")

# %% joern_check
if NEEDS_PIPELINE:
    run_setup([sys.executable, "-m", "reproduction.check_joern", "--joern", str(JOERN)], "joern_probe")
    JOERN_READY = True

# %% [markdown]
# Chạy đủ các dataset đã chọn. Mỗi mẫu lưu query, prompt, mọi lần thử/sửa query,
# lỗi compiler, đường đi, slice và xác suất Yes/No để kiểm tra.
# ReposVul có 3 bản ghi cùng code nhưng nhãn mâu thuẫn; giữ nguyên nhãn và báo thêm
# `conflict_free_metrics`. CWE trong CSV là nhãn tham chiếu, D không dự đoán CWE.
# Lỗi/no_paths được ghi rõ, không tự gán thành No. Chỉ hiện FINISHED khi đủ kết quả.
# Checkpoint local có manifest SHA256; `remote_state=submitted` là đã gửi lên API,
# cần đợi Dataset xử lý xong. Nếu CHECKPOINT_DATASET=None, chưa có backup ngoài VM.

# %% run
def run_with_manual_checkpoint(command):
    """Expose the verified local ZIP for browser download while the worker runs."""
    import shutil
    import threading
    from IPython.display import HTML, FileLink, display
    state_path = RUN_DIR / "checkpoint_state.json"
    download_path = WORK_ROOT / "checkpoint_latest.zip"
    stop = threading.Event()
    last_stamp = [None]
    handle = display(HTML("<p>Checkpoint mới sẽ có liên kết tải về tại đây; không cần API.</p>"), display_id=True)

    def publish_link():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("local_state") != "verified" or state["created_utc"] == last_stamp[0]:
                return
            source = Path(state["checkpoint_path"])
            download_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = download_path.with_name(".checkpoint_download.tmp")
            shutil.copyfile(source, temporary)
            temporary.replace(download_path)
            handle.update(HTML("<p>Tải checkpoint mới nhất về máy:</p>" + FileLink(str(download_path))._repr_html_()))
            last_stamp[0] = state["created_utc"]
        except (OSError, ValueError, KeyError):
            pass  # A worker can be rotating state/ZIP; retry without interrupting inference.

    def watch():
        while not stop.wait(2):
            publish_link()

    publish_link()
    watcher = threading.Thread(target=watch, name="checkpoint-download", daemon=True)
    watcher.start()
    try:
        return run_logged(command, CODE_DIR, RUN_DIR / "pipeline.log")
    finally:
        stop.set()
        watcher.join()
        publish_link()

if NEEDS_PIPELINE:
    if not JOERN_READY:
        raise RuntimeError("Chạy ô joern_check thành công trước khi tải Q.")
    exit_code = run_with_manual_checkpoint(pipeline_command)
    print("Worker exit:", exit_code)
    if exit_code:
        print("INCOMPLETE: xem log và query_attempts/ của các mẫu lỗi; kết quả từng phần được giữ lại.")

# %% export
subprocess.run([*pipeline_command, "--stage", "export"], cwd=CODE_DIR, check=True)
metrics = json.loads((RUN_DIR / "suite_metrics.json").read_text(encoding="utf-8"))
from reproduction.artifact_io import write_json
from reproduction.result_report import save_result_table
table = save_result_table(RUN_DIR)
write_json(WORK_ROOT / "llmxcpg_download.json", {
    "scope": "full_pipeline_four_test_sets",
    "run_name": RUN_DIR.name,
    "bundle_id": manifest["bundle_id"],
    "export_file": RUN_DIR.name + "_export.zip",
    "summary_file": RUN_DIR.name + "_summary.zip",
    "pipeline_status": table["status"],
})
print("FINISHED: all selected TEST datasets classified" if metrics["full_pipeline_completed"] else
      "ALL_SOURCES_ATTEMPTED_WITH_GAPS: xem unclassified_sources.csv" if metrics["processing_completed"] else
      "INCOMPLETE: vẫn còn nguồn chưa xử lý xong; xem log và coverage")
print("Classified:", metrics["successful_labeled_sources"], "/", metrics["planned_source_samples"])
print("Attempted:", metrics["attempted_source_samples"], "/", metrics["planned_source_samples"])
print("Unclassified sources:", metrics["unclassified_source_samples"], "| danh sách:", RUN_DIR / "unclassified_sources.csv")
print("Coverage:", f"{metrics['classified_coverage']:.2%}")
import pandas as pd
from IPython.display import HTML, display, FileLink
compact = pd.DataFrame(table["rows"])
for column in ("Precision", "Recall", "F1-Score", "Accuracy", "Coverage"):
    compact[column] = compact[column].map(lambda value: "N/A" if pd.isna(value) else f"{value:.2%}")
display(compact)
print("CSV từng nguồn:", RUN_DIR / "all_predictions.csv")
print("Metrics từng dataset:", RUN_DIR / "dataset_metrics.csv")
print("Bảng kết quả:", RUN_DIR / "table_results.json")
print("Tự tải về máy: python cli.py pull --kernel USER/NOTEBOOK --wait")
print("Thay USER/NOTEBOOK bằng notebook của bạn; API lấy Output từ version đã Save & Run All.")

import base64
from html import escape
for path, label in ((Path(str(RUN_DIR) + "_summary.zip"), "Tải bảng tổng hợp và metrics 4 dataset"),
                    (Path(str(RUN_DIR) + "_export.zip"), "Tải toàn bộ kết quả và log để kiểm tra/chạy tiếp")):
    print(label, path)
    if path.stat().st_size <= 10 * 1024 * 1024:
        payload = base64.b64encode(path.read_bytes()).decode("ascii")
        display(HTML(f'<p><a download="{escape(path.name, quote=True)}" href="data:application/zip;base64,{payload}">{label}</a></p>'))
    else:
        display(FileLink(str(path)))
