# %% [markdown]
# # LLMxCPG-D — chạy model đã huấn luyện trên test dataset
#
# **Test JSON → checkpoint D đã train → predictions → metrics.**
# Mặc định dùng `QCRI/LLMxCPG-D` trên Hugging Face và đủ **80 mẫu PrimeVul**.
# Chọn dataset khác ở ô cấu hình. Notebook chỉ suy luận, không cập nhật trọng số.
#
# Import notebook này; Add Input từ `llmxcpg_inference_bundle.zip` đi kèm;
# chọn **GPU T4 ×2**, bật **Internet**, rồi **Run All**.
# Model được tải một lần vào cache. Nếu có sẵn checkpoint trong Kaggle Input,
# điền đường dẫn thư mục adapter và base ở ô cấu hình để dùng trực tiếp.
#
# Mỗi mẫu được lưu ngay. Chạy lại cùng cấu hình sẽ bỏ qua mẫu đã thành công,
# nếu file kết quả còn trên đĩa. Tải ZIP kết quả trước khi kết thúc phiên.

# %% config
from pathlib import Path
import json
import os
import subprocess
import sys

DATASET = "primevul"  # primevul, formai, sven, reposvul, pkco
LIMIT = None          # None = toàn bộ test set
RUN_LABEL = "default"
THRESHOLD_OVERRIDE = None

ADAPTER_SOURCE = "QCRI/LLMxCPG-D"  # Hoặc thư mục /kaggle/input/... chứa adapter_config.json
BASE_MODEL_SOURCE = None          # Nếu có base sẵn: thư mục chứa config.json và đủ model shards
ADAPTER_REVISION = "main"
BASE_REVISION = "main"
INSTALL_DEPENDENCIES = True
RESUME_FROM = None  # Tùy chọn: đường dẫn ZIP export hoặc thư mục kết quả đã Add Input

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
CODE_DIR = Path("/tmp/llmxcpg_d_inference")
os.environ["LLMXCPG_CACHE"] = "/tmp/llmxcpg_hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# %% prepare
# The builder embeds the standard-library bundle validator before this line.
manifest = unpack_bundle(INPUT_ROOT, CODE_DIR)
if DATASET not in ("primevul", "formai", "sven", "reposvul", "pkco"):
    raise ValueError("Chọn DATASET trong năm test set được liệt kê.")
if not RUN_LABEL or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in RUN_LABEL):
    raise ValueError("RUN_LABEL chỉ dùng chữ, số, dấu gạch dưới hoặc gạch ngang.")
RUN_DIR = WORK_ROOT / f"llmxcpg_d_{DATASET}_{manifest['bundle_id'][:12]}_{RUN_LABEL}"
if RESUME_FROM is not None:
    restore_saved_run(RESUME_FROM, RUN_DIR)
command = [sys.executable, "-u", "-m", "inference.evaluate", "--dataset", DATASET,
           "--run-dir", str(RUN_DIR), "--d-model", ADAPTER_SOURCE,
           "--d-revision", ADAPTER_REVISION, "--base-revision", BASE_REVISION]
if LIMIT is not None:
    command += ["--limit", str(LIMIT)]
if THRESHOLD_OVERRIDE is not None:
    command += ["--threshold", str(THRESHOLD_OVERRIDE)]
if BASE_MODEL_SOURCE is not None:
    command += ["--d-base-model", BASE_MODEL_SOURCE]
subprocess.run([*command, "--stage", "prepare"], cwd=CODE_DIR, check=True)
print("Dữ liệu đã kiểm tra. Kết quả:", RUN_DIR)

# %% install
config = json.loads((RUN_DIR / "run_config.json").read_text(encoding="utf-8"))
progress = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
NEEDS_INFERENCE = not progress["all_selected_classified"]
if NEEDS_INFERENCE:
    # Check the GPU before downloading/installing the inference stack.
    subprocess.run([sys.executable, "-c", "from reproduction.runtime_models import gpu_context; gpu_context()"],
                   cwd=CODE_DIR, check=True)
    if INSTALL_DEPENDENCIES:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r",
                        str(CODE_DIR / "inference/requirements.txt")], check=True)
else:
    print("Mọi mẫu đã có kết quả. Bỏ qua GPU, cài thư viện và tải model.")

# %% [markdown]
# ## Phân loại và lưu tiến độ
#
# Runner nạp base 4-bit và adapter đã train, chạy batch size 1 ở chế độ inference.
# Log được lưu vào `inference.log`; mỗi dự đoán nằm trong `samples/`.
# Nếu gặp lỗi, vẫn xuất kết quả từng phần; xem coverage và lỗi trước khi báo cáo metrics.
# Hai T4 vẫn cần đủ VRAM vì checkpoint D có 32 tỷ tham số.

# %% run
import time

log_path = RUN_DIR / "inference.log"
if NEEDS_INFERENCE:
    # The worker writes directly to a file, preserving logs if the notebook kernel disconnects.
    with log_path.open("a", encoding="utf-8") as log:
        start = log.tell()
        worker = subprocess.Popen(command, cwd=CODE_DIR, stdout=log, stderr=subprocess.STDOUT)
        with log_path.open(encoding="utf-8", errors="replace") as reader:
            reader.seek(start)
            while True:
                output = reader.read()
                if output:
                    print(output, end="", flush=True)
                if worker.poll() is not None:
                    print(reader.read(), end="", flush=True)
                    break
                time.sleep(1)
    print("Worker exit:", worker.returncode)
    if worker.returncode:
        print("Lần chạy chưa hoàn tất. Xem inference.log và last_error.json; các mẫu đã lưu được giữ lại.")
        with (RUN_DIR / "resources_after_error.txt").open("w", encoding="utf-8") as report:
            for diagnostic in (["free", "-h"], ["nvidia-smi"]):
                subprocess.run(diagnostic, stdout=report, stderr=subprocess.STDOUT, check=False)

# %% export
# This export always rebuilds the ZIP from saved rows, including partial results after errors.
subprocess.run([sys.executable, "-m", "inference.evaluate", "--run-dir", str(RUN_DIR), "--stage", "export"],
               cwd=CODE_DIR, check=True)
metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
print("FINISHED" if metrics["all_selected_classified"] else "INCOMPLETE", metrics)
archive_path = Path(str(RUN_DIR) + "_export.zip")
print("Tải ZIP trong Output → /kaggle/working:", archive_path.name)
if archive_path.stat().st_size <= 10 * 1024 * 1024:
    import base64
    from html import escape
    from IPython.display import HTML, display
    payload = base64.b64encode(archive_path.read_bytes()).decode("ascii")
    display(HTML(f'<a download="{escape(archive_path.name, quote=True)}" href="data:application/zip;base64,{payload}">Tải ZIP kết quả</a>'))
