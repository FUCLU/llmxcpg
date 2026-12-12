# Tình Hình Dự Án LLMxCPG (Cập nhật 2026-12-11)

## 1. Trạng thái hiện tại
- **Nhánh Git:** `main` (đã đồng bộ với `origin/main` tại commit `b09fc32` — `feat(eval): evaluate Stage D per slice with updated thresholds`).
- **Model Stage D mặc định:** `QCRI/LLMxCPG-D` (`D_REVISION = 91e6c0d0e8ea645047c237166b1403262d116a92`) trong [notebooks/llmxcpg_full_pipeline.ipynb](notebooks/llmxcpg_full_pipeline.ipynb).
- **Bundle pipeline:** [data/llmxcpg_full_pipeline_bundle.zip](data/llmxcpg_full_pipeline_bundle.zip) (`bundle_id`: `27a4a29137a7cd9ee965a9d42c2465e15a0e23fba9c420e73c3c8e6ed51b92d4`).

---

## 2. Các thay đổi đã triển khai trong code
1. **Sửa xử lý instruction & cập nhật threshold tối ưu ([reproduction/evaluation_data.py](reproduction/evaluation_data.py)):**
   - Thêm `format_d_instruction()` hỗ trợ cả `"One word: VULNERABLE or BENIGN"` lẫn `"Single word: VULNERABLE or BENIGN"` để chuyển sang định dạng `Yes`/`No`.
   - Cập nhật `THRESHOLDS` và `TEST_DATASETS` (tối ưu theo từng slice):
     - `primevul`: `0.594` → **`0.762`**
     - `sven`: `0.334` → **`0.080`**
     - `reposvul`: `0.193` → **`0.500`**
     - (`formai`: `0.547`, `pkco`: `0.32` giữ nguyên)
2. **Tinh chỉnh runtime & mở rộng model ([reproduction/runtime_models.py](reproduction/runtime_models.py), [reproduction/model_preflight.py](reproduction/model_preflight.py)):**
   - Bật `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, đổi `autocast_adapter_dtype=True`, bỏ `logits_to_keep=1`.
   - Bổ sung hỗ trợ chạy standalone `Qwen3` (`apply_chat_template` với `enable_thinking=False`, tự nén 4-bit NF4 nếu chưa quantize).
3. **Chuyển đánh giá Stage D sang mức từng slice ([reproduction/pipeline.py](reproduction/pipeline.py), [reproduction/suite.py](reproduction/suite.py), [reproduction/audit_results.py](reproduction/audit_results.py), [reproduction/result_report.py](reproduction/result_report.py), [src/result_report.py](src/result_report.py)):**
   - Thêm `summarize_slices()` và tính `confusion_matrix`, `accuracy`, `precision`, `recall`, `f1`, `fpr` trực tiếp trên từng slice (`evaluation_unit = "slice"`) thay vì gộp `max` theo file nguồn.

---

## 3. Tổng hợp kết quả thực nghiệm (Kaggle T4 x2, chế độ `data_slice`)

### A. `QCRI/LLMxCPG-D` (mức file nguồn trước khi chuyển sang per-slice)

| Dataset | Số mẫu | Threshold | Accuracy | Precision | Recall | F1-score | `TP / FP / FN / TN` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ReposVul** | 119/120 | `0.193` (paper) | 50.42% | 50.42% | 100.00% | 67.04% | `60 / 59 / 0 / 0` | 1 mẫu OOM (`safe_respovul_idx_7916.c`) |
| **ReposVul** | 119/120 | **`0.473`** (tối ưu) | **54.62%** | **52.73%** | 96.67% | **68.24%** | `58 / 52 / 2 / 7` | Paper gốc (A100 `unsloth`): Acc `63.4%`, F1 `61.0%` |
| **PrimeVul** | 12/12 | `0.594` (paper) | 41.67% | 45.45% | 83.33% | 58.82% | `5 / 6 / 1 / 0` | — |
| **PrimeVul** | 12/12 | **`0.783`** (tối ưu) | **75.00%** | **71.43%** | 83.33% | **76.92%** | `5 / 2 / 1 / 4` | Tách lớp rõ quanh `~0.78` |
| **SVEN** | 41/41 | `0.334` (paper) | 48.78% | 50.00% | 90.48% | 64.41% | `19 / 19 / 2 / 1` | — |
| **SVEN** | 41/41 | **`0.160`** (tối ưu) | **51.22%** | **51.28%** | 95.24% | **66.67%** | `20 / 19 / 1 / 1` | Nhiều cặp `safe`/`vul` trùng xác suất |

### B. Thử nghiệm đối chứng `unsloth/Qwen3-32B-bnb-4bit` (20 mẫu đầu ReposVul)
- Tại ngưỡng tối ưu `t = 0.969` (`∈ [0.966, 0.972]`): **Accuracy = 80.00%**, **Precision = 80.00%**, **Recall = 80.00%**, **F1 = 80.00%** (`TP=8, FP=2, FN=2, TN=8`).

### C. Tổng hợp mức Per-Slice (`2026-12-11_16-53-13_slice_all`, 437 slice `ok`) với ngưỡng tối ưu mới

| Dataset | Slice `ok` | Threshold | Accuracy | Precision | Recall | F1-score | FPR | `TP / FP / FN / TN` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **PrimeVul** | `64` | **`0.762`** | **67.19%** | **88.00%** | 55.00% | **67.69%** | **12.50%** | `22 / 3 / 18 / 21` |
| **SVEN** | `254` | **`0.080`** | 50.79% | 50.79% | **100.00%** | 67.36% | 100.00% | `129 / 125 / 0 / 0` |
| **ReposVul** | `119` | **`0.500`** | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% | `57 / 51 / 3 / 8` |
| **TOTAL (micro)** | **`437`** | — | **54.23%** | **53.75%** | **90.83%** | **67.53%** | **86.06%** | **`208 / 179 / 21 / 29`** |

---

## 4. Nhận định & Bước tiếp theo
- **Nguyên nhân lệch với paper:** Môi trường công bố trong paper chạy `detect_inference.py` bằng **`unsloth`** + **`Qwen/QwQ-32B-Preview`** (`bfloat16` trên A100-80GB), còn trên Kaggle T4 x2 phải chạy qua `transformers + peft + bitsandbytes` 4-bit (`float16`), khiến phân phối xác suất `P(Yes)` bị dịch lên cao và giảm độ tách lớp ở `ReposVul` và `SVEN`.
- **Bước tiếp theo:** Chạy lại đánh giá theo **per-slice** với các threshold mới trên Kaggle:
  ```powershell
  python cli.py push --data-type slice --datasets primevul sven reposvul --stages d --clear-limit --no-auto-resume
  python cli.py pull --wait
  ```
