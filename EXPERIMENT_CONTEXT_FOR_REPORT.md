# Ngữ cảnh thực nghiệm & Số liệu đầy đủ cho Chương Thực nghiệm (`\label{chap:thuc-nghiem}`)

> **Mục đích file này:** Cung cấp đầy đủ ngữ cảnh kỹ thuật, cấu trúc chương LaTeX và **toàn bộ số liệu thực nghiệm đã xác minh từ code/artifact** (đều tính **thuần theo từng mẫu/slice** giống hệt bài báo gốc `LLMxCPG` và script `inference/detect_inference.py`) để đưa vào Gemini Chat viết/điền hoàn chỉnh chương Thực nghiệm.

---

## 1. Quy tắc viết LaTeX & Thuật ngữ thống nhất (BẮT BUỘC TUÂN THỦ)
1. **Đơn vị đánh giá duy nhất — Per-slice (từng mẫu đầu vào của LLMxCPG-D):**
   - Không đánh giá hay tạo bảng theo mức tệp nguồn (`tab:source-level-results`, `tab:source-level-metrics`, `tab:matched-source-comparison` **đều bỏ**).
   - Bỏ cột `Mức` / `Đơn vị` trong `tab:cwe-results`, `tab:threshold-calibration`, `tab:pkco25-breakdown`. Mọi bảng đều đánh giá trực tiếp trên từng mẫu kiểm thử (code slice).
2. **Văn phong & Thuật ngữ tiếng Việt đồng bộ paper gốc:**
   - Tránh từ gượng kiểu *"lát mã"*, *"tổng lát"*, *"lát có sẵn"*.
   - Dùng thống nhất: **"mẫu"** / **"mẫu kiểm thử"** (cho từng slice đưa vào D), **"slice"** (khi nói kỹ thuật cắt lát CPG/Joern), **"Dữ liệu đã cắt lát"** (cho chế độ `data_slice`), **"Mã nguồn gốc"** (cho chế độ `data_original`), **"tệp nguồn"** (khi đếm số file đầu vào của Q/Joern).
3. **Các điểm sự thật (factual) quan trọng để không viết mâu thuẫn:**
   - **Không có FormAI trong repo:** `data/data_original/` và `data/data_slice/` không có tệp FormAI nào. Chỉ giữ FormAI ở bảng mốc paper (`tab:paper-reference-results`, `tab:slicing-paper-comparison`) với ghi chú *"Không có dữ liệu trong repo"*.
   - **Giải thích cơ chế nhiều slice từ 1 tệp nguồn:** Trong `QCRI/llmxcpg/queries/construct_slice.py`, tác giả đặt `max_paths_per_sample = 10` và xuất mỗi đường luồng thành 1 mẫu mà không khử trùng lặp → `PrimeVul` có `80` mẫu từ `12` tệp nguồn (`33` nội dung duy nhất), `SVEN` có `254` mẫu từ `41` tệp nguồn (`74` nội dung duy nhất), còn `ReposVul` giữ tỷ lệ `1–1` (`120` mẫu / `120` tệp). Table 1 & Table 3 của bài báo đếm trực tiếp trên số mẫu sau cắt lát này (`PrimeVul`: `Acc = 58/80 = 0.7250`, `Rec = 18/40 = 0.45`).
   - **Khác biệt của tập SVEN trong repo:** `sven_test.json` chỉ có **`254` mẫu thuộc 3 CWE** (`CWE-416: 93`, `CWE-125: 91`, `CWE-190: 70`), **chưa có `CWE-787`** và bằng khoảng 1/2 bản `518` mẫu trong Table 1 bài báo.
   - **PKCO-25 (`data/data_slice/pkco25_test.json`):** Tổng **`138` mẫu** (`69 VULNERABLE / 69 BENIGN`, `36` CVE, 95% là `torvalds/linux`), gồm **`114` mẫu `RealWorld`** (khớp con số `114` mẫu trong Mục 4.4.2 của paper) và **`24` mẫu `CVE2025`**. Ngưỡng mặc định công bố trong `QCRI/llmxcpg/inference/detect_inference.py` là **`0.320`**. Tập này đã chạy đủ `138/138` trên Kaggle T4 x2 (`1193.5s`, `0` lỗi); số liệu xác suất dưới đây được trích nguyên từ log stdout của lần chạy Kaggle đó (chưa pull được zip về do `api.kaggle.com` timeout).
   - **PKCO-26 (hai phiên bản mở rộng sau mốc cutoff `12/05/2025` theo ngày `published` trên NVD):**
     - **`PKCO-26 v1 (full-file)`:** thu thập nguyên tệp chứa commit sửa lỗi (lẫn `.c`/`.cpp`, trung bình `818` dòng/tệp, chỉ GitHub trực tiếp, không có Linux) → coverage cắt lát chỉ `16/80` (`20.0%`), `3` lỗi OOM ở D, mất `22,542.85s` ở Q.
     - **`PKCO-26 v3 (thuần C + ngữ cảnh liên hàm + Linux mirror)`:** khắc phục nút thắt v1 bằng cách chỉ lấy tệp `.c`, trích hàm sửa lỗi + tối đa 1–2 hàm `caller`/`callee` trong cùng tệp (`16–219` dòng, TB `99.49` dòng), ánh xạ thêm `git.kernel.org` → `github.com/torvalds/linux`. Tổng `40` cặp (`80` tệp), `17` dự án (`22` cặp Linux + `18` cặp OSS C khác), `32/40` cặp có ngữ cảnh liên hàm, phủ `8/9` CWE bộ nhớ (`CWE-787, 190, 415, 416, 125, 122, 120, 121`). Coverage tăng lên `30/80` (`37.5%`), `0` lỗi OOM ở D. *(Lưu ý nhỏ: có `CVE-2022-50167` là bản vá Linux được NVD công bố ngày `2025-06-18` nên nằm trong cửa sổ lọc `published > 2025-05-12`).*
   - **Chế độ `Mã nguồn gốc` cho `PrimeVul`, `SVEN`, `ReposVul`:** chưa chạy chuỗi `Q → Joern → D` mới cho 3 tập này (chỉ chạy chế độ `Dữ liệu đã cắt lát` trực tiếp trên Stage D và chạy full `Q → Joern → D` cho `PKCO-26`). Trong báo cáo, cần ghi rõ điều này thay vì để `--` gây hiểu nhầm.
   - **Môi trường phần cứng & lượng tử hóa:** Kaggle `2x NVIDIA Tesla T4` (15 GiB/GPU), `Java 21`, `Joern 4.0.408`, tải `QCRI/LLMxCPG-Q` (rev `1f48ab60420d90277207394f1254d27d3375b07e`) và `QCRI/LLMxCPG-D` (rev `91e6c0d0e8ea645047c237166b1403262d116a92`, base `Qwen/QwQ-32B-Preview` rev `8827dd400f326edcaabd655a8559f9da89f2a6e4`) ở dạng **4-bit NF4 + `float16`** qua `transformers + peft + bitsandbytes` (khác với `16-bit bfloat16 + Unsloth` trên `A100-80GB` trong bài báo gốc).

---

## 2. Kiểm kê các bộ dữ liệu trong repository (`tab:dataset-inventory`, `tab:dataset-mode-coverage`)

| Bộ dữ liệu | Tệp dữ liệu trong repo | Số tệp nguồn (`data_original`) | Số mẫu (`data_slice`) | Nội dung duy nhất | Phân bố lớp (`data_slice` hoặc `pkco26`) | Nhóm CWE |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **PrimeVul** | `data/data_slice/primevul_test.json` | 12 | 80 | 33 | {'BENIGN': 40, 'VULNERABLE': 40} | {'CWE-190': 20, 'CWE-415': 20, 'CWE-416': 20, 'CWE-125': 20} |
| **SVEN** | `data/data_slice/sven_test.json` | 41 | 254 | 74 | {'VULNERABLE': 129, 'BENIGN': 125} | {'CWE-416': 93, 'CWE-190': 70, 'CWE-125': 91} |
| **ReposVul** | `data/data_slice/reposvul_test_sliced.json` | 120 | 120 | 116 | {'Yes': 60, 'No': 60} | {'CWE-190': 7, 'CWE-125': 32, 'CWE-119': 38, 'CWE-120': 7, 'CWE-415': 7, 'CWE-416': 25, 'CWE-122': 2, 'CWE-121': 2} |
| **PKCO-25** | `data/data_slice/pkco25_test.json` | Không có | 138 | 82 | {'VULNERABLE': 69, 'BENIGN': 69} | {'CWE-416': 77, 'CWE-190': 13, 'CWE-125': 33, 'N/A': 15} |
| **PKCO-26 (v3)** | `data/data_original/pkco_test.json` | 80 | Xuất sau Q+Joern | 80 | {'VULNERABLE': 40, 'BENIGN': 40} | {'CWE-416': 10, 'CWE-125': 8, 'CWE-787': 18, 'CWE-190': 14, 'CWE-415': 12, 'CWE-121': 4, 'CWE-122': 8, 'CWE-120': 6} |

- **ReposVul xung đột nhãn:** trong `data/data_slice/reposvul_test_sliced.json` (`120` mẫu) có `116` nội dung code duy nhất, trong đó **`3` nhóm (`7` mẫu)** bị trùng nội dung nhưng khác nhãn (`VULN` vs `BENIGN`).
- **PKCO-26 v3 metadata (`data/pkco26_metadata.json`):** `40` cặp (`80` tệp `.c`), `17` dự án (`22` cặp `torvalds/linux`, `18` cặp từ 16 dự án khác), `32/40` cặp có ngữ cảnh liên hàm, `LOC min=16, avg=99.49, max=219`, `ký tự avg=2770.57`, khoảng ngày NVD `published`: `2025-05-16` → `2026-12-10`.

---

## 3. Kết quả phân loại tổng thể & Đối chiếu Paper (`tab:paper-reference-results`, `tab:slice-level-results`, `tab:slice-level-metrics`, `tab:threshold-results`, `tab:threshold-calibration`)

### 3.1 Mốc bài báo công bố (`QCRI/llmxcpg` trên A100-80GB, 16-bit Unsloth)
| Dataset | Phạm vi bài báo | Ngưỡng `γ_paper` | Accuracy | Precision | Recall | F1-score | Ghi chú phạm vi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| FormAI | Phạm vi hàm | `0.547` | `81.46%` | `80.97%` | `80.54%` | `80.75%` | Không có dữ liệu trong repo |
| PrimeVul | Phạm vi hàm | `0.594` | `72.50%` | `100.00%` | `45.00%` | `62.06%` | Khớp `80` mẫu trong repo |
| SVEN | Phạm vi hàm | `0.334` | `60.20%` | `55.90%` | `95.34%` | `70.48%` | Repo chỉ có `254/518` mẫu (3 CWE) |
| ReposVul | Phạm vi dự án | `0.193` *(repo: `0.307`)* | `63.40%` | `54.20%` | `70.00%` | `61.00%` | Khớp `120` mẫu trong repo |
| PKCO-25 | Phạm vi dự án | `0.320` | `60.00%` | `59.20%` | `64.40%` | `61.70%` | Bài báo ghi `114` mẫu (RealWorld) |

### 3.2 Kết quả tái lập & mở rộng trên Kaggle T4 x2 (4-bit NF4 + float16, Per-Slice)

| Lượt chạy / Tập dữ liệu | Tổng mẫu | OK | Gap | Cov. | `ROC-AUC` | `γ` đánh giá | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PrimeVul (D)** | 80 | 64 | 16 | 80.00% | 0.6042 | γ Paper = 0.594 | 30 / 24 / 10 / 0 | 46.88% | 55.56% | 75.00% | 63.83% | 100.00% |
|  |  |  |  |  |  | γ Repo = 0.762 | 22 / 3 / 18 / 21 | 67.19% | 88.00% | 55.00% | 67.69% | 12.50% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.750 | 22 / 3 / 18 / 21 | 67.19% | 88.00% | 55.00% | 67.69% | 12.50% |
|  |  |  |  |  |  | γ* Opt-F1 = 0.095 | 40 / 24 / 0 / 0 | 62.50% | 62.50% | 100.00% | 76.92% | 100.00% |
| **SVEN (D)** | 254 | 254 | 0 | 100.00% | 0.3768 | γ Paper = 0.334 | 107 / 115 / 22 / 10 | 46.06% | 48.20% | 82.95% | 60.97% | 92.00% |
|  |  |  |  |  |  | γ Repo = 0.080 | 129 / 125 / 0 / 0 | 50.79% | 50.79% | 100.00% | 67.36% | 100.00% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.109 | 129 / 125 / 0 / 0 | 50.79% | 50.79% | 100.00% | 67.36% | 100.00% |
| **ReposVul (D, slice_all)** | 120 | 119 | 1 | 99.17% | 0.5213 | γ Paper = 0.193 | 60 / 59 / 0 / 0 | 50.42% | 50.42% | 100.00% | 67.04% | 100.00% |
|  |  |  |  |  |  | γ Repo = 0.500 | 57 / 51 / 3 / 8 | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.493 | 57 / 51 / 3 / 8 | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% |
| **ReposVul (D, slice_reposvul)** | 120 | 119 | 1 | 99.17% | 0.5209 | γ Paper = 0.193 | 60 / 59 / 0 / 0 | 50.42% | 50.42% | 100.00% | 67.04% | 100.00% |
|  |  |  |  |  |  | γ Repo = 0.500 | 57 / 51 / 3 / 8 | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.473 | 58 / 52 / 2 / 7 | 54.62% | 52.73% | 96.67% | 68.24% | 88.14% |
| **PKCO-25 Full (D)** | 138 | 138 | 0 | 100.00% | 0.3752 | γ Paper = 0.320 | 68 / 69 / 1 / 0 | 49.28% | 49.64% | 98.55% | 66.02% | 100.00% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.281 | 69 / 69 / 0 / 0 | 50.00% | 50.00% | 100.00% | 66.67% | 100.00% |
| **PKCO-25 RealWorld (114)** | 114 | 114 | 0 | 100.00% | 0.4238 | γ Paper = 0.320 | 45 / 69 / 0 / 0 | 39.47% | 39.47% | 100.00% | 56.60% | 100.00% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.875 | 0 / 0 / 45 / 69 | 60.53% | 0.00% | 0.00% | 0.00% | 0.00% |
|  |  |  |  |  |  | γ* Opt-F1 = 0.320 | 45 / 69 / 0 / 0 | 39.47% | 39.47% | 100.00% | 56.60% | 100.00% |
| **PKCO-25 CVE2025 (24)** | 24 | 24 | 0 | 100.00% | N/A | γ Paper = 0.320 | 23 / 0 / 1 / 0 | 95.83% | 100.00% | 95.83% | 97.87% | N/A |
|  |  |  |  |  |  | γ* Opt-Acc = 0.281 | 24 / 0 / 0 / 0 | 100.00% | 100.00% | 100.00% | 100.00% | N/A |
| **PKCO-26 v1 (Q->Joern->D)** | 86 | 86 | 0 | 100.00% | 0.5822 | γ Paper = 0.320 | 34 / 44 / 4 / 4 | 44.19% | 43.59% | 89.47% | 58.62% | 91.67% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.767 | 18 / 12 / 20 / 36 | 62.79% | 60.00% | 47.37% | 52.94% | 25.00% |
|  |  |  |  |  |  | γ* Opt-F1 = 0.220 | 38 / 48 / 0 / 0 | 44.19% | 44.19% | 100.00% | 61.29% | 100.00% |
| **PKCO-26 v3 (Q->Joern->D)** | 55 | 55 | 0 | 100.00% | 0.4181 | γ Paper = 0.320 | 18 / 35 / 1 / 1 | 34.55% | 33.96% | 94.74% | 50.00% | 97.22% |
|  |  |  |  |  |  | γ* Opt-Acc = 0.836 | 1 / 0 / 18 / 36 | 67.27% | 100.00% | 5.26% | 10.00% | 0.00% |
|  |  |  |  |  |  | γ* Opt-F1 = 0.287 | 19 / 36 / 0 / 0 | 34.55% | 34.55% | 100.00% | 51.35% | 100.00% |
| **Tổng hợp micro (PrimeVul + SVEN + ReposVul + PKCO-25 + PKCO-26 v3)** | 647 | 630 | 17 | 97.37% | — | γ Paper | 283 / 302 / 34 / 11 | 46.67% | 48.38% | 89.27% | 62.75% | 96.49% |
| **Tổng hợp micro (như trên)** | 647 | 630 | 17 | 97.37% | — | γ Repo | 294 / 283 / 23 / 30 | 51.43% | 50.95% | 92.74% | 65.77% | 90.42% |

*Lưu ý: Trong `2026-12-11_16-53-13_slice_all`, cấu hình chạy dùng ngưỡng `threshold = 0.783` (PrimeVul), `0.334` (SVEN), `0.500` (ReposVul) trước khi cập nhật `0.762 / 0.080 / 0.500` ở lần đồng bộ sau; vì logits & `P(Yes)` không đổi theo ngưỡng, bảng trên đã tính lại chính xác theo từng ngưỡng `γ Paper`, `γ Repo` và `γ*` từ xác suất thô lưu trong `slice_predictions.json`.*

### 3.3 Phân rã PKCO-25 và PKCO-26 (`tab:pkco25-breakdown`) & Hiệu chỉnh 20 mẫu trên PKCO-25

- **Hiệu chỉnh 20 mẫu ngẫu nhiên (`10V + 10B`, `seed=42`) trên PKCO-25:** chọn được `γ* = 0.704` → trên `20` mẫu cal đạt `Acc = 70.00%`, trên `118` mẫu held-out đạt `Acc = 38.98%` (`F1 = 35.71%`, `TP/FP/FN/TN = 20/33/39/26`), trên toàn bộ `138` mẫu đạt `Acc = 43.48%` (`F1 = 40.00%`, `TP/FP/FN/TN = 26/35/43/34`).
- **Độ ổn định qua 50 seed (20 mẫu/seed):** `γ* = 0.537 ± 0.202` (trung vị `0.594`); Held-out 118: `Acc = 45.19% ± 3.59%`; Toàn tập 138: `Acc = 46.65% ± 2.46%`.

| Phân nhóm | Tổng mẫu | OK | Cov. | TP / FP / FN / TN (`γ=0.320`) | Acc (`γ=0.320`) | TP / FP / FN / TN (`γ*_Acc`) | Acc (`γ*_Acc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PKCO-25 -- RealWorld | 114 | 114 | 100.00% | 45/69/0/0 | 39.47% | 45/69/0/0 (`0.281`) | 39.47% |
| PKCO-25 -- CVE2025 | 24 | 24 | 100.00% | 23/0/1/0 | 95.83% | 7/0/17/0 (`0.703`) | 29.17% |
| PKCO-25 -- Tổng hợp | 138 | 138 | 100.00% | 68/69/1/0 | 49.28% | 69/69/0/0 (`0.281`) | 50.00% |
| PKCO-26 v3 -- Trước sửa (VULN) | 19 | 19 | 100.00% | 18/0/1/0 | 94.74% | 1/0/18/0 (`0.836`) | 5.26% |
| PKCO-26 v3 -- Sau sửa (BENIGN) | 36 | 36 | 100.00% | 0/35/0/1 | 2.78% | 0/0/0/36 (`0.836`) | 100.00% |
| PKCO-26 v3 -- Tổng hợp | 55 | 55 | 100.00% | 18/35/1/1 | 34.55% | 1/0/18/36 (`0.836`) | 67.27% |
| PKCO-26 v1 -- Trước sửa (VULN) | 38 | 38 | 100.00% | 34/0/4/0 | 89.47% | 18/0/20/0 (`0.767`) | 47.37% |
| PKCO-26 v1 -- Sau sửa (BENIGN) | 48 | 48 | 100.00% | 0/44/0/4 | 8.33% | 0/12/0/36 (`0.767`) | 75.00% |
| PKCO-26 v1 -- Tổng hợp | 86 | 86 | 100.00% | 34/44/4/4 | 44.19% | 18/12/20/36 (`0.767`) | 62.79% |

---

## 4. Trạng thái pipeline, Thời gian & Hiệu quả cắt lát (`tab:pipeline-stage-results`, `tab:slicing-results`, `tab:slicing-paper-comparison`)

| Bộ dữ liệu (Lượt chạy) | Chế độ | Đầu vào | Q OK / Lỗi | Joern OK / Lỗi | Không path (`no_paths`) | D OK / Lỗi (mẫu) | Thời gian Q / Joern / D (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKCO-26 v3** | Mã nguồn gốc | `80` tệp | `64` / `16` | `64` / `0` | `34` | `55` / `0` tệp (`0` lỗi mẫu) | `7225.25` / `3.24` / `470.13` |
| **PKCO-26 v1** | Mã nguồn gốc | `80` tệp | `56` / `24` | `56` / `0` | `37` | `86` / `3` tệp (OOM) | `22542.85` / `6.37` / `734.54` |
| **PrimeVul** | Dữ liệu đã cắt lát | `80` mẫu (`12` tệp) | K/A | K/A | K/A | `64` / `16` mẫu | — / — / `500.13` |
| **SVEN** | Dữ liệu đã cắt lát | `254` mẫu (`41` tệp) | K/A | K/A | K/A | `254` / `0` mẫu | — / — / `1370.56` |
| **ReposVul** | Dữ liệu đã cắt lát | `120` mẫu (`120` tệp) | K/A | K/A | K/A | `119` / `1` mẫu | — / — / `780.99` |
| **ReposVul** (`slice_reposvul`) | Dữ liệu đã cắt lát | `120` mẫu | K/A | K/A | K/A | `119` / `1` mẫu (OOM) | — / — / `928.27` |
| **PKCO-25** (`slice_pkco25`) | Dữ liệu đã cắt lát | `138` mẫu | K/A | K/A | K/A | `138` / `0` mẫu | — / — / `1193.5` |

### 4.1 Mức thu gọn mã nguồn (`tab:slicing-results` & `tab:slicing-paper-comparison`)

| Dataset | Nguồn số liệu | Số mẫu cắt được | LOC gốc TB | LOC slice TB | Giảm LOC (`R_LOC`) | Giảm ký tự | Paper công bố (`Giảm kích thước`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKCO-26 v3** | Thực chạy Q+Joern (`16-46-05`) | `55` (từ `30/80` tệp) | `94.2` | `27.25` | **`71.07%`** | `69.39%` | Không có |
| **PKCO-26 v1** | Thực chạy Q+Joern (`09-33-38`) | `305` (từ `19/80` tệp qua Joern) | `856.7` | `180.2` | **`78.97%`** | `81.13%` | Không có |
| **PrimeVul** | So khớp `data_original` vs `data_slice` gốc | `80` | `170.31` | `64.24` | `62.28%` | `55.76%` | `67.84%` |
| **SVEN** | So khớp `data_original` vs `data_slice` gốc | `254` | `98.46` | `35.7` | `63.74%` | `60.10%` | `70.22%` |
| **ReposVul** | So khớp `data_original` vs `data_slice` gốc | `120` | `657.75` | `53.95` | `91.80%` | `90.82%` | `90.93%` |

*Lưu ý: Chỉ **PKCO-26 v1/v3** là số liệu thu được từ việc tự chạy Q+Joern trên Kaggle; 3 dòng cuối là phép đo kiểm kê trên cặp dữ liệu `data_original` / `data_slice` có sẵn từ repo gốc.*

---

## 5. Phân tích hiệu năng theo CWE (`tab:cwe-results` — Per-Slice, không có cột Mức)

| Dataset | CWE | N (OK) | Ngưỡng `γ` | TP / FP / FN / TN | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PrimeVul (D) | `CWE-190` | 20 | Paper (`0.594`) | 10/10/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| PrimeVul (D) | `CWE-190` | 20 | Opt (`0.750`) | 9/2/1/8 | 85.00% | 81.82% | 90.00% | 85.71% |
| PrimeVul (D) | `CWE-415` | 20 | Paper (`0.594`) | 10/10/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| PrimeVul (D) | `CWE-415` | 20 | Opt (`0.750`) | 10/1/0/9 | 95.00% | 90.91% | 100.00% | 95.24% |
| PrimeVul (D) | `CWE-416` | 14 | Paper (`0.594`) | 0/4/10/0 | 0.00% | 0.00% | 0.00% | 0.00% |
| PrimeVul (D) | `CWE-416` | 14 | Opt (`0.750`) | 0/0/10/4 | 28.57% | 0.00% | 0.00% | 0.00% |
| PrimeVul (D) | `CWE-125` | 10 | Paper (`0.594`) | 10/0/0/0 | 100.00% | 100.00% | 100.00% | 100.00% |
| PrimeVul (D) | `CWE-125` | 10 | Opt (`0.750`) | 3/0/7/0 | 30.00% | 100.00% | 30.00% | 46.15% |
| SVEN (D) | `CWE-416` | 93 | Paper (`0.334`) | 35/49/9/0 | 37.63% | 41.67% | 79.55% | 54.69% |
| SVEN (D) | `CWE-125` | 91 | Paper (`0.334`) | 37/31/13/10 | 51.65% | 54.41% | 74.00% | 62.71% |
| SVEN (D) | `CWE-190` | 70 | Paper (`0.334`) | 35/35/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| ReposVul (D, slice_all) | `CWE-119` | 38 | Paper (`0.193`) | 19/19/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| ReposVul (D, slice_all) | `CWE-119` | 38 | Opt (`0.493`) | 18/15/1/4 | 57.89% | 54.55% | 94.74% | 69.23% |
| ReposVul (D, slice_all) | `CWE-125` | 32 | Paper (`0.193`) | 13/19/0/0 | 40.62% | 40.62% | 100.00% | 57.78% |
| ReposVul (D, slice_all) | `CWE-125` | 32 | Opt (`0.493`) | 13/18/0/1 | 43.75% | 41.94% | 100.00% | 59.09% |
| ReposVul (D, slice_all) | `CWE-416` | 24 | Paper (`0.193`) | 13/11/0/0 | 54.17% | 54.17% | 100.00% | 70.27% |
| ReposVul (D, slice_all) | `CWE-416` | 24 | Opt (`0.493`) | 13/11/0/0 | 54.17% | 54.17% | 100.00% | 70.27% |
| ReposVul (D, slice_all) | `CWE-120` | 7 | Paper (`0.193`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| ReposVul (D, slice_all) | `CWE-120` | 7 | Opt (`0.493`) | 4/1/0/2 | 85.71% | 80.00% | 100.00% | 88.89% |
| ReposVul (D, slice_all) | `CWE-190` | 7 | Paper (`0.193`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| ReposVul (D, slice_all) | `CWE-190` | 7 | Opt (`0.493`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| ReposVul (D, slice_all) | `CWE-415` | 7 | Paper (`0.193`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| ReposVul (D, slice_all) | `CWE-415` | 7 | Opt (`0.493`) | 3/2/1/1 | 57.14% | 60.00% | 75.00% | 66.67% |
| ReposVul (D, slice_all) | `CWE-121` | 2 | Paper (`0.193`) | 1/1/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| ReposVul (D, slice_all) | `CWE-121` | 2 | Opt (`0.493`) | 1/1/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| ReposVul (D, slice_all) | `CWE-122` | 2 | Paper (`0.193`) | 2/0/0/0 | 100.00% | 100.00% | 100.00% | 100.00% |
| ReposVul (D, slice_all) | `CWE-122` | 2 | Opt (`0.493`) | 1/0/1/0 | 50.00% | 100.00% | 50.00% | 66.67% |
| PKCO-25 Full (D) | `CWE-416` | 77 | Paper/Repo (`0.320`) | 35/42/0/0 | 45.45% | 45.45% | 100.00% | 62.50% |
| PKCO-25 Full (D) | `CWE-416` | 77 | Cal20 (`0.704`) | 20/19/15/23 | 55.84% | 51.28% | 57.14% | 54.05% |
| PKCO-25 Full (D) | `CWE-125` | 33 | Paper/Repo (`0.320`) | 15/18/0/0 | 45.45% | 45.45% | 100.00% | 62.50% |
| PKCO-25 Full (D) | `CWE-125` | 33 | Cal20 (`0.704`) | 1/8/14/10 | 33.33% | 11.11% | 6.67% | 8.33% |
| PKCO-25 Full (D) | `N/A` | 15 | Paper/Repo (`0.320`) | 14/0/1/0 | 93.33% | 100.00% | 93.33% | 96.55% |
| PKCO-25 Full (D) | `N/A` | 15 | Cal20 (`0.704`) | 4/0/11/0 | 26.67% | 100.00% | 26.67% | 42.11% |
| PKCO-25 Full (D) | `CWE-190` | 13 | Paper/Repo (`0.320`) | 4/9/0/0 | 30.77% | 30.77% | 100.00% | 47.06% |
| PKCO-25 Full (D) | `CWE-190` | 13 | Cal20 (`0.704`) | 1/8/3/1 | 15.38% | 11.11% | 25.00% | 15.38% |
| PKCO-26 v3 | `CWE-415` | 13 | Paper/Repo (`0.320`) | 5/8/0/0 | 38.46% | 38.46% | 100.00% | 55.56% |
| PKCO-26 v3 | `CWE-415` | 13 | Opt (`0.836`) | 1/0/4/8 | 69.23% | 100.00% | 20.00% | 33.33% |
| PKCO-26 v3 | `CWE-125` | 12 | Paper/Repo (`0.320`) | 0/12/0/0 | 0.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-125` | 12 | Opt (`0.836`) | 0/0/0/12 | 100.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-787` | 10 | Paper/Repo (`0.320`) | 4/6/0/0 | 40.00% | 40.00% | 100.00% | 57.14% |
| PKCO-26 v3 | `CWE-787` | 10 | Opt (`0.836`) | 0/0/4/6 | 60.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-190` | 7 | Paper/Repo (`0.320`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| PKCO-26 v3 | `CWE-190` | 7 | Opt (`0.836`) | 0/0/4/3 | 42.86% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-416` | 7 | Paper/Repo (`0.320`) | 4/3/0/0 | 57.14% | 57.14% | 100.00% | 72.73% |
| PKCO-26 v3 | `CWE-416` | 7 | Opt (`0.836`) | 0/0/4/3 | 42.86% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-122` | 3 | Paper/Repo (`0.320`) | 0/2/1/0 | 0.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-122` | 3 | Opt (`0.836`) | 0/0/1/2 | 66.67% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-120` | 2 | Paper/Repo (`0.320`) | 1/1/0/0 | 50.00% | 50.00% | 100.00% | 66.67% |
| PKCO-26 v3 | `CWE-120` | 2 | Opt (`0.836`) | 0/0/1/1 | 50.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-121` | 1 | Paper/Repo (`0.320`) | 0/0/0/1 | 100.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v3 | `CWE-121` | 1 | Opt (`0.836`) | 0/0/0/1 | 100.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v1 | `CWE-787` | 36 | Paper/Repo (`0.320`) | 21/15/0/0 | 58.33% | 58.33% | 100.00% | 73.68% |
| PKCO-26 v1 | `CWE-787` | 36 | Opt (`0.767`) | 16/9/5/6 | 61.11% | 64.00% | 76.19% | 69.57% |
| PKCO-26 v1 | `CWE-125` | 23 | Paper/Repo (`0.320`) | 2/21/0/0 | 8.70% | 8.70% | 100.00% | 16.00% |
| PKCO-26 v1 | `CWE-125` | 23 | Opt (`0.767`) | 1/0/1/21 | 95.65% | 100.00% | 50.00% | 66.67% |
| PKCO-26 v1 | `CWE-190` | 18 | Paper/Repo (`0.320`) | 5/5/4/4 | 50.00% | 50.00% | 55.56% | 52.63% |
| PKCO-26 v1 | `CWE-190` | 18 | Opt (`0.767`) | 0/0/9/9 | 50.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v1 | `CWE-415` | 6 | Paper/Repo (`0.320`) | 6/0/0/0 | 100.00% | 100.00% | 100.00% | 100.00% |
| PKCO-26 v1 | `CWE-415` | 6 | Opt (`0.767`) | 1/0/5/0 | 16.67% | 100.00% | 16.67% | 28.57% |
| PKCO-26 v1 | `CWE-121` | 3 | Paper/Repo (`0.320`) | 0/3/0/0 | 0.00% | 0.00% | 0.00% | 0.00% |
| PKCO-26 v1 | `CWE-121` | 3 | Opt (`0.767`) | 0/3/0/0 | 0.00% | 0.00% | 0.00% | 0.00% |

---

## 6. Độ nhạy với xung đột nhãn trong ReposVul (`tab:label-conflict-results`)

- Bộ `ReposVul` (`120` mẫu) có **`3` nhóm mã trùng lặp nhưng trái nhãn (`7` mẫu bị gắn cờ `label_conflict = True`)**; sau khi trừ `1` mẫu lỗi OOM ở giai đoạn D (`119` mẫu hợp lệ), cả `7` mẫu xung đột đều nằm trong `119` mẫu hợp lệ, còn lại **`112` mẫu không xung đột**.

| Phạm vi | Mẫu xung đột loại bỏ | N (gốc) | OK | Ngưỡng `γ` | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Toàn bộ mẫu | 0 | 120 | 119 | 0.193 (Paper) | 60/59/0/0 | 50.42% | 50.42% | 100.00% | 67.04% | 100.00% |
| Toàn bộ mẫu | 0 | 120 | 119 | 0.493 (Opt-Acc) | 57/51/3/8 | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% |
| Toàn bộ mẫu | 0 | 120 | 119 | 0.500 (Repo) | 57/51/3/8 | 54.62% | 52.78% | 95.00% | 67.86% | 86.44% |
| Không xung đột | 7 | 113 | 112 | 0.193 (Paper) | 57/55/0/0 | 50.89% | 50.89% | 100.00% | 67.46% | 100.00% |
| Không xung đột | 7 | 113 | 112 | 0.493 (Opt-Acc) | 55/48/2/7 | 55.36% | 53.40% | 96.49% | 68.75% | 87.27% |
| Không xung đột | 7 | 113 | 112 | 0.500 (Repo) | 55/48/2/7 | 55.36% | 53.40% | 96.49% | 68.75% | 87.27% |

---

## 7. Phân tích độ phức tạp mã nguồn (`tab:complexity-statistics`, `tab:complexity-bin-results`)

*Đo bằng `src/paper_metrics.py::measure_c_complexity()` trên nội dung mã nguồn của từng mẫu hợp lệ sau khi gỡ wrapper `### Source Code:`.*

| Dataset | Số mẫu OK | `LOC TB (min--max)` | `CC TB (min--max)` | `Functions TB` | `Branches TB` | `Nesting TB (max)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PrimeVul (D)** | 64 | 30.8 (3--115) | 9.3 (1--37) | 0.19 (max 1) | 7.2 (max 31) | 1.70 (max 6) |
| **SVEN (D)** | 254 | 35.7 (2--105) | 11.5 (1--38) | 0.24 (max 1) | 8.8 (max 30) | 1.71 (max 10) |
| **ReposVul (D, slice_all)** | 119 | 52.4 (2--304) | 18.2 (1--125) | 0.53 (max 14) | 13.5 (max 80) | 2.76 (max 23) |
| **PKCO-25 Full (D)** | 138 | 64.2 (1--190) | 17.4 (1--55) | 0.18 (max 2) | 13.5 (max 40) | 2.83 (max 9) |
| **PKCO-26 v3** | 55 | 27.3 (2--78) | 6.6 (1--17) | 0.47 (max 2) | 4.8 (max 14) | 1.67 (max 6) |
| **PKCO-26 v1** | 86 | 39.2 (4--251) | 14.0 (1--102) | 0.49 (max 6) | 10.2 (max 69) | 2.28 (max 11) |

### 7.1 Hiệu năng phân loại theo các khoảng độ phức tạp (`tab:complexity-bin-results`)

| Dataset (`γ` dùng) | Khoảng đặc trưng | N (OK) | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PrimeVul (D) (`0.750`) | LOC <= 250 | 64 | 22/3/18/21 | 67.19% | 88.00% | 55.00% | 67.69% | 12.50% |
| PrimeVul (D) (`0.750`) | CC <= 50 | 64 | 22/3/18/21 | 67.19% | 88.00% | 55.00% | 67.69% | 12.50% |
| PrimeVul (D) (`0.750`) | Nesting <= 7 | 64 | 22/3/18/21 | 67.19% | 88.00% | 55.00% | 67.69% | 12.50% |
| SVEN (D) (`0.334`) | LOC <= 250 | 254 | 107/115/22/10 | 46.06% | 48.20% | 82.95% | 60.97% | 92.00% |
| SVEN (D) (`0.334`) | CC <= 50 | 254 | 107/115/22/10 | 46.06% | 48.20% | 82.95% | 60.97% | 92.00% |
| SVEN (D) (`0.334`) | Nesting <= 7 | 238 | 107/99/22/10 | 49.16% | 51.94% | 82.95% | 63.88% | 90.83% |
| SVEN (D) (`0.334`) | Nesting > 7 | 16 | 0/16/0/0 | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% |
| ReposVul (D, slice_all) (`0.493`) | LOC <= 250 | 117 | 56/50/3/8 | 54.70% | 52.83% | 94.92% | 67.88% | 86.21% |
| ReposVul (D, slice_all) (`0.493`) | LOC 251--700 | 2 | 1/1/0/0 | 50.00% | 50.00% | 100.00% | 66.67% | 100.00% |
| ReposVul (D, slice_all) (`0.493`) | CC <= 50 | 109 | 51/47/3/8 | 54.13% | 52.04% | 94.44% | 67.11% | 85.45% |
| ReposVul (D, slice_all) (`0.493`) | CC 51--115 | 9 | 6/3/0/0 | 66.67% | 66.67% | 100.00% | 80.00% | 100.00% |
| ReposVul (D, slice_all) (`0.493`) | CC > 115 | 1 | 0/1/0/0 | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% |
| ReposVul (D, slice_all) (`0.493`) | Nesting <= 7 | 107 | 50/46/3/8 | 54.21% | 52.08% | 94.34% | 67.11% | 85.19% |
| ReposVul (D, slice_all) (`0.493`) | Nesting > 7 | 12 | 7/5/0/0 | 58.33% | 58.33% | 100.00% | 73.68% | 100.00% |
| PKCO-25 Full (D) (`0.320`) | LOC <= 250 | 138 | 68/69/1/0 | 49.28% | 49.64% | 98.55% | 66.02% | 100.00% |
| PKCO-25 Full (D) (`0.320`) | CC <= 50 | 132 | 65/66/1/0 | 49.24% | 49.62% | 98.48% | 65.99% | 100.00% |
| PKCO-25 Full (D) (`0.320`) | CC 51--115 | 6 | 3/3/0/0 | 50.00% | 50.00% | 100.00% | 66.67% | 100.00% |
| PKCO-25 Full (D) (`0.320`) | Nesting <= 7 | 121 | 62/58/1/0 | 51.24% | 51.67% | 98.41% | 67.76% | 100.00% |
| PKCO-25 Full (D) (`0.320`) | Nesting > 7 | 17 | 6/11/0/0 | 35.29% | 35.29% | 100.00% | 52.17% | 100.00% |
| PKCO-26 v3 (`0.320`) | LOC <= 250 | 55 | 18/35/1/1 | 34.55% | 33.96% | 94.74% | 50.00% | 97.22% |
| PKCO-26 v3 (`0.320`) | CC <= 50 | 55 | 18/35/1/1 | 34.55% | 33.96% | 94.74% | 50.00% | 97.22% |
| PKCO-26 v3 (`0.320`) | Nesting <= 7 | 55 | 18/35/1/1 | 34.55% | 33.96% | 94.74% | 50.00% | 97.22% |
| PKCO-26 v1 (`0.767`) | LOC <= 250 | 84 | 16/12/20/36 | 61.90% | 57.14% | 44.44% | 50.00% | 25.00% |
| PKCO-26 v1 (`0.767`) | LOC 251--700 | 2 | 2/0/0/0 | 100.00% | 100.00% | 100.00% | 100.00% | N/A |
| PKCO-26 v1 (`0.767`) | CC <= 50 | 81 | 16/9/20/36 | 64.20% | 64.00% | 44.44% | 52.46% | 20.00% |
| PKCO-26 v1 (`0.767`) | CC 51--115 | 5 | 2/3/0/0 | 40.00% | 40.00% | 100.00% | 57.14% | 100.00% |
| PKCO-26 v1 (`0.767`) | Nesting <= 7 | 79 | 18/9/16/36 | 68.35% | 66.67% | 52.94% | 59.02% | 20.00% |
| PKCO-26 v1 (`0.767`) | Nesting > 7 | 7 | 0/3/4/0 | 0.00% | 0.00% | 0.00% | 0.00% | 100.00% |

---

## 8. Thử nghiệm đối chiếu 20 mẫu đầu ReposVul: `LLMxCPG-D` vs `Qwen3-32B` (`tab:alternative-model-results`)

*Thử nghiệm giới hạn trên 20 mẫu đầu tiên của `reposvul_test_sliced.json` (`10 VULNERABLE / 10 BENIGN`), đều chạy 4-bit trên Kaggle T4 x2; đã bị loại bỏ khỏi pipeline chính để bảo đảm tính công bằng thế hệ mô hình với bài báo gốc.*

| Mô hình | Số mẫu | `ROC-AUC` | Ngưỡng `γ` | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | FPR |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LLMxCPG-D (QwQ-32B + LoRA) | 20 | 0.6150 | 0.193 (Paper) | 10/10/0/0 | 50.00% | 50.00% | 100.00% | 66.67% | 100.00% |
| LLMxCPG-D (QwQ-32B + LoRA) | 20 | 0.6150 | 0.500 (Repo) | 10/8/0/2 | 60.00% | 55.56% | 100.00% | 71.43% | 80.00% |
| LLMxCPG-D (QwQ-32B + LoRA) | 20 | 0.6150 | 0.540 (Opt-20) | 10/7/0/3 | 65.00% | 58.82% | 100.00% | 74.07% | 70.00% |
| Qwen3-32B (standalone, no_thinking) | 20 | 0.7350 | 0.193 (Paper) | 10/10/0/0 | 50.00% | 50.00% | 100.00% | 66.67% | 100.00% |
| Qwen3-32B (standalone, no_thinking) | 20 | 0.7350 | 0.500 (Repo) | 9/10/1/0 | 45.00% | 47.37% | 90.00% | 62.07% | 100.00% |
| Qwen3-32B (standalone, no_thinking) | 20 | 0.7350 | 0.966 (Opt-20) | 8/2/2/8 | 80.00% | 80.00% | 80.00% | 80.00% | 20.00% |

---

## 9. Kết quả kiểm chứng artifact (`reproduction.audit_results` — `tab:reproducibility-audit`)

| Lượt chạy | Trạng thái `audit_results.py` | Phạm vi đã xác minh & Lý do chi tiết |
| :--- | :---: | :--- |
| `2026-12-10_00-45-51_slice_reposvul` (`ReposVul`) | **PASS (`checks_passed: true`)** | Khớp toàn bộ SHA-256 đầu vào, ánh xạ nhãn, `prompt_sha256`, logits `No/Yes`, token `[493, 3368]`, và ma trận nhầm lẫn trên `119/120` mẫu. |
| `2026-12-13_16-46-05_original_pkco` (`PKCO-26 v3`) | **PASS (`checks_passed: true`)** | Khớp toàn bộ SHA-256 đầu vào, tái tạo từng dòng slice từ `context_lines`, `prompt_sha256`, logits `No/Yes`, token `[496, 1312]`, và ma trận nhầm lẫn trên `55/55` mẫu từ `30` tệp OK. |
| `2026-12-11_16-53-13_slice_all` (`PrimeVul, SVEN, ReposVul`) | **Exit 1 ở dòng 84 (lỗi logic đếm của audit)** | Trong `PrimeVul`, `2/12` tệp nguồn chỉ lỗi D trên một vài slice (tệp bị gắn `status=d_error` trong `predictions.csv`) nhưng các slice còn lại vẫn hợp lệ trong `slice_predictions.json` (`64/80` mẫu). Hàm `audit()` bỏ qua mọi tệp có `row['status'] != 'ok'` nên đếm thiếu so với `successful_labeled_slices = 64`. Toàn bộ `prompt_sha256`, logits, xác suất của các tệp `ok` đều hợp lệ. |
| `2026-12-13_09-33-38_original_pkco` (`PKCO-26 v1`) | **Exit 1 ở dòng 29 (đã cập nhật dữ liệu gốc)** | File `data/data_original/pkco_test.json` sau đó được thay bằng bản `PKCO-26 v3` nên `reference_sha256` không còn khớp với bản v1 cũ. |
| `slice_pkco25` (`PKCO-25`) | **Chưa kéo artifact về máy** | Đã chạy xong `138/138` mẫu trên Kaggle (`0` lỗi, `1193.5s`); chưa pull artifact về `results/runs/` do `api.kaggle.com` bị timeout khi kéo. |

---

## 10. Các luận điểm khoa học chính để đưa vào Phần Thảo luận (`\label{sec:thao-luan}`)
1. **Hiệu quả của chuẩn hóa dữ liệu PKCO-26 (`v1 full-file` → `v3 thuần C + ngữ cảnh liên hàm`):** Rút gọn chiều dài đầu vào từ `818` dòng xuống `99.49` dòng (kèm caller/callee trực tiếp) giúp **tăng gần gấp đôi độ phủ Q+Joern từ `20.0%` (`16/80`) lên `37.5%` (`30/80`)**, giảm thời gian Stage Q từ `22,542.85s` xuống `7,225.25s` (~3.1× nhanh hơn) và loại bỏ hoàn toàn lỗi OOM ở Stage D (`3` tệp lỗi → `0`), đồng thời đạt tỷ lệ thu gọn mã **`71.07%`** trên các mẫu trích được (`78.97%` trên full-file v1).
2. **Độ nhạy nghiêm trọng với lượng tử hóa 4-bit NF4 trên các cặp mẫu sát nhau:** Trên `PrimeVul` (`AUC = 0.6042`, `Acc = 67.19%`, `F1 = 67.69%` tại `γ* = 0.750`) và `PKCO-26 v1` (`AUC = 0.5822`, `Acc = 62.79%` tại `γ* = 0.767`), mô hình vẫn phân tách lớp được sau khi hiệu chỉnh ngưỡng do phân phối xác suất `P(Yes)` dịch lên vùng `0.47–0.77`. Ngược lại, trên các tập chứa nhiều cặp trước/sau vá chỉ khác 1–2 dòng như `SVEN` (`AUC = 0.3768`), `PKCO-25` (`AUC = 0.3752`) và `PKCO-26 v3` (`AUC = 0.4181`), sai số lượng tử hóa 4-bit làm chồng lấn/đảo nhẹ logit khiến tái lập trên `PKCO-25` chỉ đạt `43.48%–49.28%` Acc (so với `60.00%` trên A100-80GB 16-bit của bài báo).
3. **Nút thắt độ phủ của Stage Q + Joern trên CVE thực tế:** Dù đã chuẩn hóa mã đầu vào thuần C và giới hạn `≤250` dòng, vẫn còn **`62.5%` (`50/80`)** tệp ở `PKCO-26 v3` chưa trích xuất được mẫu (`34` trường hợp `no_paths` và `16` trường hợp `q_error`), chủ yếu do thiếu macro/header định nghĩa ngoài ngữ cảnh hàm khiến Joern không khôi phục được đầy đủ luồng dữ liệu.
4. **Rủi ro lệch lớp khi tối ưu ngưỡng theo Accuracy:** Trên `PKCO-26 v3`, tỷ lệ mất mẫu ở Q/Joern khiến 55 mẫu đầu ra của Stage D bị lệch lớp (`19 VULN` vs `36 BENIGN`). Khi dùng `--find-optimal` tối ưu Accuracy, ngưỡng bị đẩy lên `0.836` (`Acc = 67.27%` nhưng thực chất đoán gần hết là `BENIGN`, `Recall = 5.26%`, `F1 = 10.00%`). Vì vậy báo cáo cần đi kèm `F1`, `Recall`, `ROC-AUC` và `Coverage`.
