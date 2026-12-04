# LLMxCPG — Kiến trúc Pipeline & Hướng dẫn Chạy Kaggle

Dự án chạy đánh giá **end-to-end theo từng stage (không train lại)** theo bài báo *LLMxCPG: Context-Aware Vulnerability Detection Through Code Property Graph-Guided Large Language Models* (USENIX Security '25) trên tập TEST của 4 bộ dữ liệu: **SVEN, ReposVul, FormAI, PrimeVul**.

---

## 1. Luồng dữ liệu & xử lý 4 Stage (Đầu vào khác nhau ở từng bước)

Mã nguồn gốc (file `.c/.cpp` của từng mẫu) được đưa vào **cả Bước 1 (`LLMxCPG-Q`) và Bước 2 (`Joern`)** — không phải truyền nối tiếp cùng một loại input:

```text
                    File nguồn C/C++ gốc (.c/.cpp — 269 file / 837 slice tham chiếu)
                      │
                      ├──────────────────────────────────────┐
                      ▼  Stage 0: prepare                    │
                      │  Kiểm tra SHA-256 & chuẩn hóa nguồn  │
                      │                                      │
                      ▼  Stage 1: q  (LLMxCPG-Q, NF4)        │
                      │  Đầu vào: Văn bản code gốc (cắt      │
                      │  cửa sổ gối đầu, chưa dựng đồ thị)   │
                      │  Xử lý  : Sinh CPGQL & chạy thử trên │
                      │  Joern để tự sửa lỗi tối đa 3 lần    │
                      │  Đầu ra : queries.json (hoặc q_error)│
                      └──────────────────┬───────────────────┘
                                         │ CPGQL Query       │ File nguồn (.c/.cpp)
                                         ▼                   ▼
                         Stage 2: joern  (Joern 4.0.408 + enhancer.py)
                         Đầu vào: File nguồn (.c/.cpp) + truy vấn CPGQL từ Stage 1
                         Xử lý  : Dựng CPG (AST+CFG+PDG) → chạy reachableByFlows
                                  → tìm interacters cùng dòng → lần ngược (backward slice)
                         Đầu ra : 0..N đoạn Slice gọn (slice-<i>.c) hoặc "no_paths"
                                         │
                                         │ Từng đoạn Slice (không phải toàn bộ file gốc)
                                         ▼
                         Stage 3: d  (LLMxCPG-D, NF4)
                         Đầu vào: Văn bản từng slice-<i>.c
                         Xử lý  : Lấy logits 2 token (No/Yes) → tính P(Yes) & so ngưỡng γ
                         Đầu ra : prediction-<i>.json, classification.json (Yes / No)
                                         │
                                         ▼
                         Stage 4: export  (reproduction/suite.py + result_report.py)
                         Gộp mọi slice của mỗi file nguồn bằng max(P(Yes)) → kết luận file gốc
                         → Precision, Recall, F1, Accuracy, FPR = FP/(FP+TN), Coverage
```

> **Quy tắc đánh giá:** Các file nguồn bị `q_error`, `joern_error`, `d_error` hoặc `no_paths` **không bị ép thành `No`**, mà bị loại khỏi mẫu số của Precision/Recall/F1/Accuracy/FPR và được phản ánh qua cột **Coverage** và file `unclassified_sources.csv`.

---

## 2. Cấu trúc thư mục

```text
llmxcpg/
├── cli.py                                  # Điểm vào Kaggle CLI / REPL (python cli.py)
├── run_pipeline.py                         # Controller local: status / build / check / report / audit
├── build_bundle.py                         # Đóng gói lại reproduction/, prompts/, queries/ vào ZIP bundle
├── test_dataset_inventory.json             # Thống kê 4 tập TEST (số nguồn vs số slice tham chiếu)
├── test_source_manifest.json               # Provenance & SHA-256 nguồn gốc từ QCRI/LLMxCPG-Code
│
├── notebooks/
│   ├── llmxcpg_full_pipeline.ipynb         # Notebook Kaggle tách rõ Bước 0 -> Stage 1 (Q) -> 2 (Joern) -> 3 (D) -> 4 (Export)
│   └── kernel-metadata.json                # Metadata đồng bộ với Kaggle
│
├── reproduction/                           # Lõi chạy pipeline trên Kaggle/Linux (được đóng gói vào bundle)
│   ├── suite.py                            # Điều phối nhiều dataset, hỗ trợ --stage prepare|q|joern|d|export|all
│   ├── pipeline.py                         # Thực thi Q, Joern, D theo process riêng & tính metrics + FPR
│   ├── runtime_models.py                   # Nạp LLMxCPG-Q / LLMxCPG-D (4-bit NF4), chunked prefill & prompt rules
│   ├── prepare_run.py / prepare_test_sources.py / evaluation_data.py
│   ├── setup_kaggle.py / check_joern.py / model_preflight.py
│   ├── checkpoints.py / session.py / artifact_io.py / import_progress.py
│   ├── audit_results.py                    # Kiểm tra chéo SHA-256, slice lines, prompt hashes và logits
│   └── result_report.py                    # Xuất bảng table_results.json (kèm FPR)
│
├── prompts/                                # Prompt gốc của Q và D
│   ├── query_system_prompt.txt
│   └── detect_system_prompt.txt
│
├── queries/                                # Helper sinh query & cắt backward slice của repo gốc
│   ├── generate_and_run_queries.py
│   └── Components/ (c_parser.py, enhancer.py)
│
├── src/                                    # Công cụ điều khiển từ máy cá nhân (Kaggle bridge & báo cáo)
│   ├── kaggle_bridge.py                    # Patch cấu hình cell full-01 & push notebook lên Kaggle
│   ├── kaggle_pull.py                      # Chờ, tải Output ZIP & xử lý các lệnh CLI
│   ├── kaggle_repl.py                      # Menu tương tác trên terminal
│   ├── inspect_artifacts.py                # Quan sát Query/Slice/Logits từng mẫu & chẩn đoán resume
│   ├── results_manager.py                  # Tổng hợp đa lượt, xuất RESULTS_SUMMARY.md & dọn results/
│   ├── status_dashboard.py                 # Bảng tổng quan môi trường, Git commit & tiến độ 4 Stage
│   ├── git_identity.py                     # Kiểm tra/đổi Author commit & đồng bộ GitHub
│   ├── result_report.py                    # In bảng Precision/Recall/F1/Accuracy/FPR/Coverage
│   ├── trace_report.py                     # Trace log lỗi q_error/no_paths
│   └── artifact_io.py
│
├── data/
│   ├── README.md
│   └── llmxcpg_full_pipeline_bundle.zip    # Bundle Input upload lên Kaggle Dataset (chứa code + 4 tập TEST)
│
└── results/                                # Kết quả kéo từ Kaggle (latest.json, RESULTS_SUMMARY.md, runs/)
```

---

## 3. Quy trình làm việc chuẩn

1. **Kiểm tra trạng thái, quan sát Query/Slice, kết quả & trace lỗi trên máy:**
   ```powershell
   python cli.py status
   python cli.py report
   python cli.py inspect
   python cli.py trace
   python cli.py audit
   ```
2. **Nếu có sửa code trong `reproduction/`, `prompts/`, `queries/`**, đồng bộ lại bundle ZIP (tự cập nhật SHA-256 trong `bundle_manifest.json`):
   ```powershell
   python build_bundle.py
   ```
   Sau đó upload lại `data/llmxcpg_full_pipeline_bundle.zip` thành version mới của Kaggle Dataset Input (hoặc `cli.py push` sẽ tự cập nhật).
3. **Đẩy và chạy trên Kaggle (liền mạch hoặc từng stage/dataset), rồi kéo kết quả về máy:**
   ```powershell
   python cli.py
   ```
   Hoặc chạy thẳng bằng lệnh:
   ```powershell
   python cli.py stage-q --datasets primevul           # Chỉ chạy Stage 1 (Q) cho primevul
   python cli.py resume --dataset primevul             # Chạy nối các stage còn lại cho primevul
   python cli.py run-all --datasets primevul sven      # Chạy liền mạch Q -> Joern -> D -> Export
   python cli.py pull --wait
   ```

---

## 4. Thống kê tập TEST trong Bundle

| Dataset | File nguồn gốc | Slice tham chiếu | Ngưỡng `γ` | Nguồn gốc |
|---|---:|---:|---:|---|
| `primevul` | 12 | 80 | `0.594` | `QCRI/LLMxCPG-Code` |
| `sven` | 41 | 254 | `0.334` | `QCRI/LLMxCPG-Code` |
| `formai` | 96 | 383 | `0.547` | `QCRI/LLMxCPG-Code` |
| `reposvul` | 120 | 120 | `0.193` | Nhúng sẵn trong `reposvul_test.json` (3 mẫu trùng code mâu thuẫn nhãn) |
| **Tổng** | **269** | **837** | — | — |
