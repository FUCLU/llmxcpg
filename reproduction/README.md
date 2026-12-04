# Chạy đầy đủ LLMxCPG từ code gốc

Luồng chính: **code C/C++ gốc → checkpoint Q → query → Joern/CPG → paths → slice mới → checkpoint D → predictions/metrics**. Hai model đã train sẵn; runner không gọi training/fine-tuning. [Hướng dẫn Kaggle](../kaggle/START_HERE.md) và [bộ upload chính](../kaggle/READY_TO_UPLOAD/) dùng full-test-v7, mặc định chạy đủ TEST của SVEN, ReposVul, FormAI và PrimeVul.

Build notebook/Input:

```powershell
.\.venv\Scripts\python.exe kaggle/build_full_pipeline.py
```

Builder đọc archive nguồn đã ghim revision/hash trong `tmp/all_source_code.zip` và metadata. Nếu chưa có, chạy `python -m reproduction.fetch_test_sources`. Gói upload chứa 269 bản ghi nguồn: PrimeVul 12 chương trình/80 slice tham chiếu; FormAI 96/383; SVEN 41/254; ReposVul 120/120 từ trường code nhúng trong TEST. ReposVul giữ nguyên nhãn theo bản ghi và đánh dấu 3 bản ghi mâu thuẫn nhãn. Input prepared test dùng làm tham chiếu mapping/nhãn/template D. D nhận slice mới từ Joern.

Trên Linux/GPU, cài `reproduction/requirements.txt`, JDK 21 và Joern 4.0.408:

```bash
bash pipeline.sh --input /path/to/raw_test.json --run-dir outputs/full_test --threshold 0.594 --joern /path/to/joern
```

Input CLI cần JSON chứa `code` gốc và `label`, hoặc file C/C++ đơn lẻ không nhãn. Notebook dùng `reproduction.suite` để chuẩn bị và chạy lần lượt bốn dataset, `prepare_run.py` tạo input nguồn test đã kiểm chứng. Không đưa prepared `input` slice vào như code gốc. PKCO vẫn thiếu mapping nguồn. Không dùng dữ liệu training/query-generation để bù nguồn.

Q dùng prompt bổ sung quy tắc Joern 4.0.408, chạy query bằng Joern thật và nhận lỗi compiler để sửa, tối đa 3 lần/cửa sổ. Code dài được chia cửa sổ phủ đủ dòng; Joern nhận toàn bộ nguồn. Paths đã kiểm tra được lưu với hash để Joern stage dùng lại. Các thay đổi prompt/repair/window là lựa chọn runner cần công bố khi so sánh paper.

`all_predictions.csv` giữ dataset, CWE tham chiếu, Yes/No, xác suất, nhãn gốc và lỗi. `dataset_metrics.csv` và `suite_metrics.json` báo riêng từng bộ và tổng hợp. D không dự đoán CWE. Ngoài metrics theo nhãn được cung cấp, `conflict_free_metrics` loại các bản ghi có code mâu thuẫn nhãn.

Q công bố là merged checkpoint khoảng 65,5 GB download, quantize NF4 khi nạp. D dùng base 4-bit đọc từ adapter công bố. Q/Joern/D chạy tuần tự, mỗi model ở process riêng. Q dùng chunked prefill và giữ đủ input; OOM sẽ thử chunk nhỏ hơn một lần, không tự cắt code. GPU check là ngưỡng tối thiểu, không chứng minh mọi input vừa VRAM.

Runner lưu từng query, execution path, slice và dự đoán trong `samples/`. Mỗi nguồn hoàn tất/có lỗi sẽ làm mới metrics/CSV; checkpoint ZIP được tạo định kỳ và khi kết thúc dataset. Các path D đã thành công được dùng lại khi source bị gián đoạn. `pipeline.log` ghi stdout/stderr; `pipeline_status.json` ghi stage đang chạy/đã thoát; `resources/` ghi RAM/disk/GPU trước và sau các worker.

Chạy lại cùng Input/code/cấu hình dùng lại artifact đã thành công khi file còn. OS lock ngăn hai orchestrator ghi cùng run. Export full pipeline đầy đủ có thể Add Input rồi đặt `RESUME_FROM`; chỉ rebasing đường dẫn thư mục, giữ nguyên data/code/checkpoint identities. ZIP D-only không có Q/Joern artifacts để resume full pipeline. Đổi cấu hình/code cần run mới.

Để xuất lại trên CPU:

```bash
bash pipeline.sh --input /path/to/raw_test.json --run-dir outputs/full_test --threshold 0.594 --stage export
```

Nếu cấu hình cũ có các flag khác thì giữ đúng các flag đó khi export; notebook dùng lại cùng command và luôn tạo lại ZIP từ artifact hiện tại. ZIP `_export.zip` đầy đủ dùng cho kiểm tra/resume; `_summary.zip` là bản nhẹ để xem metrics.

Metrics source dùng max P(Yes) trên các slice hoàn chỉnh. Lỗi/no_paths/chưa chạy giữ nhãn trống và bị loại khỏi mẫu số metrics; luôn đọc coverage/status. `scope="full_pipeline"`, stage counts và số slice mới giúp phân biệt với D-only. Metrics nguồn không tự tương đương benchmark trên prepared test slices.

V7 giữ hợp đầy đủ backward slice nodes và bỏ JSON chứa mọi backward path lặp lại. Không lưu ba bản path hay nén lại cả cây sau từng mẫu. Metrics/CSV ghi nguyên tử, không ghi lại input không đổi. Checkpoint tiến độ có SHA256 mỗi 600 giây; mặc định không cần API, tải `checkpoint_latest.zip` về máy để giữ qua việc mất VM. Có thể bật cập nhật Dataset private riêng bằng `CHECKPOINT_DATASET` và Kaggle Secret. `IMPORT_V5_FROM` giữ query/slice/dự đoán v5 sau khi xác minh model/prompt/input; bỏ path khổng lồ và không đổi threshold/logits. Chi tiết trong START_HERE.

Notebook v7 mặc định `AUTO_RESUME=False`, `LIMIT=None`, chạy lượt mới từ 0/269 và ghim revision Q/D/base D. Preflight tải config/tokenizer, kiểm tra cửa sổ Q phủ đủ dòng của mọi nguồn trước khi tải trọng số. `FINISHED` chỉ xuất hiện khi mọi nguồn có đủ Q/Joern/D; `ALL_SOURCES_ATTEMPTED_WITH_GAPS` phân biệt trường hợp đã thử hết nhưng còn lỗi/no_paths, kèm `unclassified_sources.csv`.

Đã kiểm tra mapping và hash nguồn thật của tác giả, Input ZIP/giải nén, notebook preflight/export qua subprocess, fixture nối đầy đủ stage, khôi phục/chạy tiếp và mô hình Qwen2 nhỏ trên CPU. Chưa xác nhận toàn bộ Q 32B → Joern thật → D 32B trên Kaggle. Probe Joern thật trong notebook phải qua trước khi tải Q. Source training gốc vẫn ở `training/`, không được gọi từ runner.
