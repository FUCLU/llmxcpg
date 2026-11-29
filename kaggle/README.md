# LLMxCPG FULL PIPELINE

Bộ chính trong [READY_TO_UPLOAD](READY_TO_UPLOAD/) chạy từ **code gốc** qua **Q → Joern/CPG → paths → slice mới → D → predictions/metrics**. Dùng checkpoint công bố đã train; không cập nhật trọng số. Xem [START_HERE](START_HERE.md) để import notebook và Add Input.

Để thu kết quả về máy như luồng Pull Results: trên Kaggle chọn **Save Version → Save & Run All**; trên máy cài `python -m pip install -r kaggle/requirements-local.txt`, đăng nhập Kaggle CLI rồi chạy `python cli.py pull --kernel USER/NOTEBOOK --wait`. Lệnh chờ, tải ZIP, giải nén vào `results/kaggle/<thời điểm>/run/`, đồng bộ bảng vào `results/` và hiện Precision/Recall/F1/Accuracy cùng coverage. Xem hướng dẫn và cách nhập ZIP không cần API trong [START_HERE](START_HERE.md#chạy-trên-kaggle-tự-thu-kết-quả-về-máy).

Để gửi qua GitHub cho người khác chạy, dùng `python kaggle/build_github_release.py`, rồi upload **nội dung bên trong** `GITHUB_UPLOAD/` làm root repo. Có sẵn ZIP `llmxcpg_github_upload.zip`. Bộ này gồm 12 file và [README cho máy mới](GITHUB_README.md), không kèm kết nối notebook/tài khoản/kết quả trên máy người đóng gói.

Mặc định `DATASETS=["sven", "reposvul", "formai", "primevul"]`, `LIMIT=None`: đủ 269 bản ghi nguồn tương ứng 837 TEST slice tham chiếu. SVEN có 41 nguồn/254 slice; ReposVul 120/120; FormAI 96/383; PrimeVul 12/80. Bundle full-test-v7 ghim hash nguồn; ReposVul dùng code nhúng trong TEST, đổi heading File number thành comment và giữ nguyên nhãn. Có 3 bản ghi code mâu thuẫn nhãn được đánh dấu và báo metrics riêng. PKCO chưa đủ mapping nguồn.

Checkpoint [QCRI/LLMxCPG-Q](https://huggingface.co/QCRI/LLMxCPG-Q) sinh CPGQL; Joern 4.0.408/JDK 21 tạo CPG và tìm đường đi; runner bổ sung identifier cùng dòng, backward dataflow và context cú pháp để tạo slice. [QCRI/LLMxCPG-D](https://huggingface.co/QCRI/LLMxCPG-D) phân loại slice bằng logits No/Yes. Q và D chạy riêng, tuần tự; trọng số đóng băng và inference mode được bật.

Q merged checkpoint cần tải khoảng 65,5 GB trước khi quantize NF4 khi load. D còn cần base 4-bit và adapter. Cần Internet, dung lượng cache và GPU phù hợp; chọn T4 ×2 theo notebook. `Q_MODEL_SOURCE`, `D_MODEL_SOURCE`, `D_BASE_MODEL_SOURCE` có thể trỏ tới thư mục checkpoint đầy đủ đã có trong Kaggle Input. Runner không thay Q bằng base chưa fine-tune để giảm dung lượng.

Kết quả mỗi nguồn nằm trong `samples/source-.../`:

- `source/input.c`, `source_metadata.json`: code gốc và nhãn/ID.
- `q_response.txt`, `q_prompt.json`, `queries.json`: Q thực sự sinh query.
- `query_attempts/chunk-.../attempt-.../`: prompt, phản hồi, `analysis.sc`, `joern.log`, paths và lỗi mỗi lần thử/sửa query; Joern thật kiểm tra trước khi nhận query.
- `validated_paths.json`, `execution_paths.json`, `cpg_metadata.json`: paths đã xác minh và thông tin CPG.
- `slice-<n>.c`, `slices.json`: slice mới và mapping dòng/path.
- `prediction-<n>.json`, `classification.json`: logits, xác suất và kết quả D.
- `*_error.json`: lỗi được lưu nguyên trạng nếu stage thất bại.

Mỗi thư mục dataset có `pipeline_status.json`, `resources/`, checkpoint revisions, `pipeline_config.json`, `metrics.json`, `predictions.csv`, `slice_predictions.json`. Root suite có `pipeline.log`, `all_predictions.csv`, `dataset_metrics.csv`, `suite_metrics.json`. CSV giữ CWE tham chiếu; D chỉ dự đoán Yes/No. `pipeline_stages` cho biết số nguồn hoàn tất Q/Joern/D. Mẫu lỗi hoặc `no_paths` không được gán SAFE. Metrics tính trên nguồn được phân loại thành công, tổng hợp source bằng max P(Yes) trên tất cả slice; đây là lựa chọn runner, không tự tương đương benchmark prepared slices.

Runner ghi query/slice/dự đoán bằng thay file nguyên tử, tạo ZIP từng phần sau mỗi nguồn và dùng lại path đã dự đoán thành công khi resume. OS lock chặn chạy hai orchestrator vào cùng thư mục. Log ghi thẳng ra đĩa để giảm phụ thuộc kernel notebook; resource snapshots giúp điều tra lần worker bị kill. Các biện pháp này giữ tiến độ còn trên đĩa, không bảo đảm file sống sót khi cả phiên/VM bị mất. Tải ZIP đầy đủ trước khi đóng phiên; `RESUME_FROM` chỉ nhận export full pipeline cùng cấu hình/code.

Build lại bộ chính:

V7 mặc định chạy mới từ 0/269, `AUTO_RESUME=False`, `LIMIT=None`, không cần API (`CHECKPOINT_DATASET=None`). Checkpoint tiến độ được tạo định kỳ, có liên kết tải khi worker đang chạy và file `checkpoint_latest.zip` trong Output. Tải về máy để giữ tiến độ qua việc mất VM. Có thể bật backup Dataset private theo START_HERE. Bộ upload mới không kèm checkpoint SVEN cũ; bộ v6 và checkpoint cũ được giữ trong `ARCHIVE_V6_4c47d269846f/`.

```powershell
.\.venv\Scripts\python.exe kaggle/build_full_pipeline.py
```

Builder dùng `tmp/all_source_code.zip` và metadata đã ghim từ tác giả, không tải model. File upload chính nằm trong `READY_TO_UPLOAD`. Có thể dùng `--output-dir` cho bản kiểm tra riêng.

Notebook chỉ chạy D trên prepared slices đã được chuyển sang [D_ONLY](D_ONLY/), hướng dẫn tại [D_ONLY.md](D_ONLY.md). Kết quả D-only 80 mẫu đã xuất vẫn là thí nghiệm riêng, được giữ nguyên; nó không có Q/Joern/slice mới và không được coi là kết quả full pipeline.

Đã kiểm tra nguồn test/checksum, preflight/export của notebook bằng subprocess, nối Q/Joern/D bằng fixture, resume/export và Qwen2 nhỏ trên CPU. Chưa chạy trọn hai checkpoint 32B và Joern thật trên Kaggle. Notebook có probe CPG/dataflow thực tế để phát hiện lỗi Joern trước khi tải Q.
