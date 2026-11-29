# Dataset của bản đóng gói LLMxCPG

Các file dưới đây được đưa trực tiếp vào GitHub repo; không phải Git LFS pointer hoặc link tải thay thế. SHA256, số bản ghi và dung lượng nằm trong [`dataset_manifest.json`](dataset_manifest.json).

| File JSON | Số bản ghi | Vai trò |
|---|---:|---|
| `sven_test.json` | 254 | TEST tham chiếu |
| `reposvul_test.json` | 120 | TEST, có code nguồn nhúng |
| `formai_test.json` | 383 | TEST tham chiếu |
| `primevul_test.json` | 80 | TEST tham chiếu |
| `pkco_test.json` | 138 | TEST tham chiếu, chưa đủ mapping nguồn cho full pipeline |
| `formai_query_generation.json` | 10.324 | Dữ liệu query-generation gốc |
| `primevul_query_generation.json` | 2.620 | Dữ liệu query-generation gốc |
| `llmxcpg_query_train.json` | 1.072 | Dữ liệu fine-tune Q gốc |
| `llmxcpg_detect_train.json` | 2.389 | Dữ liệu fine-tune D gốc |

Các JSON gốc được giữ nguyên bytes. Notebook full pipeline mặc định chỉ dùng TEST SVEN, ReposVul, FormAI, PrimeVul; không trộn dữ liệu train hoặc query-generation vào đánh giá.

## Mã nguồn gốc

[`upstream/all_source_code.zip`](upstream/all_source_code.zip) là archive công bố từ [QCRI/LLMxCPG-Code](https://huggingface.co/datasets/QCRI/LLMxCPG-Code), gồm 15.349 ZIP members, 15.663.727 bytes. File [`all_source_code.metadata.json`](upstream/all_source_code.metadata.json) lưu URL ghim revision, SHA256 và dung lượng:

- Revision: `47e15c9ba41366068133c38f83d719345cf2a59c`.
- SHA256: `66c1cdab5064d9dd11e2f1aaafb8721ad0607aa6be95715cf35d0d2985d6909a`.

Builder chọn đúng các nguồn tham chiếu trong TEST SVEN, FormAI, PrimeVul từ archive; ReposVul lấy trường code nhúng của từng bản ghi. Tổng cộng 269 bản ghi nguồn tương ứng 837 TEST slice tham chiếu. Giữ nguyên các bản ghi mâu thuẫn nhãn, đánh dấu và báo metrics riêng khi loại chúng.

Các slice mới thực tế còn tùy query và Joern. Không coi dữ liệu prepared slice là code nguồn mới, không tự lấy mẫu train để lấp chỗ thiếu, không đưa PKCO vào full pipeline khi chưa có mapping nguồn.

## Kiểm tra và build lại

Từ root repo:

```bash
python -m reproduction.verify_datasets
python kaggle/build_full_pipeline.py
```

Lệnh đầu kiểm tra toàn bộ JSON theo manifest cùng checksum/CRC của archive nguồn. Lệnh sau dùng archive đã có trong repo, không cần thư mục `tmp/` trên máy người đóng gói. ZIP Input xuất ra chỉ chứa dữ liệu và code cần cho lượt full TEST mặc định.
