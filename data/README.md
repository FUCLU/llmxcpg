# Dataset TEST và code chạy trên Kaggle

`llmxcpg_full_pipeline_bundle.zip` là ZIP Input đã kiểm tra checksum, chứa đủ code Q/Joern/D, prompt, nhãn TEST, metadata nguồn và code C/C++ cần cho lượt chạy mặc định.

| Dataset | Bản ghi nguồn | TEST slice tham chiếu |
|---|---:|---:|
| SVEN | 41 | 254 |
| ReposVul | 120 | 120 |
| FormAI | 96 | 383 |
| PrimeVul | 12 | 80 |
| Tổng | 269 | 837 |

Bên trong ZIP có `data/*_test.json`, `data/test_sources/`, `test_source_manifest.json`, `test_dataset_inventory.json` và `bundle_manifest.json` với SHA256. Đây là dataset thực, không phải link tải hoặc Git LFS pointer. Notebook kiểm tra checksum trước khi giải nén code.

Nguồn SVEN, FormAI, PrimeVul được chọn từ archive công bố tại `QCRI/LLMxCPG-Code`, revision `47e15c9ba41366068133c38f83d719345cf2a59c`; ReposVul lấy code nhúng từ TEST. Giữ nguyên 3 bản ghi mâu thuẫn nhãn của ReposVul và báo thêm metrics khi loại chúng.

Lượt full này đánh giá toàn bộ TEST hiện có của 4 bộ, không phải toàn bộ corpus trong paper. PKCO chưa đủ mapping nguồn. Dữ liệu train/query-generation không được đưa vào để bù mẫu. Số slice mới và kết quả thực tế phụ thuộc Q/Joern/D; metrics tính theo bản ghi nguồn.

Tạo Kaggle Dataset từ ZIP này rồi Add Input vào notebook trong `notebooks/`. Người chạy không cần thêm các thư mục source/cache từ máy người đóng gói. Checkpoint Q/D được notebook tải riêng từ Hugging Face theo revision đã ghim.
