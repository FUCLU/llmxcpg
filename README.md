# LLMxCPG — chạy full pipeline trên Kaggle

**Code C/C++ → Q sinh query → Joern/CPG → slice mới → D → Yes/No và metrics.** Dùng checkpoint đã train sẵn, không train lại.

## Cấu trúc

```text
cli.py                      Lệnh chạy trên máy cá nhân
manage_kaggle.py            Cầu nối tải kết quả Kaggle
notebooks/                  Notebook full pipeline để import
src/                        Code tải, giải nén và hiển thị kết quả
data/                       ZIP Input chứa runtime và dataset TEST
requirements.txt            Thư viện cần cài trên máy cá nhân
```

Code Q/Joern/D chạy trên Kaggle nằm trong ZIP Input, cùng prompt, dữ liệu và checksum; người chạy không cần dựng lại bundle.

## Chạy nhanh qua CLI (khuyến nghị)

1. Tạo Kaggle Dataset từ [`data/llmxcpg_full_pipeline_bundle.zip`](data/llmxcpg_full_pipeline_bundle.zip) (và một Dataset trống nếu muốn tự động đẩy checkpoint).
2. Cài dependency trên máy cá nhân (từ thư mục có `cli.py`):

```powershell
python -m pip install -r requirements.txt
python cli.py auth
python cli.py config --kernel YOUR_USER/llmxcpg-full-pipeline --bundle-dataset YOUR_USER/YOUR_BUNDLE_DS --checkpoint-dataset YOUR_USER/YOUR_CKPT_DS
```

3. Chọn từng tập dataset để chạy tách biệt (hoặc bỏ `--datasets` để chạy cả 4 tập) và đẩy notebook lên Kaggle:

```powershell
python cli.py push --datasets sven
```

4. Trên Kaggle: mở link notebook được in ra, chọn **GPU T4 ×2**, bật **Internet** (và thêm `KAGGLE_API_TOKEN` vào **Add-ons → Secrets** nếu dùng checkpoint tự động), rồi chọn **Save Version → Save & Run All**.
5. Đợi và tự động tải kết quả về máy:

```powershell
python cli.py status
python cli.py pull --wait
```

Nếu muốn chạy nối tiếp từ checkpoint đã đẩy lên Dataset: gắn Dataset checkpoint vào Input của notebook rồi chạy `python cli.py push --datasets sven --auto-resume`.

Mặc định khi chạy đủ TEST của **SVEN, ReposVul, FormAI, PrimeVul**: **269 bản ghi nguồn**, tương ứng **837 slice tham chiếu**. Số slice mới phụ thuộc Joern. PKCO chưa có mapping nguồn nên không nằm trong lượt full này. Xem [`data/README.md`](data/README.md).

## Kéo kết quả thủ công (không dùng API)

API cần version có Output được lưu. Nếu chỉ Run All trong editor, tải `_export.zip` bằng liên kết ở ô cuối rồi nhập thủ công:

```powershell
python cli.py pull --from-zip "DUONG_DAN\TEN_LUOT_export.zip"
```

## Kết quả

Lệnh tự tải, giải nén và hiện **Precision / Recall / F1 / Accuracy / Coverage**. Các bảng nằm trong `results/`; ZIP và query/slice/dự đoán/log của mỗi lần tải được giữ tại `results/kaggle/<thoi_diem>/`.

`FINISHED` mới là đủ mọi nguồn. `INCOMPLETE` hoặc `ALL_SOURCES_ATTEMPTED_WITH_GAPS` còn thiếu dự đoán. Metrics loại mẫu lỗi/no_paths khỏi mẫu số, nên luôn đọc cùng coverage. Khi chưa có dự đoán, chỉ số là `N/A`. CWE là nhãn tham chiếu; D chỉ dự đoán Yes/No. Không sinh trọng số mới.

Q tải khoảng 65,5 GB trước khi nạp 4-bit; D cần base và adapter. Cấu hình T4 ×2 không bảo đảm mọi mẫu vừa RAM/VRAM hoặc giới hạn phiên. Đã kiểm tra đóng gói và mô phỏng CPU; chưa xác nhận một lượt trọn Q 32B → Joern thật → D 32B trên GPU Kaggle.

Dựa trên [QCRI/llmxcpg](https://github.com/qcri/llmxcpg), USENIX Security 2025; giữ nguyên [`LICENSE`](LICENSE). Mỗi người dùng tài khoản và notebook riêng; cấu hình đăng nhập và kết quả cá nhân không nằm trong repo.
