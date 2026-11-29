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

## Chạy

1. Clone repo hoặc Download ZIP và giải nén.
2. Import [`notebooks/llmxcpg_full_pipeline.ipynb`](notebooks/llmxcpg_full_pipeline.ipynb) vào Kaggle.
3. Tạo Kaggle Dataset từ [`data/llmxcpg_full_pipeline_bundle.zip`](data/llmxcpg_full_pipeline_bundle.zip), rồi **Add Input** vào notebook. Phải có cả notebook và ZIP; Kaggle tự giải nén ZIP cũng được hỗ trợ.
4. Chọn **GPU T4 ×2**, bật **Internet**, chọn **Save Version → Save & Run All** để API có Output tải về.

Mặc định chạy đủ TEST của **SVEN, ReposVul, FormAI, PrimeVul**: **269 bản ghi nguồn**, tương ứng **837 slice tham chiếu**. Số slice mới phụ thuộc Joern. PKCO chưa có mapping nguồn nên không nằm trong lượt full này. Xem [`data/README.md`](data/README.md).

## Tự lấy kết quả về máy

Máy cá nhân cần Python 3.11 trở lên. Mở PowerShell ở thư mục có `cli.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\python.exe cli.py pull --kernel YOUR_USER/YOUR_NOTEBOOK --wait
```

Đăng nhập tài khoản Kaggle của bạn, thay `YOUR_USER/YOUR_NOTEBOOK` bằng notebook vừa chạy. Có thể truyền URL có đuôi `/edit`. Lần tải thành công đầu tiên ghi nhớ kernel; lần sau dùng `python cli.py pull --wait`. Lệnh tương đương: `python manage_kaggle.py pull --kernel YOUR_USER/YOUR_NOTEBOOK --wait`.

API cần version có Output được lưu. Nếu chỉ Run All trong editor, tải `_export.zip` bằng liên kết ở ô cuối rồi nhập thủ công:

```powershell
.\.venv\Scripts\python.exe cli.py pull --from-zip "DUONG_DAN\TEN_LUOT_export.zip"
```

Trên Linux/macOS thay đường dẫn trong `Scripts` bằng `.venv/bin/python` và `.venv/bin/kaggle`.

## Kết quả

Lệnh tự tải, giải nén và hiện **Precision / Recall / F1 / Accuracy / Coverage**. Các bảng nằm trong `results/`; ZIP và query/slice/dự đoán/log của mỗi lần tải được giữ tại `results/kaggle/<thoi_diem>/`.

`FINISHED` mới là đủ mọi nguồn. `INCOMPLETE` hoặc `ALL_SOURCES_ATTEMPTED_WITH_GAPS` còn thiếu dự đoán. Metrics loại mẫu lỗi/no_paths khỏi mẫu số, nên luôn đọc cùng coverage. Khi chưa có dự đoán, chỉ số là `N/A`. CWE là nhãn tham chiếu; D chỉ dự đoán Yes/No. Không sinh trọng số mới.

Q tải khoảng 65,5 GB trước khi nạp 4-bit; D cần base và adapter. Cấu hình T4 ×2 không bảo đảm mọi mẫu vừa RAM/VRAM hoặc giới hạn phiên. Đã kiểm tra đóng gói và mô phỏng CPU; chưa xác nhận một lượt trọn Q 32B → Joern thật → D 32B trên GPU Kaggle.

Dựa trên [QCRI/llmxcpg](https://github.com/qcri/llmxcpg), USENIX Security 2025; giữ nguyên [`LICENSE`](LICENSE). Mỗi người dùng tài khoản và notebook riêng; cấu hình đăng nhập và kết quả cá nhân không nằm trong repo.
