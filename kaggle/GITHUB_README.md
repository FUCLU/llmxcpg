# LLMxCPG — chạy trên Kaggle, lấy kết quả về máy

Bộ này dùng checkpoint Q/D đã train sẵn: **code C/C++ → Q → Joern/CPG → slice mới → D → Yes/No và bảng chỉ số**. Mặc định chạy đủ SVEN, ReposVul, FormAI, PrimeVul: **269 bản ghi nguồn**, ánh xạ 837 slice tham chiếu. Không train lại.

## 1. Lấy bộ chạy từ GitHub

Clone repo hoặc Download ZIP rồi giải nén. Hai file dùng trên Kaggle nằm trong `kaggle/READY_TO_UPLOAD/`:

- `llmxcpg_full_pipeline.ipynb`: import làm notebook trên Kaggle.
- `llmxcpg_full_pipeline_bundle.zip`: tạo một Kaggle Dataset từ ZIP này, rồi **Add Input** Dataset đó vào notebook.

Phải dùng cả hai file trong cùng bộ. Notebook cần bundle để có code chạy và dữ liệu TEST; chỉ import `.ipynb` thì chưa đủ. Nếu Kaggle tự giải nén ZIP Input, notebook vẫn đọc được.

Bundle đã chứa code runtime, prompt, dữ liệu và metadata/checksum nguồn. Người chạy không cần build lại bundle, không cần thư mục `tmp/`, `data/` hoặc toàn bộ repo nghiên cứu trên máy cá nhân.

## 2. Chạy trên tài khoản Kaggle của bạn

1. Import notebook và Add Input như trên.
2. Chọn **GPU T4 ×2**, bật **Internet**, giữ cấu hình mặc định để chạy đủ 4 dataset.
3. Chọn **Save Version → Save & Run All** để Kaggle lưu lượt chạy và Output cho API tải về.

Nếu chỉ chạy Run All trong editor, dùng liên kết tải `_export.zip` ở ô cuối; API cần một version có Output được lưu. Notebook không cần API token khi giữ `CHECKPOINT_DATASET=None`.

Q cần tải khoảng **65,5 GB** trước khi nạp 4-bit; D còn cần base và adapter. T4 ×2 là cấu hình đang đặt trong hướng dẫn, không bảo đảm mọi input/model vừa RAM, VRAM hoặc giới hạn phiên. Đã kiểm tra luồng bằng mô phỏng CPU; chưa xác nhận trọn Q 32B → Joern thật → D 32B trên GPU Kaggle. Nếu tài nguyên không đủ, xem log/checkpoint; không coi lượt còn lỗi là kết quả hoàn tất.

## 3. Tự tải kết quả về máy cá nhân

Chỉ cần bước này nếu muốn dùng lệnh `pull`. Máy cá nhân cần **Python 3.11 trở lên**, không cần GPU, PyTorch hay Joern. Mở PowerShell tại thư mục có `cli.py`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r kaggle/requirements-local.txt
.\.venv\Scripts\kaggle.exe auth login
```

Đăng nhập **tài khoản Kaggle của người chạy** trong trình duyệt. Sau khi bắt đầu Save & Run All, lấy `YOUR_USER/YOUR_NOTEBOOK` từ URL notebook của chính bạn và chạy:

```powershell
.\.venv\Scripts\python.exe cli.py pull --kernel YOUR_USER/YOUR_NOTEBOOK --wait
```

Có thể truyền URL `https://www.kaggle.com/code/YOUR_USER/YOUR_NOTEBOOK/edit` thay cho `YOUR_USER/YOUR_NOTEBOOK`. Lệnh tự chờ lượt chạy kết thúc, tải ZIP, giải nén và hiện bảng Precision / Recall / F1 / Accuracy / Coverage. Giữ máy có mạng trong lúc chờ và tải. Không dùng notebook private của người khác nếu tài khoản chưa được cấp quyền đọc.

Lần tải thành công đầu tiên ghi nhớ notebook trên máy đó; lần sau chỉ cần:

```powershell
.\.venv\Scripts\python.exe cli.py pull --wait
```

Nếu không dùng API, tải file `_export.zip` từ Kaggle rồi nhập vào máy:

```powershell
.\.venv\Scripts\python.exe cli.py pull --from-zip "DUONG_DAN\TEN_LUOT_export.zip"
```

Trên Linux/macOS, dùng `.venv/bin/python` và `.venv/bin/kaggle` thay cho đường dẫn trong `Scripts`.

## Kết quả thu về

```text
results/
  table_results.json          Bảng chỉ số và coverage
  dataset_metrics.csv         Chỉ số từng dataset
  suite_metrics.json          Tổng hợp, trạng thái và số mẫu thiếu
  all_predictions.csv         Yes/No, xác suất và nhãn từng nguồn
  unclassified_sources.csv    Nguồn lỗi hoặc chưa phân loại thành công
  latest.json                 Đường dẫn lượt tải mới nhất
  kaggle/<thoi_diem>/
    artifacts/                ZIP gốc
    run/                      Code, query, slice, dự đoán, logits, log
```

Mỗi lần tải được giữ riêng. `FINISHED` mới là đủ kết quả; `INCOMPLETE` hoặc `ALL_SOURCES_ATTEMPTED_WITH_GAPS` còn thiếu dự đoán. Chỉ số loại mẫu lỗi/chưa phân loại khỏi mẫu số, nên luôn đọc cùng coverage. Khi chưa có dự đoán, chỉ số là `N/A`.

Chỉ số tính theo bản ghi nguồn, khác benchmark prepared slices. CWE là nhãn tham chiếu; model D chỉ dự đoán Yes/No. Không có `lr_weights.json` hay trọng số mới vì bộ này không train lại.

## Nguồn và file cá nhân

Dựa trên [QCRI/llmxcpg](https://github.com/qcri/llmxcpg); giữ nguyên `LICENSE`. Model Q/D công bố trên Hugging Face, được ghim revision trong notebook. Nguồn dữ liệu và checksum nằm trong bundle; hướng dẫn chi tiết ở `kaggle/READY_TO_UPLOAD/START_HERE.md`.

Bộ GitHub này không kèm tài khoản, credentials, kết nối notebook cá nhân hoặc kết quả chạy cũ. Mỗi người đăng nhập tài khoản riêng và truyền `--kernel` của mình. `.gitignore` loại `.venv/`, `results/` và file cấu hình bí mật khỏi commit.
