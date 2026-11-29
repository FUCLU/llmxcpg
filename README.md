# LLMxCPG — full pipeline trên Kaggle

Repo này đóng gói pipeline dùng checkpoint công bố của bài **LLMxCPG: Context-Aware Vulnerability Detection Through Code Property Graph-Guided Large Language Models** (USENIX Security 2025).

Luồng chạy: **code C/C++ gốc → LLMxCPG-Q sinh query → Joern/CPG → execution path → slice mới → LLMxCPG-D → Yes/No, xác suất và metrics**. Q và D đã được fine-tune; chạy mặc định không train lại.

## Chạy ngay trên Kaggle

```bash
git clone https://github.com/TKayyyy/llmxcpg.git
cd llmxcpg
```

1. Import [`kaggle/READY_TO_UPLOAD/llmxcpg_full_pipeline.ipynb`](kaggle/READY_TO_UPLOAD/llmxcpg_full_pipeline.ipynb) vào notebook Kaggle của bạn.
2. Tạo một Kaggle Dataset từ [`llmxcpg_full_pipeline_bundle.zip`](kaggle/READY_TO_UPLOAD/llmxcpg_full_pipeline_bundle.zip), rồi **Add Input** Dataset đó vào notebook. Phải dùng notebook và ZIP trong cùng bộ. Kaggle tự giải nén ZIP cũng được hỗ trợ.
3. Chọn **GPU T4 ×2**, bật **Internet**, giữ cấu hình mặc định.
4. Chọn **Save Version → Save & Run All** để lưu Output và có thể kéo về máy qua API.

Hướng dẫn đầy đủ: [`kaggle/START_HERE.md`](kaggle/START_HERE.md).

Mặc định `LIMIT=None`, `AUTO_RESUME=False`, bắt đầu lượt mới và xử lý lần lượt:

| Dataset | Bản ghi nguồn | TEST slice tham chiếu | Ngưỡng P(Yes) |
|---|---:|---:|---:|
| SVEN | 41 | 254 | 0.334 |
| ReposVul | 120 | 120 | 0.193 |
| FormAI | 96 | 383 | 0.547 |
| PrimeVul | 12 | 80 | 0.594 |
| Tổng | 269 | 837 | Theo dataset |

Đây là toàn bộ TEST hiện có của 4 bộ trên, không phải toàn bộ corpus dùng trong paper. ReposVul giữ nguyên 3 bản ghi mâu thuẫn nhãn và có metrics riêng khi loại chúng. PKCO được giữ trong `data/` để tham khảo/D-only; chưa có mapping nguồn để đưa vào full pipeline. Số slice mới do Joern sinh có thể khác 837; metrics full pipeline tính theo bản ghi nguồn.

## Dataset đã có trong repo

- [`data/`](data/): toàn bộ 9 file JSON dataset hiện có, gồm 5 TEST set, 2 bộ query-generation và 2 bộ train Q/D.
- [`data/upstream/all_source_code.zip`](data/upstream/all_source_code.zip): archive mã nguồn gốc công bố tại `QCRI/LLMxCPG-Code`, ghim revision và SHA256 trong file metadata đi kèm.
- [`data/dataset_manifest.json`](data/dataset_manifest.json): số bản ghi, dung lượng và SHA256 của các JSON.
- ZIP Input Kaggle: đã đóng gói code runtime, prompt, 4 TEST set và 269 nguồn cần cho lượt chạy mặc định; không cần tải lại dataset từ link ngoài trước khi import.

Xem [`data/README.md`](data/README.md) để phân biệt dữ liệu TEST với train/query-generation. Notebook mặc định chỉ đánh giá TEST; các file train/query-generation không được thêm vào lượt đánh giá để bù mẫu.

Trọng số Q/D không nằm trong GitHub repo. Notebook tải checkpoint đã ghim revision từ Hugging Face; Q cần khoảng **65,5 GB** trước khi nạp 4-bit, D cần base và adapter. Cache dùng lại giữa các dataset. T4 ×2 là cấu hình hướng dẫn, không bảo đảm mọi mẫu vừa RAM/VRAM hoặc giới hạn phiên Kaggle.

## Kéo kết quả về máy cá nhân

Máy cá nhân cần Python 3.11 trở lên, không cần GPU, PyTorch hoặc Joern. PowerShell tại thư mục vừa clone:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r kaggle/requirements-local.txt
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\python.exe cli.py pull --kernel YOUR_USER/YOUR_NOTEBOOK --wait
```

Đăng nhập tài khoản Kaggle của chính bạn. Thay `YOUR_USER/YOUR_NOTEBOOK` bằng URL suffix của notebook vừa chạy; cũng có thể truyền URL có đuôi `/edit`. Lần tải thành công đầu tiên ghi nhớ kernel; lần sau dùng `python cli.py pull --wait`. API cần version có Output đã lưu; Run All trong editor chưa đủ.

Trên Linux/macOS dùng `.venv/bin/python` và `.venv/bin/kaggle`. Nếu tải ZIP bằng trình duyệt, có thể nhập không cần API:

```powershell
.\.venv\Scripts\python.exe cli.py pull --from-zip "DUONG_DAN\TEN_LUOT_export.zip"
```

Kết quả gồm `results/table_results.json`, `dataset_metrics.csv`, `suite_metrics.json`, `all_predictions.csv`, `unclassified_sources.csv`. ZIP gốc và toàn bộ query/slice/log được giữ riêng dưới `results/kaggle/<thoi_diem>/`. Không có trọng số mới vì pipeline mặc định chỉ suy luận.

`FINISHED` mới là đủ Q/Joern/D cho mọi nguồn. `INCOMPLETE` hoặc `ALL_SOURCES_ATTEMPTED_WITH_GAPS` còn thiếu dự đoán. Mẫu lỗi/no_paths không tự bị gán SAFE và bị loại khỏi mẫu số Accuracy/Precision/Recall/F1; luôn đọc cùng coverage. `N/A` nghĩa là chưa có dự đoán để tính chỉ số. CWE là nhãn tham chiếu, D chỉ dự đoán Yes/No.

## Build lại từ source và dataset đã commit

Không cần thư mục cache `tmp/` từ máy tác giả bản đóng gói:

```powershell
python kaggle/build_full_pipeline.py
```

Builder mặc định đọc archive và metadata trong `data/upstream/`, kiểm tra hash nguồn, rồi tạo lại notebook/ZIP dưới `kaggle/READY_TO_UPLOAD/`. Các flag `--source-zip`, `--source-metadata`, `--output-dir` hỗ trợ đường dẫn khác.

Trên Linux có GPU, JDK 21 và Joern 4.0.408, có thể chạy input code gốc riêng:

```bash
pip install -r reproduction/requirements.txt
bash pipeline.sh --input /path/to/raw_test.json --run-dir outputs/my_run --threshold 0.594 --joern /path/to/joern
```

Input là JSON chứa trường `code` gốc và `label`, hoặc một file C/C++ đơn lẻ. Không đưa prepared slice vào như code gốc. Xem [`reproduction/README.md`](reproduction/README.md) và [`methodology.md`](methodology.md).

## Source và kiểm chứng

- `reproduction/`: runner Q/Joern/D, chuẩn bị TEST, checkpoint, export, tải kết quả và kiểm tra.
- `queries/`, `prompts/`: query generation, slicing và prompt.
- `training/`: source fine-tune Q/D gốc, chỉ cần khi muốn train model khác.
- `inference/`: suy luận D-only; khác thí nghiệm full pipeline.
- `kaggle/D_ONLY/`: notebook D-only tùy chọn, không thay thế bộ `READY_TO_UPLOAD`.

Đã kiểm tra checksum/mapping nguồn, build notebook/Input, bản clone độc lập, xuất/nhập ZIP và mô phỏng luồng đủ 269 nguồn bằng Q/Joern/D giả. Các kiểm tra này không chứng minh accuracy hay bảo đảm chạy vừa GPU. **Chưa xác nhận một lượt trọn Q 32B → Joern thật → D 32B trên Kaggle**. Notebook có model preflight và probe Joern thật trước khi tải Q.

Kiểm tra phần đóng gói/tải kết quả bằng thư viện chuẩn Python:

```bash
python -m unittest reproduction.test_artifact_io reproduction.test_kaggle_pull reproduction.test_github_release -v
```

## Nguồn và trích dẫn

Fork/đóng gói từ [QCRI/llmxcpg](https://github.com/qcri/llmxcpg), giữ nguyên [`LICENSE`](LICENSE). Model công bố tại [QCRI/LLMxCPG-Q](https://huggingface.co/QCRI/LLMxCPG-Q) và [QCRI/LLMxCPG-D](https://huggingface.co/QCRI/LLMxCPG-D). Dataset nguồn được ghim provenance trong `data/` và bundle.

```bibtex
@inproceedings{lekssays2025llmxcpg,
  title={LLMxCPG: Context-Aware Vulnerability Detection Through Code Property Graph-Guided Large Language Models},
  author={Lekssays, Ahmed and Mouhcine, Hamza and Tran, Khang and Yu, Ting and Khalil, Issa},
  booktitle={34th USENIX Security Symposium (USENIX Security 25)},
  pages={489--507},
  year={2025}
}
```
