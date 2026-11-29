# Một lần Run All cho toàn bộ TEST của 4 dataset — v7

Bản này mặc định bắt đầu **một lượt full mới từ 0/269 nguồn**, không tự lấy 25 kết quả SVEN cũ. Không train lại; chạy suy luận trên Kaggle không cần API token. Tự kéo Output về máy qua API cần đăng nhập Kaggle CLI trên máy cá nhân.

## Hai file để chạy

1. Import `llmxcpg_full_pipeline.ipynb` mới.
2. Cập nhật Kaggle Dataset chứa `llmxcpg_full_pipeline_bundle.zip` mới rồi Add Input. Notebook yêu cầu **full-test-v7**, không dùng ZIP v5/v6 cũ.
3. Chọn **GPU T4 ×2**, bật **Internet**. Để tự kéo kết quả về máy qua API, chọn **Save Version → Save & Run All**. Mỗi dataset được xử lý lần lượt: SVEN → ReposVul → FormAI → PrimeVul. Nếu chỉ bấm Run All trong editor, tải ZIP thủ công ở ô cuối hoặc lưu version có Output trước khi dùng `pull`.

## Chạy trên Kaggle, tự thu kết quả về máy

Trên máy cá nhân, mở terminal tại thư mục repo vừa clone hoặc giải nén (thư mục có `cli.py`), cài CLI một lần:

```powershell
python -m pip install -r kaggle/requirements-local.txt
```

Đăng nhập một lần bằng trình duyệt:

```powershell
kaggle auth login
```

Nếu đang dùng `.venv` của repo nhưng chưa activate, dùng `.\.venv\Scripts\kaggle.exe auth login` và `.\.venv\Scripts\python.exe cli.py ...`. Có thể dùng `KAGGLE_API_TOKEN` hoặc file credentials sẵn có thay cho OAuth theo [hướng dẫn chính thức](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication). Không cần gửi token vào chat hay đưa vào notebook; `CHECKPOINT_DATASET=None` vẫn chạy bình thường.

Lấy `USER/NOTEBOOK` từ URL `https://www.kaggle.com/code/USER/NOTEBOOK`. Sau khi bắt đầu **Save & Run All** trên Kaggle, chạy ở terminal trên máy:

```powershell
python cli.py pull --kernel USER/NOTEBOOK --wait
```

Lệnh chờ saved run kết thúc, tải ZIP Output về máy, tự giải nén, hiện bảng **Precision / Recall / F1-Score / Accuracy / Classified / Coverage** cho từng dataset và tổng micro. Lần tải thành công đầu tiên ghi nhớ kernel; lần sau dùng `python cli.py pull --wait`. Có thể truyền URL đầy đủ qua `--kernel`, hoặc ghim version bằng `USER/NOTEBOOK/2`. CLI chỉ tải kết quả, không tự upload/chạy notebook. `--wait` theo dõi saved run trên Kaggle, không theo dõi phiên editor chưa lưu. Máy cần còn bật và có mạng trong lúc chờ/tải.

File thu về:

```text
results/
  table_results.json          Bảng chỉ số thực tế, trạng thái và coverage
  dataset_metrics.csv         Chỉ số riêng từng dataset
  suite_metrics.json          Tổng hợp và số mẫu lỗi/chưa phân loại
  all_predictions.csv         Yes/No, xác suất, nhãn, CWE tham chiếu từng nguồn
  unclassified_sources.csv    Các nguồn chưa có dự đoán thành công
  latest.json                 Đường dẫn lượt tải mới nhất
  kaggle/<thời điểm>/
    artifacts/                ZIP gốc tải về
    run/                      Toàn bộ artifact xuất: code, query, slice, logits, log
```

Mỗi lần tải có thư mục riêng để giữ các kết quả trước; các bảng ở `results/` cập nhật theo lần tải thành công gần nhất. `INCOMPLETE` hoặc `ALL_SOURCES_ATTEMPTED_WITH_GAPS` vẫn được tải để kiểm tra nhưng không được báo là pipeline hoàn tất. Khi chưa có dự đoán, chỉ số hiện `N/A`. Bảng này đánh giá theo bản ghi nguồn, không phải Table 4 của repo Light-Weight. Pipeline dùng checkpoint Q/D công bố và không train lại, nên không sinh `lr_weights.json` hay trọng số Q/D mới.

Nếu không dùng API, tải `_export.zip` (hoặc `checkpoint_latest.zip`) từ Kaggle rồi nhập trên máy:

```powershell
python cli.py pull --from-zip "C:\Users\TEN_BAN\Downloads\TEN_LUOT_export.zip"
```

`_summary.zip` chỉ chứa bảng tổng hợp nên không thay cho export đầy đủ. Nếu Output cũ chứa nhiều `_export.zip`, chọn `--run-name TEN_THU_MUC_LUOT_CHAY`. Chi tiết lệnh tải/trạng thái: [Kaggle kernels CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

Các cấu hình đã đặt sẵn:

```python
DATASETS = ["sven", "reposvul", "formai", "primevul"]
LIMIT = None
RUN_LABEL = "full_test_final"
AUTO_RESUME = False
RESUME_FROM = None
IMPORT_V5_FROM = None
CHECKPOINT_DATASET = None
CHECKPOINT_SECONDS = 600
```

Giữ nguyên để chạy full từ đầu. Lần đầu thư mục kết quả mới phải báo **classified 0/269**, không phải 25/269. Chạy lại đúng thư mục trong cùng phiên sẽ dùng tiến độ của lượt này, không xoá hoặc tính lại phần đã hoàn tất.

## Phạm vi dữ liệu

| Dataset | Bản ghi code nguồn | Bản ghi TEST tham chiếu | Ngưỡng P(Yes) |
|---|---:|---:|---:|
| SVEN | 41 | 254 | 0.334 |
| ReposVul | 120 | 120 | 0.193 |
| FormAI | 96 | 383 | 0.547 |
| PrimeVul | 12 | 80 | 0.594 |
| Tổng | 269 | 837 | Theo từng dataset |

Đây là toàn bộ TEST hiện có của bốn bộ được yêu cầu, không phải toàn bộ corpus gốc của tác giả. Không có giới hạn 5/50 mẫu. Không đưa file train/query-generation hoặc PKCO vào bundle full này.

Luồng thực hiện: **code gốc → Q sinh query → Joern tạo CPG và chạy query → execution path → slice mới → D phân loại Yes/No → metrics**. Số slice mới có thể khác 837; metrics tính theo bản ghi nguồn. Một nguồn có nhiều slice lấy max P(Yes). CWE trong CSV là nhãn tham chiếu; D không dự đoán CWE.

SVEN, FormAI và PrimeVul dùng nguồn từ ZIP tác giả đã pin hash/revision. ReposVul dùng trường `code` gốc trong từng bản ghi, đổi heading `File number N:` thành comment C để giữ số dòng. Có 3 bản ghi trùng code nhưng mâu thuẫn nhãn: giữ nguyên nhãn, đánh dấu `label_conflict`, báo thêm `conflict_free_metrics`.

## Kiểm tra trước khi tải trọng số

Notebook kiểm tra GPU, Java/Joern và checkpoint metadata/tokenizer. Preflight kiểm tra cửa sổ Q của đủ 269 nguồn, không tải trọng số, rồi probe Joern thật trước khi bắt đầu Q. Model Q, adapter D và base D được ghim revision cụ thể đã dùng trong kết quả trước; các dataset dùng cùng revision.

Q cần tải khoảng **65,5 GB** rồi quantize 4-bit; D cần base 4-bit và adapter. Cache nằm ngoài Output và dùng lại giữa các dataset. Q và D chạy trong process riêng. Model 32B vẫn có thể vượt RAM/VRAM hoặc giới hạn phiên Kaggle; kiểm tra CPU không thay thế được lượt chạy GPU thật.

Q có tối đa 3 lần thử mỗi cửa sổ, nhận lỗi Joern để sửa query. Nguồn dài được chia cửa sổ phủ đủ nội dung; Joern vẫn nhận toàn bộ nguồn. Không tự cắt code. Query không hợp lệ hoặc không tạo path được ghi rõ, không tự gán No để đủ số mẫu. Nếu một worker Q bị lỗi, các query hợp lệ đã lưu vẫn được đưa qua Joern và D, rồi suite tiếp tục dataset kế tiếp khi còn tài nguyên.

## Cách biết đã hoàn tất

- `FINISHED` và `full_pipeline_completed=true`: đủ Q/Joern/D cho mọi nguồn, không thiếu dự đoán.
- `ALL_SOURCES_ATTEMPTED_WITH_GAPS`: đã thử hết nguồn nhưng còn lỗi/no_paths; xem `unclassified_sources.csv`. Không được báo như 269 dự đoán thành công.
- `INCOMPLETE`: còn nguồn chưa xử lý xong hoặc tiến trình bị gián đoạn.

Kết quả gồm `all_predictions.csv`, `dataset_metrics.csv`, `suite_metrics.json`, `unclassified_sources.csv`, cùng thư mục riêng cho từng dataset. Theo dõi cả attempted, classified, coverage và lỗi; chỉ số Accuracy/Precision/Recall/F1 loại mẫu lỗi/no_paths khỏi mẫu số.

V7 lưu hợp đầy đủ backward slice nodes, không ghi mọi backward path lặp lại, không tạo ba bản path và không nén lại toàn bộ cây sau từng mẫu. JSON/CSV ghi nguyên tử; input không đổi không bị ghi lại. Các lần thử query, prompt, lỗi compiler, slice và logits được giữ để kiểm tra.

## Lưu tiến độ không cần API

Để `CHECKPOINT_DATASET=None`. Cứ 10 phút tạo checkpoint có manifest SHA256 ở `/tmp/llmxcpg_checkpoints/`; giữ hai bản local. Ô đang chạy có liên kết tải, và bản mới nhất được chép sang **Output → checkpoint_latest.zip**. Thỉnh thoảng tải ZIP về máy, nhất là trước khi kết thúc phiên. Nếu toàn bộ VM mất thì phần local chưa tải có thể mất.

Để tiếp tục sau khi chuyển phiên, Add Input checkpoint của đúng bundle này rồi bật `AUTO_RESUME=True`, hoặc đặt `RESUME_FROM` tới ZIP/thư mục đã giải nén. Giữ cùng model/revision/cấu hình. `RETRY_FAILED_QUERIES=False` mặc định chỉ tiếp tục phần dang dở; đặt True nếu chủ động muốn thử lại nhóm Q đã hết lượt.

Khi xong, tải ZIP `_export.zip`; `_summary.zip` chỉ là bảng tổng hợp. Checkpoint tiến độ không chứa trọng số Q/D; VM mới có thể vẫn cần tải lại model.

## Kết quả cũ và backup tuỳ chọn

Bộ v6 cũ cùng checkpoint chứa 25 dự đoán SVEN được giữ ở `kaggle/ARCHIVE_V6_4c47d269846f/`; không tự trộn vào lượt v7 mới. Không cần Add Input checkpoint cũ để bắt đầu lần full mới.

Nếu sau này muốn backup tự động ngoài VM, có thể đặt `CHECKPOINT_DATASET="owner/private-checkpoint-dataset"` và cấp Secret `KAGGLE_API_TOKEN` cho notebook. Dataset đích phải là Dataset private riêng đã tạo. Đây là tuỳ chọn; `None` không cản việc suy luận. Theo dõi `checkpoint_state.json`, đợi Dataset xử lý xong sau trạng thái `remote_state=submitted`.

Quy tắc Joern tham khảo [Data-Flow Steps](https://docs.joern.io/cpgql/data-flow-steps/) và [Filter Steps](https://docs.joern.io/cpgql/filter-steps/). API backup tham khảo [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md).
