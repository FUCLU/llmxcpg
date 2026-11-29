# LLMxCPG — Methodology & Source Code Survey

## 1. Vấn đề và mục tiêu nghiên cứu

### 1.1. Vấn đề nghiên cứu

Các phương pháp phát hiện lỗ hổng dựa trên học sâu vẫn có hạn chế về độ chính xác và độ bền vững. Paper dẫn các nghiên cứu cho thấy accuracy có thể giảm tới 45% trên dữ liệu được kiểm chứng nghiêm ngặt và hiệu năng suy giảm khi code thay đổi cú pháp nhưng giữ nguyên ngữ nghĩa.

Việc phân tích mã nguồn thô còn đưa vào nhiều nội dung không liên quan, tăng lượng token và khiến mô hình khó tập trung vào đặc điểm lỗ hổng. Các cách tiếp cận ở cấp hàm cũng có thể bỏ sót quan hệ liên hàm, liên tệp. Đây là động cơ nghiên cứu trong §1, không phải kết luận rằng mọi baseline đều giảm đúng 45%.

### 1.2. Mục tiêu nghiên cứu

LLMxCPG kết hợp Code Property Graph (CPG) với Large Language Models (LLM) để xây dựng code slice cô đọng, tập trung vào ngữ cảnh liên quan đến lỗ hổng, rồi phân loại vulnerable/safe.

Phương pháp hướng tới giảm nội dung không cần thiết và hỗ trợ phân tích quan hệ liên hàm. **Việc giữ đủ ngữ cảnh là mục tiêu cần đánh giá, không phải bảo đảm trên mọi mẫu:** query hoặc slice thiếu thông tin vẫn có thể dẫn đến phân loại sai.

## 2. Phương pháp đề xuất trong bài báo

### 2.1. Thành phần và vai trò

| Thành phần | Vai trò | Đầu ra chính |
|---|---|---|
| **LLMxCPG-Q**, fine-tune từ `Qwen2.5-Coder-32B-Instruct` | Sinh CPGQL từ code để tìm đường đi nghi ngờ liên quan lỗ hổng | Danh sách query |
| **Joern / CPGQL** | Tạo CPG và thực thi query | Node, execution/taint paths và thông tin phụ thuộc |
| **Slice construction** | Kết hợp path, interacters và backward slicing | Code slice đưa vào D |
| **LLMxCPG-D**, fine-tune từ `QwQ-32B-Preview` | Phân loại code slice | Xác suất và nhãn vulnerable/safe |

Q sinh truy vấn; việc thực thi truy vấn và dựng slice thuộc các bước phân tích tiếp theo. D trong pipeline đánh giá dùng logits để phân loại nhị phân; không nên mô tả là có đầu ra giải thích reasoning nếu chưa kiểm chứng.

### 2.2. CPG, CPGQL và Joern

CPG hợp nhất ba dạng biểu diễn:

- **AST:** cấu trúc cú pháp.
- **CFG:** luồng điều khiển.
- **PDG:** phụ thuộc dữ liệu và điều khiển.

Joern tạo và truy vấn CPG bằng CPGQL. Các truy vấn chọn node và truy dấu luồng dữ liệu, chẳng hạn từ source đến sink bằng `reachableByFlows`. Có một đường đi trong kết quả phân tích tĩnh **không đồng nghĩa** đã chứng minh có lỗ hổng thực thi.

### 2.3. Luồng xử lý tổng thể

```mermaid
flowchart TD
    A["Mã nguồn C/C++"] --> B["LLMxCPG-Q sinh CPGQL"]
    A --> C["Joern tạo CPG"]
    B --> D["Thực thi query, lấy execution paths"]
    C --> D
    D --> E["Interacters và backward slicing"]
    E --> F["Code slice"]
    F --> G["LLMxCPG-D: logits No/Yes"]
    G --> H["Threshold → nhãn và metrics"]
```

Đây là dòng xử lý logic từ paper, chưa phải chuỗi command đã được kiểm chứng end-to-end trong repo.

### 2.4. Sinh truy vấn và xây dựng slice

1. **Taint/execution path extraction:** Q sinh CPGQL; Joern thực thi trên CPG để lấy paths (§3.2.1, Listing 1).
2. **Interacters:** tìm identifier có số dòng trùng với ít nhất một phần tử trên execution path (§3.2.2, Listing 2).
3. **Backward slicing:** tìm các thành phần ảnh hưởng tới path và interacters qua quan hệ phụ thuộc (§3.2.3, Listing 3). Paper minh họa bằng `execution_path_and_interacters.reachableByFlows(cpg.all)`.

Paper minh họa việc rút một hàm 85 dòng còn 18 dòng ở §3.3, Listing 4. Đây là chọn ngữ cảnh theo quan hệ chương trình, không phải cắt một số dòng cố định.

**Tạo dữ liệu training Q:** DeepSeek-v3 sinh query ứng viên, Joern kiểm tra, gửi lỗi để sửa tối đa hai lượt bổ sung; loại nếu vẫn thất bại sau ba lượt (§4.2, Figure 5). Quy trình này cần phân biệt với inference bằng checkpoint Q đã fine-tune.

**Chất lượng query:** Table 2 ghi 1.278/1.278 query hợp lệ cho Q, so với 132 cho DeepSeek-v3 và 19 cho Qwen2.5-Coder-32B-Instruct. Query hợp lệ về cú pháp/thực thi chưa bảo đảm đúng ngữ nghĩa hoặc đúng CWE (§4.3.1).

### 2.5. Phân loại bằng LLMxCPG-D

D nhận code slice kèm prompt. Paper lấy hai vector của token `No` (safe) và `Yes` (vulnerable) từ `lm_head` để tạo head phân loại, rồi áp dụng softmax.

- Paper: vulnerable khi `P(vulnerable | x) > γ`.
- Source: vulnerable khi `probability_vulnerable >= threshold`.
- Khác biệt dấu so sánh chỉ tác động khi xác suất bằng đúng threshold.
- Pipeline dùng xác suất từ logits, không chỉ gọi `.generate()` để lấy câu trả lời tự do.

Chạy D trên **slice đã chuẩn bị sẵn** là đánh giá D trên đầu vào của pipeline. Chạy D trên **code nguyên bản, bỏ slicing** là thí nghiệm no-slicing. Cả hai đều chưa chứng minh đã tái hiện toàn bộ Q → Joern → slicing → D.

## 3. Dataset và phạm vi đánh giá

### 3.1. Vai trò các dataset

| Dataset | Vai trò | Đặc điểm |
|---|---|---|
| **FormAI-v2** | Training và đánh giá | Chương trình C sinh bởi LLM; nhãn dựa trên ESBMC, tác giả ánh xạ lỗi sang CWE |
| **PrimeVul** | Training và đánh giá | Dữ liệu thực tế; dataset gốc dùng de-duplication và chia thời gian |
| **SVEN** | Đánh giá tổng quát hóa | Dữ liệu không dùng để training trong thí nghiệm của tác giả |
| **ReposVul** | Đánh giá cấp project | Tác giả lấy mẫu, không đánh giá toàn bộ corpus |
| **PKCO-25** | Đánh giá CVE sau mốc tri thức | Có trong paper chính §4.4.2/Table 7 và Artifact Appendix; ngoài bốn dataset nhóm ưu tiên |

Nhóm CWE được nghiên cứu gồm 119, 120, 121, 122, 125, 190, 415, 416 và 787. Không mặc định mọi dataset đều có đủ các CWE này. Cách chia thời gian của PrimeVul gốc cũng chưa chứng minh các file JSON trong repo giữ nguyên split đó.

### 3.2. Đối chiếu số lượng dữ liệu

| Dataset test | Số mẫu trong paper | Bản ghi JSON trong repo | Nhãn dương / âm trong repo |
|---|---:|---:|---:|
| FormAI | 383 (Table 1) | 383 | 185 / 198 |
| PrimeVul | 80 (Table 1) | 80 | 40 / 40 |
| SVEN | 518 (Table 1) | **254** | 129 / 125 |
| ReposVul | 120 (Table 1, §4.4.2) | 120 | 60 / 60 |
| PKCO-25 | §4.4.2 nêu **60**, sau đó **114** | **138** | 69 / 69 |

**[CHECK]** Cần giải thích đơn vị mẫu: chương trình/hàm gốc, code slice hay bản ghi đánh giá. Số lượng khớp chưa chứng minh cùng sample IDs; số lượng khác chưa đủ để kết luận dataset sai. Riêng PKCO-25, paper có bất nhất nội tại về số mẫu nên cần chốt manifest trước khi so sánh.

Các file training/chuẩn bị query trong repo:

| File | Số bản ghi [SOURCE] |
|---|---:|
| `data/formai_query_generation.json` | 10.324 |
| `data/primevul_query_generation.json` | 2.620 |
| `data/llmxcpg_query_train.json` | 1.072 |
| `data/llmxcpg_detect_train.json` | 2.389 |

**[CHECK]** Chưa xác nhận đầy đủ quá trình biến các mẫu nguồn thành dữ liệu fine-tuning Q/D, cách loại mẫu lỗi và các split tương ứng.

### 3.3. Nhãn, trùng lặp và định danh [SOURCE / CHECK]

- Training D dùng nhãn `Yes/No`; một số tập test dùng `VULNERABLE/BENIGN`. Phải kiểm tra ánh xạ nhãn ở từng bước.
- Có **17 bản ghi FormAI test**, tương ứng **7 input khác nhau**, trùng nguyên văn input trong training D. Đây là trùng lặp đầu vào đã xác nhận; chưa đủ để khẳng định cùng chương trình gốc hoặc checkpoint công bố đã được train trên các bản ghi đó.
- Nhiều bản ghi có thể chứa cùng code slice. Không dùng riêng hash của code để làm ID duy nhất cho bản ghi.
- Manifest cần có ít nhất: `sample_id` ổn định, dataset/split, ID mẫu gốc nếu có, nhãn, CWE, hash input và quan hệ mẫu gốc → slice. Kiểm tra trùng lặp cả theo ID nguồn lẫn nội dung.

## 4. Cấu hình và kết quả công bố

### 4.1. Paper, script và checkpoint là các nguồn cấu hình khác nhau

| Hạng mục | Paper | Script training Q [SOURCE] | Script training D [SOURCE] |
|---|---|---|---|
| Framework training | LLaMA-Factory + LoRA (§4.2) | Unsloth + TRL | Unsloth + TRL |
| LoRA rank / alpha | 8 / 4 | 8 / 16 | 32 / 64 |
| Learning rate | `1e-4` | `2e-4` | `4e-4` |
| Epochs | Chưa chốt từ phần cấu hình đã đối chiếu | 4 | 2 |
| Max sequence length | Q được fine-tune với giới hạn 32K (§5) | 28.000 | 8.128 |

Các giá trị script là **default CLI**, không phải bằng chứng về tham số thực tế của checkpoint tác giả dùng.

Các thông tin liên quan đến D:

- `inference/detect_inference.py` khởi tạo PEFT với `r=64, lora_alpha=128` rồi gọi `load_adapter`.
- `QCRI/LLMxCPG-D/adapter_config.json` ở snapshot Hugging Face đã đối chiếu khai báo `r=64, lora_alpha=32, use_rslora=true` và base `unsloth/qwq-32b-preview-bnb-4bit` [M1].
- **[CHECK]** Cần chốt model revision và xác nhận cấu hình adapter sau khi load; chưa kết luận từ các khác biệt trên rằng adapter không load được.
- Paper dùng A100 80GB, Ubuntu 22.04; query inference dùng vLLM, detection inference dùng Unsloth. Đây là môi trường tác giả, không phải cấu hình đã chạy thành công của nhóm.

### 4.2. Classification thresholds

| Dataset | Paper §4.2 | Default trong source |
|---|---:|---:|
| PrimeVul | 0.594 | 0.594 |
| FormAI | 0.547 | 0.547 |
| SVEN | 0.334 | 0.334 |
| ReposVul | **0.193** | **0.307** |

Paper chọn threshold bằng dữ liệu validation, nêu việc lấy mẫu 20 điểm và tìm ngưỡng tối đa hóa accuracy (Appendix D). Source `--find-optimal` tìm ngưỡng trên chính các kết quả đang được đánh giá, mặc định từ 0.1 đến 0.9 với bước 0.01; Appendix D mô tả tìm trong [0, 1].

**[CHECK]** Phải ghi threshold và nguồn chọn ngưỡng. Không bật `--find-optimal` trên test set rồi báo như kết quả test độc lập. Với ReposVul, có thể báo riêng cấu hình paper và cấu hình source, ghi rõ khác biệt.

### 4.3. Metrics tác giả công bố [PAPER]

| Dataset | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| FormAI (Table 3) | 0.8146 | 0.8097 | 0.8054 | 0.8075 |
| PrimeVul (Table 3) | 0.7250 | 1.0000 | 0.4500 | 0.6206 |
| SVEN (Table 5) | 0.6020 | 0.5590 | 0.9534 | 0.7048 |
| ReposVul (Table 7) | 0.6340 | 0.5420 | 0.7000 | 0.6100 |

Đây là mốc tham khảo. Nhóm phải tính lại từ predictions trên manifest đã chốt, kèm confusion matrix, threshold và số mẫu lỗi/bị bỏ qua. Chưa có metrics thực nghiệm của nhóm trong tài liệu này.

## 5. Đối chiếu repository và khả năng tái hiện

### 5.1. Ánh xạ phương pháp sang source [SOURCE]

Repository: [qcri/llmxcpg](https://github.com/qcri/llmxcpg), commit `fd7af0df8d2221ec196b85bc460da5cb40f6866c`.

| File/thư mục | Vai trò xác nhận từ source | Trạng thái |
|---|---|---|
| [queries/generate_and_run_queries.py](queries/generate_and_run_queries.py) | Gọi LLM qua API, sinh query, import project vào Joern và trích paths | Đã đọc; chưa chạy với model/Joern thật |
| [queries/Components/model.py](queries/Components/model.py) | Client vLLM/DeepSeek và parser query | Đã kiểm tra parser cục bộ |
| [queries/Components/joern_manager.py](queries/Components/joern_manager.py) | Import/delete project, chạy query và đọc kết quả | Đã đọc; chưa xác nhận runtime Joern |
| [queries/construct_slice.py](queries/construct_slice.py) | Chạy lại query, lấy path và dựng snippet | Đã đọc; phát hiện schema không khớp bước trước |
| [queries/Components/slice.py](queries/Components/slice.py), [enhancer.py](queries/Components/enhancer.py), [c_parser.py](queries/Components/c_parser.py) | Loại dòng trùng trong từng path, chọn dòng và bổ sung biên khối lệnh | Chưa đủ bằng chứng thực hiện đầy đủ Listings 2–3 |
| [inference/detect_inference.py](inference/detect_inference.py) | D inference, threshold, metrics và output | Đã đọc; chưa load checkpoint để chạy |
| [training/](training/) | Fine-tuning Q và D | Đã đọc config và loader; chưa training |
| [prompts/](prompts/) | Prompt dùng trong training/D inference; prompt Q inference còn được viết trong hàm `gen_query_prompt` | Cần đối chiếu từng đường chạy |
| [data/](data/) | Input cho query generation, training và D evaluation | Đã thống kê; provenance/manifest còn cần kiểm tra |
| [queries/docker-compose.yml](queries/docker-compose.yml), [Dockerfile](queries/Dockerfile) | Môi trường Joern và mã nguồn đóng gói cho server | Chưa build/chạy; cần chốt image/version |
| [requirements.txt](requirements.txt), [training/requirements.txt](training/requirements.txt) | Danh sách dependency | Chưa xác nhận một môi trường sạch chạy đủ các bước |
| [pipeline.sh](pipeline.sh) | File rỗng, 0 bytes | Không cung cấp lệnh orchestration end-to-end |
| [baselines/](baselines/) | VulBERTa, ReGVD, VulSim | Ngoài luồng chính; chưa tái hiện |

`inference/` hiện chỉ có script D. Script Q gọi một endpoint có sẵn; nó không tự khởi động vLLM để phục vụ model.

### 5.2. Khoảng cách giữa paper và implementation

**Vòng feedback tạo dữ liệu Q:** paper mô tả ba lượt thử, nhưng chưa thấy vòng lặp tương đương trong `generate_and_run_queries.py` hiện tại. Không mặc định script inference Q cũng tái tạo được quy trình tạo training data.

**Interacters và backward slicing:** luồng `construct_slice.py → merge → get_context → save_context` hiện lấy dòng trên path và thêm biên khối lệnh từ bộ phân tích code. Chưa thấy bước riêng thực hiện đầy đủ truy vấn interacters và backward slicing như Listings 2–3.

Một kiểm tra cô lập với `get_context` cho thấy nó có thể giữ `if (x > limit)` nhưng bỏ dòng định nghĩa `limit` nếu dòng đó không thuộc path. Điều này cho thấy việc thêm biên khối lệnh chưa đủ để bảo đảm thu thập dependency.

**[CHECK]** Cần truy vết một mẫu thật, từ query đến CPG nodes và snippet, rồi kiểm tra các biến/constant/điều kiện liên quan còn được giữ. Nếu phải bổ sung thuật toán, ghi rõ đó là thay đổi của nhóm để tái hiện phương pháp.

### 5.3. Các lỗi đã phát hiện, chưa sửa trong source

Các kiểm tra dưới đây là đọc source/kiểm tra cô lập trong phiên rà soát, không phải kết quả chạy end-to-end.

| Mã | Phát hiện | Bằng chứng và ảnh hưởng |
|---|---|---|
| R01 | Loader training D làm mất nhãn dương | Chỉ đổi `VULNERABLE` thành `Yes`, trong khi training JSON dùng `Yes/No`; kiểm tra cho kết quả 2.389 nhãn `No` |
| R02 | Schema Q → slicing không khớp | Q xuất `llm_queries` và `details.code`; constructor đọc `queries` và `code` ở cấp ngoài; kiểm tra nối hai bước gặp `KeyError: 'queries'` |
| R03 | Giới hạn cứng 50 mẫu | `dataset = dataset[:50]`; kiểm tra phân phối 73 mẫu chỉ giao xử lý 50 |
| R04 | Parser loại Markdown JSON hợp lệ | Parser yêu cầu dấu `}` liền với fence đóng; xuống dòng trước fence bị trả `wrong query` |
| R05 | Thiếu dependency Joern | Có import `cpgqls_client` nhưng không khai báo trong hai requirements; kiểm tra `--help` của script Q trong `.venv` hiện tại bị `ModuleNotFoundError` |

R01 phải xử lý nếu fine-tune D; không tự chứng minh checkpoint D công bố cũng được train với lỗi đó. R02–R05 cần xử lý khi chạy luồng Q/Joern/slicing. Vấn đề đầy đủ của thuật toán slicing được trình bày riêng ở mục 5.2.

### 5.4. D inference: input, output và đường dẫn

- CLI nhận dataset `primevul`, `formai`, `reposvul`, `pkco` hoặc `sven`.
- Default checkpoint là đường dẫn local `/workspace/QwQ-32B-Preview` và `/workspace/QCRI__LLMxCPG-D`, không phải đường dẫn đã tồn tại trên máy nhóm.
- Dataset cần `instruction`, `input` và nhãn từ `output` hoặc `gold`. Source nhận nhãn dương `VULNERABLE` hoặc `Yes`.
- Prompt và dataset dùng `./../prompts/...`, `./../data/...`. Vấn đề phụ thuộc **working directory**, không phải riêng CMD/PowerShell.
- Output gồm `_predictions.jsonl`, `_metrics.tsv` và `final_inference_results.tsv`. Predictions hiện không ghi `sample_id` hay `status`; cần adapter để lưu định danh và trạng thái theo manifest.

Artifact Appendix công bố các lệnh sau [A1]:

```bash
python inference/detect_inference.py primevul
python inference/detect_inference.py formai
python inference/detect_inference.py sven
python inference/detect_inference.py reposvul
```

Đây là lệnh tác giả công bố, **chưa phải lệnh đã chạy thành công tại môi trường nhóm**. Với relative paths hiện tại, cần điều chỉnh working directory/cách gọi hoặc sửa cách giải quyết đường dẫn; đồng thời cấu hình checkpoint và dependency. Lệnh chỉ thực hiện D evaluation trên dữ liệu đã chuẩn bị.

## 6. Ưu điểm, hạn chế và cách diễn giải kết quả

| Khía cạnh | Bằng chứng/nhận xét |
|---|---|
| **Giảm lượng code** | Paper báo cáo mức giảm 67,84%–90,93% tùy dataset; không phải bảo đảm trên mọi input |
| **Tập trung ngữ cảnh bảo mật** | Path và dependency giúp giảm nội dung không liên quan; slice thiếu ngữ cảnh vẫn có thể gây lỗi |
| **Hỗ trợ liên hàm/cấp project** | Có đánh giá trên tập con ReposVul; không suy rộng thành đã kiểm thử mọi dự án lớn |
| **Độ bền trước biến đổi code** | Paper đánh giá một số phép biến đổi giữ nguyên ngữ nghĩa (§4.6); không bao quát mọi thay đổi cú pháp |
| **Giới hạn phân tích tĩnh** | Khó biểu diễn các lỗ hổng phụ thuộc runtime, như race condition, hoặc lỗi thiết kế (§5) |
| **Phụ thuộc chất lượng query/slice** | Query chạy được chưa chắc chọn đúng CWE; cần đánh giá cả ngữ nghĩa và dependency được giữ |
| **Hiệu năng không đều giữa CWE** | Cần xem phân bố dữ liệu và kết quả từng CWE, không chỉ metric gộp |
| **Tài nguyên và context** | Hai mô hình 32B cùng Joern làm việc tái hiện cần kiểm tra GPU, thời gian, bộ nhớ và giới hạn context thực tế |

Paper báo cáo cải thiện F1 so với baseline; khi trình bày mức 15–40% cần giữ đúng phạm vi/cách tính của tác giả, không tự đổi thành “điểm phần trăm”. Nhóm nên so sánh từ metrics và predictions trên cùng tập mẫu.

Nếu thay model, quantization, slicing, prompt hoặc dữ liệu, cần ghi rõ đây là biến thể tái hiện. Chưa có benchmark tài nguyên của nhóm để kết luận định lượng về chi phí xử lý.

