# Inference với checkpoint D đã huấn luyện

Thư mục này chạy **LLMxCPG-D trên test slice có sẵn**, không train lại. Notebook D-only nằm riêng ở [kaggle/D_ONLY](../kaggle/D_ONLY/), hướng dẫn tại [D_ONLY.md](../kaggle/D_ONLY.md). Để chạy đầy đủ code gốc → Q → Joern → slice mới → D, dùng [bộ upload full pipeline](../kaggle/READY_TO_UPLOAD/) và [START_HERE](../kaggle/START_HERE.md).

Trên Linux/GPU, cài `inference/requirements.txt` trong môi trường có PyTorch CUDA rồi chạy từ gốc repo:

```bash
python -m inference.evaluate --dataset primevul --run-dir outputs/primevul_test
```

Dataset hỗ trợ: `primevul`, `formai`, `sven`, `reposvul`, `pkco`. Mặc định dùng toàn bộ test set. Base được đọc từ cấu hình adapter `QCRI/LLMxCPG-D`, checkpoint revisions được chốt trong run. `eval()`, `inference_mode()` và đóng băng tham số bảo đảm không cập nhật trọng số. Cần hai GPU có ít nhất 12 GiB VRAM trống mỗi GPU, hoặc một GPU có ít nhất 28 GiB; đây chỉ là kiểm tra tối thiểu, không bảo đảm mọi input đều vừa bộ nhớ.

Nếu trọng số đã có ở local/Kaggle Input:

```bash
python -m inference.evaluate --dataset primevul --run-dir outputs/primevul_local --d-model /path/to/adapter --d-base-model /path/to/base
```

Các đường dẫn phải trỏ tới thư mục snapshot chứa config và đủ trọng số tương ứng. Chỉ có adapter không thay thế cho base model.

Mỗi mẫu được ghi nguyên tử vào `samples/`. Chạy lại cùng lệnh sẽ bỏ qua các mẫu đã thành công. Đổi dữ liệu, prompt, code hoặc cấu hình phải dùng run-dir mới. File còn trên đĩa mới có thể resume. Kết quả gồm CSV, JSONL, metrics, log/metadata và ZIP đầy đủ. Xuất lại trên CPU, không nạp model:

```bash
python -m inference.evaluate --run-dir outputs/primevul_test --stage export
```

Mẫu lỗi, quá dài và chưa chạy được ghi riêng; không đổi chúng thành nhãn an toàn. Threshold đã chốt theo dataset; không tìm threshold trên test. Metrics mô tả D trên prepared slices, không đại diện cho Q/Joern hoặc source-program evaluation.

`detect_inference.py` là launcher Unsloth gốc của tác giả, giữ để đối chiếu source; bộ Kaggle dùng `evaluate.py` và backend Transformers/PEFT. Chưa xác nhận hai backend cho kết quả giống từng bit hoặc tái hiện số liệu paper.
