# D-only: đánh giá trên slice có sẵn

Bộ này chỉ chạy **prepared test slice → model D → predictions/metrics**. Bộ FULL PIPELINE cần dùng nằm ở `kaggle/READY_TO_UPLOAD`.

1. Import `llmxcpg_inference.ipynb` từ `kaggle/D_ONLY`.
2. Add Input dataset tạo từ `llmxcpg_inference_bundle.zip` cùng thư mục.
3. Chọn GPU T4 ×2, bật Internet, Run All.

Mặc định chạy đủ 80 mẫu PrimeVul; có thể đổi `DATASET` sang FormAI, SVEN, ReposVul, PKCO. Đây là prepared-slice evaluation, không có Q/Joern hoặc slice mới. Model D dùng checkpoint đã train trên Hugging Face; không fine-tune.

Các kết quả D-only đã xuất trước đây vẫn là kết quả thí nghiệm riêng. Không dùng ZIP D-only để chạy tiếp full pipeline vì nó không có query/CPG/slice mới từ Q/Joern.
