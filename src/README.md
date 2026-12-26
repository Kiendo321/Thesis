# Source Code (`src/`) — Kiến trúc Mã nguồn Dự kiến

Mã nguồn được tổ chức mô-đun hóa theo đúng **3 trụ cột kỹ thuật** của khóa luận để dễ cài đặt baseline, chạy ablation study và tái lập thí nghiệm.

## Cấu trúc Mô-đun

| Thư mục | Vai trò trong Pipeline | Lưu ý Tài nguyên |
| :--- | :--- | :--- |
| `retrieval/` | **Trụ cột 1 — Cross-lingual Retrieval:** Tạo embedding, lập chỉ mục (index), truy xuất xuyên ngôn ngữ và reranking. | Ưu tiên embedding/reranker đa ngôn ngữ nhẹ chạy local trên RTX 5060. |
| `alignment/` | **Trụ cột 2 — Evidence Alignment:** Phân rã mệnh đề (*claim decomposition*) và căn chỉnh/gắn dẫn chứng giữa câu thuyết minh với bằng chứng nguồn. | Kết hợp mô hình nhẹ local hoặc structured prompting có cache. |
| `conflict/` | **Trụ cột 3 — Conflict Detection:** Phát hiện mâu thuẫn xuyên nguồn (*inter-context*) và giữa mệnh đề sinh ra với bằng chứng (*faithfulness conflict*). | Ưu tiên NLI đa ngôn ngữ nhẹ + kiểm chứng có kiểm soát. |
| `generation/` | Sinh thuyết minh du lịch đa ngôn ngữ có tích hợp dẫn chứng và xử lý cảnh báo xung đột. | Gọi API LLM (Gemini/OpenRouter) qua biến môi trường `.env`, luôn cache raw output dạng JSONL. |
| `evaluation/` | Tính toán độ đo (Recall@k, MRR, nDCG, Citation F1, Conflict F1, Faithfulness) và xuất bảng/biểu đồ phân tích lỗi. | Chỉ chạy đánh giá cuối cùng trên `data/eval/test/` sau khi chốt toàn bộ cấu hình trên `dev/`. |

## Quy ước Lập trình
- Tách cấu hình siêu tham số ra file YAML/JSON trong `experiments/configs/`, không hardcode trong code.
- Cố định `random_seed` ở mọi script có yếu tố ngẫu nhiên.
- Không lưu API key trong mã nguồn; đọc qua biến môi trường (`.env`).
