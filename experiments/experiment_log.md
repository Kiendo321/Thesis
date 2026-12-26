# Experiment Log — Nhật ký Thực nghiệm

> **Quy tắc khoa học bắt buộc:**
> 1. Mọi thí nghiệm đều phải có mã duy nhất (`EXP-001`, `EXP-002`, ...) và file config lưu trong `experiments/configs/`.
> 2. **Ghi cả thí nghiệm thất bại hoặc kết quả thấp hơn kỳ vọng** — kết quả âm tính giúp giải thích lý do thiết kế trước hội đồng và tránh lặp lại sai lầm.
> 3. Luôn ghi rõ phiên bản model/API (kèm ngày gọi đối với LLM qua API), `random_seed`, tập dữ liệu (`pilot` / `dev` / `test`), mức VRAM và chi phí API ước tính.
> 4. Chỉ chạy trên tập `test` sau khi đã chốt toàn bộ cấu hình trên `dev`.

---

## 1. Bảng Tổng hợp Nhanh (Summary Table)

| EXP-ID | Ngày | Trụ cột | Mô tả ngắn | Split | Model / Config | Metric chính | Kết luận ngắn | Trạng thái |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| `EXP-000` | *(Mẫu)* | Baseline | *(Ví dụ: Standard Cross-lingual RAG trên pilot)* | `pilot` | `configs/exp000.yaml` | *(R@5 / Cite-F1 / Conf-F1)* | *(Ghi nhận mốc ban đầu)* | Template |

---

## 2. Nhật ký Chi tiết từng Thí nghiệm

### Template Ghi chép (Sao chép cho mỗi thí nghiệm mới)

```markdown
## EXP-XXX — [Tên ngắn gọn của thí nghiệm]
- **Ngày chạy:** YYYY-MM-DD
- **Trụ cột / RQ liên quan:** [Retrieval / Alignment / Conflict / End-to-End] — RQ?
- **Mục tiêu & Giả thuyết (Hypothesis):** [Kỳ vọng điều gì thay đổi và tại sao?]
- **Cấu hình & Môi trường:**
  - Config file: `experiments/configs/expXXX.yaml`
  - Git commit: `<short-hash>`
  - Dataset & Split: `[tên dataset]` (`pilot` / `dev` / `test`, N = ...)
  - Local Models (VRAM): `[tên model, precision/quantization, VRAM peak]`
  - LLM API (nếu có): `[provider/model-id, ngày gọi, temperature, số request, ước tính chi phí]`
  - Random seed: `42`
- **Lệnh chạy tái lập (Repro Command):**
  ```bash
  python -m src.... --config experiments/configs/expXXX.yaml
  ```
- **Kết quả Định lượng (Quantitative Results):**
  - [Bảng kết quả chính / so sánh với baseline gần nhất]
  - File kết quả chi tiết: `experiments/results/expXXX_metrics.json`
- **Phân tích Lỗi & Quan sát (Error Analysis & Takeaways):**
  - Điểm cải thiện: ...
  - Điểm yếu / Failure cases tiêu biểu: ...
  - Quyết định bước tiếp theo: [Giữ / Tinh chỉnh / Loại bỏ]
```
