# Data Directory — Quy ước Quản lý Dữ liệu

> **Nguyên tắc Reproducibility:**
> 1. Thư mục `raw/` là **bất biến (read-only)** — không chỉnh sửa thủ công dữ liệu gốc.
> 2. Mọi bước làm sạch, tách đoạn (*chunking*), chuẩn hóa ngôn ngữ phải được thực hiện bằng script tái chạy được trong `src/` và ghi kết quả vào `processed/` hoặc `eval/`.
> 3. Không commit các tệp dữ liệu quá lớn hoặc chỉ mục vector (`.parquet`, `.faiss`, `.bin`...) lên Git (đã cấu hình trong `.gitignore`). Ghi rõ nguồn tải, ngày tải và phiên bản dữ liệu trong file này.

## Cấu trúc Thư mục

- `raw/`: Dữ liệu thô tải từ nguồn gốc (kèm metadata nguồn, ngày thu thập, giấy phép).
- `processed/`: Corpus đã làm sạch, tách đoạn (*passages/chunks*) và chuẩn hóa schema JSONL.
- `eval/`: Tập đánh giá chia tách rõ ràng để chống rò rỉ dữ liệu (*data leakage*):
  - `pilot/`: ~10–30 mẫu dùng kiểm thử nhanh pipeline & chi phí API.
  - `dev/`: Tập phát triển dùng để tinh chỉnh prompt, siêu tham số và ngưỡng.
  - `test/`: Tập kiểm thử giữ kín hoàn toàn đến lần chạy đánh giá cuối cùng.

## Nhật ký Phiên bản Dữ liệu (Dataset Provenance)

| Dataset / Corpus | Nguồn & Giấy phép | Ngày thu thập | Số ngôn ngữ | Số mẫu / Đoạn văn | Script tái tạo |
| :--- | :--- | :--- | :---: | :---: | :--- |
| *(Chưa khởi tạo — cập nhật sau Tuần 3)* | | | | | |
