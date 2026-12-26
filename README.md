# Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration

Repository quản lý toàn bộ tài liệu nghiên cứu, mã nguồn thực nghiệm và bản nháp báo cáo cho **Khóa luận Tốt nghiệp bậc Đại học**.

## Tổng quan Đề tài

- **Chủ đề khung:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
- **3 trụ cột kỹ thuật:**
  1. **Cross-lingual Retrieval:** Truy xuất bằng chứng du lịch xuyên ngôn ngữ.
  2. **Evidence Alignment:** Căn chỉnh và gắn dẫn chứng giữa nội dung thuyết minh sinh ra và bằng chứng truy xuất.
  3. **Conflict Detection:** Phát hiện xung đột thông tin giữa các nguồn đa ngôn ngữ và/hoặc giữa bản thuyết minh với bằng chứng.
- **Phạm vi ngôn ngữ:** Dự kiến 6–8 ngôn ngữ *(sẽ chốt sau bước khảo sát dữ liệu)*.
- **Ngôn ngữ báo cáo:** Tiếng Việt (giữ thuật ngữ chuyên ngành tiếng Anh), soạn bản chính bằng LaTeX/Overleaf.

## Cấu trúc Thư mục

```text
Thesis/
├── GEMINI.md                     # Quy tắc làm việc của Thesis Mentor & Research Advisor
├── README.md                     # Tài liệu tổng quan repository
├── .gitignore                    # Loại trừ file tạm, bí mật (.env), dữ liệu lớn, build LaTeX
├── docs/
│   ├── roadmap.md                # Lộ trình 3–4 tháng & Decision Log
│   ├── literature_survey.md      # Tổng quan tài liệu khoa học
│   ├── dataset_survey.md         # Khảo sát dữ liệu, benchmark & ma trận chọn ngôn ngữ
│   ├── proposal_draft.md         # Bản nháp Đề cương chi tiết KLTN
│   ├── supervisor_notes.md       # Nhật ký làm việc với Giảng viên hướng dẫn (GVHD)
│   └── glossary.md               # Bảng chuẩn hóa thuật ngữ Anh–Việt
├── data/
│   ├── README.md                 # Quy ước lưu trữ và tái tạo dữ liệu
│   ├── raw/                      # Dữ liệu gốc (bất biến)
│   ├── processed/                # Dữ liệu đã làm sạch / chunking
│   └── eval/                     # Tập pilot / dev / test
├── src/
│   ├── README.md                 # Kiến trúc mã nguồn theo 3 trụ cột
│   ├── retrieval/                # Trụ cột 1: Cross-lingual Retrieval
│   ├── alignment/                # Trụ cột 2: Evidence Alignment
│   ├── conflict/                 # Trụ cột 3: Conflict Detection
│   ├── generation/               # Sinh thuyết minh du lịch đa ngôn ngữ
│   └── evaluation/               # Metrics & scripts đánh giá
├── experiments/
│   ├── experiment_log.md         # Nhật ký thực nghiệm chuẩn khoa học
│   ├── configs/                  # Cấu hình YAML/JSON cho từng thí nghiệm
│   └── results/                  # Kết quả định lượng & phân tích lỗi
└── report/
    ├── references.bib            # Danh mục tài liệu tham khảo BibTeX (đã xác minh)
    ├── chapters/                 # Bản nháp Markdown các chương báo cáo
    └── figures/                  # Sơ đồ kiến trúc & biểu đồ thực nghiệm
```

## Trạng thái Hiện tại

- **Giai đoạn:** Tuần 1–3 — Khảo sát tài liệu & dữ liệu, chốt phạm vi và viết Đề cương chi tiết.
- **Điểm bắt đầu:** Xem [`docs/roadmap.md`](docs/roadmap.md) để theo dõi kế hoạch chi tiết.
