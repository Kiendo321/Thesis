# Kịch bản & Nội dung Đồng bộ — Báo cáo Khảo sát Lần 1 (`v7`)

> **Tệp trình chiếu đi kèm:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx) (`31` slide: `23` slide chính + `8` phụ lục `A1–A8`, `53` đường dẫn trực tiếp bấm được khi xuất PDF)  
> **Bản tóm tắt cầm tay:** [`docs/survey_report_concise.md`](survey_report_concise.md)  
> **Bản mở rộng tra cứu sâu:** [`docs/survey_report_extended.md`](survey_report_extended.md)  
> **Ngày báo cáo:** `20/12/2026`

> **Thay đổi so với `v6`:** đã loại các tài liệu lệch hướng (`ViRanker`, `MMARCO-VI`, `ViTravelRAG`, `VietnamTravel-VQA`, `EVJVQA`, `Trust-RAG Compass / TRC Bench`, `BLEnD`, `MultiNativQA`, `TP-RAG`); còn **9 bài method** (3 Retrieval + 3 Alignment + 3 Conflict). Từ Slide 9 trở đi số slide lùi 1 so với `v6`.

---

## 1. Cấu trúc & Nhịp thời gian (15–20 phút)

| Nhóm slide | Phần | Thời lượng | Trọng tâm trình bày |
| :--- | :---: | :---: | :--- |
| **Slide 1–2** | Mở đầu | ~1 phút | Mục tiêu buổi họp và bố cục `Phần 0 → Phần 4` |
| **Slide 3–4** | **Phần 0** | ~2,5 phút | Động lực qua ví dụ Văn Miếu (`Q1202019`) & 5 vấn đề cốt lõi |
| **Slide 5** | **Phần 1.0** | ~1 phút | Bảng tổng quan 9 bài Mô hình / Phương pháp (phân loại + link trực tiếp) |
| **Slide 6–14** | **Phần 1.1–1.9** | ~7 phút | Mỗi bài 1 slide, kèm sơ đồ kiến trúc gốc: `BGE-M3`, `LAURA`, `CrossRAG`, `Attribute First`, `MiniCheck`, `STEMF`, `InfoGap`, `FaithfulRAG`, `MADAM-RAG` |
| **Slide 15–18** | **Phần 2** | ~3,5 phút | Datasets, Benchmarks, kho Wikimedia & đề xuất 7 vs. 8 ngôn ngữ |
| **Slide 19–21** | **Phần 3** | ~3 phút | Ưu – nhược điểm → Pipeline 4 bước → Kế hoạch đánh giá & Demo |
| **Slide 22–23** | **Phần 4** | ~2 phút | Tổng kết, lộ trình 16 tuần & câu hỏi xin ý kiến Cô |
| **Phụ lục `A1–A8`** | Mở rộng | Theo Q&A | 5 bài Survey (`A1`) + biểu đồ số liệu (`A2–A8`) |

---

## 2. Bản đồ 23 Slide Chính

### Mở đầu
- **Slide 1:** Trang bìa. **Slide 2:** 3 mục tiêu + khung 5 phần.

### Phần 0 (`S3–S4`)
- **Slide 3:** 3 lý do cần Cross-lingual Tourism RAG + ví dụ Văn Miếu – Quốc Tử Giám.
- **Slide 4:** 5 vấn đề cốt lõi khi triển khai (thiên vị ngôn ngữ; đọc hiểu đa ngữ; xung đột thông tin; khác biệt văn hóa & thông tin cũ; thiếu công cụ kiểm chứng đa ngữ).

### Phần 1 — 9 Bài Mô hình / Phương pháp (`S5–S14`)
- **Slide 5:** Bảng tổng quan 9 bài.
- **Slide 6:** BGE-M3 (Chen et al., 2024) · **Slide 7:** LAURA (Wang et al., 2026) · **Slide 8:** CrossRAG & MultiRAG (Ranaldi et al., 2026)
- **Slide 9:** Attribute First, then Generate (Slobodkin et al., 2024) · **Slide 10:** MiniCheck (Tang et al., 2024) · **Slide 11:** STEMF (Alfano et al., 2026)
- **Slide 12:** InfoGap (Samir et al., 2024) · **Slide 13:** FaithfulRAG (Zhang et al., 2025) · **Slide 14:** MADAM-RAG / RAMDocs (Wang et al., 2025)

### Phần 2 — Datasets, Benchmarks & Ngôn ngữ (`S15–S18`)
- **Slide 15:** Truy xuất & Hỏi đáp đa ngôn ngữ (`MKQA`, `BordIRLines`, `MIRACL`, `NoMIRACL`, `MLQA & XOR-TyDi QA`, `XRAG`).
- **Slide 16:** Gắn nguồn, Độ trung thực & Xung đột (`ALCE`, `LLM-AGGREFACT`, `RAGTruth & AttrScore`, `MEMERAG`, `WikiContradict`, `RAMDocs & FaithEval`).
- **Slide 17:** Văn hóa – Du lịch tái sử dụng được (`M4-RAG`, `SynthTRIPs`, `CulturalGround`, `Wikipedia · Wikidata · Wikivoyage`).
- **Slide 18:** Kho Wikimedia (biểu đồ 12 ngôn ngữ, bảng độ phủ benchmark) & 2 gợi ý phạm vi (**7 ngôn ngữ ưu tiên** `en, vi, zh, ja, ko, fr, de` vs. **8 ngôn ngữ** `en, vi, zh, ja, fr, es, ar, th`).

### Phần 3 & 4 (`S19–S23`)
- **Slide 19:** Đối chiếu ưu – nhược điểm 5 cặp hướng tiếp cận → 3 nguyên tắc thiết kế.
- **Slide 20:** Pipeline 4 bước (MVP vs. mở rộng).
- **Slide 21:** Kế hoạch đánh giá 5 cấu hình đối chứng & mô phỏng Demo Văn Miếu.
- **Slide 22:** 5 phát hiện chính, lộ trình 16 tuần, 4 rủi ro.
- **Slide 23:** 3 câu hỏi chuyên môn + 2 việc hành chính xin ý kiến Cô.

---

## 3. Phụ lục `A1–A8` (`Slide 24–31`)

| Phụ lục | Nội dung |
| :---: | :--- |
| **A1** (`S24`) | 5 bài Survey Q1/A\* (Huang TOIS'25, Pawar CL'25, Fan KDD'24, Schreieder ACL'26, Xu EMNLP'24) kèm link trực tiếp |
| **A2** (`S25`) | Biểu đồ `BordIRLines` & `WikiContradict` |
| **A3** (`S26`) | Biểu đồ `M4-RAG` & `SynthTRIPs` |
| **A4** (`S27`) | Biểu đồ `BGE-M3` & `LAURA` |
| **A5** (`S28`) | Biểu đồ `CrossRAG` & `Attribute First` |
| **A6** (`S29`) | Biểu đồ `MiniCheck` & `STEMF` |
| **A7** (`S30`) | Biểu đồ `InfoGap` & `FaithfulRAG` |
| **A8** (`S31`) | Biểu đồ `MADAM-RAG / RAMDocs` & phân tích chi phí vòng tranh luận |
