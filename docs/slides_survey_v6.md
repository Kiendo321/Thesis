# Kịch bản & Nội dung Đồng bộ — Báo cáo Khảo sát Lần 1 (`v6`)

> **Tệp trình chiếu đi kèm:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v6.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v6.pptx) (`32` slide: `24` slide chính + `8` phụ lục `A1–A8`, **62 đường dẫn trực tiếp có thể bấm khi xuất PDF**)  
> **Bản tóm tắt cầm tay:** [`docs/survey_report_concise.md`](survey_report_concise.md)  
> **Bản mở rộng tra cứu sâu:** [`docs/survey_report_extended.md`](survey_report_extended.md)  
> **Ngày báo cáo:** `20/12/2026`

---

## 1. Cấu trúc & Hướng dẫn nhịp thời gian (15–20 phút)

| Nhóm slide | Phần | Thời lượng gợi ý | Trọng tâm trình bày |
| :--- | :---: | :---: | :--- |
| **Slide 1–2** | Mở đầu | ~1 phút | Mục tiêu buổi họp và bố cục `Phần 0 → Phần 4` |
| **Slide 3–4** | **Phần 0** | ~2,5 phút | Động lực qua ví dụ thật Văn Miếu (`Q1202019`) & 5 vấn đề cốt lõi khi triển khai thực tế |
| **Slide 5** | **Phần 1.0** | ~1 phút | Bảng tổng quan 10 bài báo Mô hình / Phương pháp (phân loại cung cấp gì + link trực tiếp) |
| **Slide 6–15** | **Phần 1.1–1.10** | ~7–8 phút | Đi sâu cơ chế từng bài (`1 bài / 1 slide`, kèm sơ đồ kiến trúc gốc từ PDF): `BGE-M3`, `LAURA`, `CrossRAG`, `ViRanker`, `Attribute First`, `MiniCheck`, `STEMF`, `InfoGap`, `FaithfulRAG`, `MADAM-RAG` |
| **Slide 16–19** | **Phần 2** | ~3,5 phút | 4 slide chi tiết Public Datasets, Benchmarks, Kho tri thức mở Wikimedia & đề xuất 7 vs. 8 ngôn ngữ |
| **Slide 20–22** | **Phần 3** | ~3 phút | Phân tích ưu – nhược điểm → Pipeline 4 bước (MVP vs. mở rộng) → Kế hoạch đánh giá & Demo Văn Miếu |
| **Slide 23–24** | **Phần 4** | ~2 phút | Tổng kết 5 phát hiện, lộ trình 16 tuần (đệm nghỉ Tết `06/02/2027`) & 3 câu hỏi xin ý kiến Cô |
| **Phụ lục `A1–A8`** | Mở rộng | Theo Q&A | 6 bài báo Khảo sát nền tảng (`A1`) + toàn bộ biểu đồ số liệu thực nghiệm (`A2–A8`) |

---

## 2. Bản đồ Chi tiết 24 Slide Chính

### Mở đầu (`S1–S2`)
- **Slide 1:** Trang bìa nền sáng đồng bộ (`Trustworthy Cross-lingual RAG for Multilingual Tourism Narration`, 3 trụ cột `1 → 2 → 3`).
- **Slide 2:** 3 mục tiêu buổi báo cáo và khung 5 phần `Phần 0 → Phần 4` (đã loại bỏ hộp dẫn chiếu file nội bộ).

### Phần 0 — Động lực & 5 Vấn đề Triển khai (`S3–S4`)
- **Slide 3 (`Phần 0.1`):** 3 lý do thực tế cần Cross-lingual Tourism RAG + ví dụ **Văn Miếu – Quốc Tử Giám (`Q1202019`, 20/12/2026)** (chênh lệch độ dài `vi 58.2 KB` / `en 20.0 KB` / `ja 16.7 KB`; khác biệt Khúc Phụ & giá vé cũ `04/2020`; mâu thuẫn nội tại `1946` vs. `1947`).
- **Slide 4 (`Phần 0.2`):** **5 vấn đề cốt lõi khi triển khai thực tế** (diễn giải rõ ràng bằng tiếng Việt tự nhiên):
  1. Thiên vị ngôn ngữ khi tìm kiếm và xếp hạng lại tài liệu (`LAURA`).
  2. Khó khăn khi đọc hiểu và tổng hợp tài liệu bằng nhiều ngôn ngữ (`CrossRAG`, `M4-RAG`).
  3. Xung đột thông tin giữa các nguồn và giữa nguồn với kiến thức có sẵn của mô hình (`WikiContradict`).
  4. Khác biệt góc nhìn văn hóa và thông tin lỗi thời theo thời gian (`BordIRLines`, `Pawar et al., 2025`).
  5. Thiếu công cụ kiểm chứng độ trung thực và gắn nguồn cho đa ngôn ngữ (`MiniCheck`, `STEMF`).

### Phần 1 — 10 Bài báo Mô hình / Phương pháp (`S5–S15`)
- **Slide 5 (`Phần 1.0`):** Danh mục tổng quan 10 bài báo Mô hình / Phương pháp (gồm `Công trình (Năm)`, `Nhóm chủ đề`, `Phân loại / Cung cấp gì`, `Link trực tiếp bấm được`).
- **Slide 6 (`M1`):** **BGE-M3** (Chen et al., 2024) — *Hình gốc Fig. 2 (tr. 4)*.
- **Slide 7 (`M2`):** **LAURA** (Wang et al., 2026) — *Hình gốc Fig. 4 (tr. 7)*.
- **Slide 8 (`M3`):** **CrossRAG & MultiRAG** (Ranaldi et al., 2026) — *Hình gốc Fig. 1 (tr. 2)*.
- **Slide 9 (`M4`):** **ViRanker** (Dang et al., 2025) — *Sơ đồ kiến trúc & tạo dữ liệu tái dựng theo Sec. 3.2–3.3 (PDF gốc không có hình kiến trúc mô hình)*.
- **Slide 10 (`M5`):** **Attribute First, then Generate** (Slobodkin et al., 2024) — *Hình gốc Fig. 2 (tr. 3)*.
- **Slide 11 (`M6`):** **MiniCheck** (Tang et al., 2024) — *Hình gốc Fig. 3 (tr. 4), bố cục 2 cột*.
- **Slide 12 (`M7`):** **STEMF** (Alfano et al., 2026) — *Hình gốc Fig. 1 (tr. 3)*.
- **Slide 13 (`M8`):** **InfoGap** (Samir et al., 2024) — *Hình gốc Fig. 2 (tr. 2), bố cục 2 cột*.
- **Slide 14 (`M9`):** **FaithfulRAG** (Zhang et al., 2025) — *Hình gốc Fig. 3 (tr. 4)*.
- **Slide 15 (`M10`):** **MADAM-RAG** (Wang et al., 2025) — *Hình gốc Fig. 2 (tr. 5)*.

### Phần 2 — Public Datasets, Benchmarks & Lựa chọn 6–8 Ngôn ngữ (`S16–S19`)
- **Slide 16 (`Phần 2.1`):** Benchmarks Truy xuất và Hỏi đáp đa ngôn ngữ (`MKQA`, `BordIRLines`, `MIRACL`, `NoMIRACL`, `MLQA & XOR-TyDi QA`, `XRAG & MMARCO-VI`).
- **Slide 17 (`Phần 2.2`):** Benchmarks Gắn nguồn, Độ trung thực và Phát hiện xung đột (`ALCE`, `LLM-AGGREFACT`, `RAGTruth & AttrScore`, `MEMERAG`, `WikiContradict`, `RAMDocs / FaithEval / TRC Bench`).
- **Slide 18 (`Phần 2.3`):** Tập dữ liệu Văn hóa – Du lịch và dữ liệu có tiếng Việt (`M4-RAG`, `SynthTRIPs`, `TP-RAG`, `CulturalGround`, `BLEnD`, `MultiNativQA`, `EVJVQA & VietnamTravel-VQA`).
- **Slide 19 (`Phần 2.4`):** Kho tri thức mở Wikimedia (`chart_wikimedia_12langs.png`, bảng độ phủ 10 ngôn ngữ) & 2 gợi ý lựa chọn phạm vi (**Gợi ý 1 ưu tiên: 7 ngôn ngữ `en, vi, zh, ja, ko, fr, de`** vs. **Gợi ý 2: 8 ngôn ngữ `en, vi, zh, ja, fr, es, ar, th`**).

### Phần 3 & Phần 4 (`S20–S24`)
- **Slide 20 (`Phần 3.1`):** Đối chiếu ưu – nhược điểm 5 cặp hướng tiếp cận → 3 nguyên tắc thiết kế.
- **Slide 21 (`Phần 3.2`):** Pipeline 4 bước thống nhất (`1 → 2 → 3 → 4`), tách bạch MVP và hướng mở rộng.
- **Slide 22 (`Phần 3.3`):** Kế hoạch đánh giá 2 tầng (5 cấu hình đối chứng) & mô phỏng Demo web trên dữ liệu thật Văn Miếu (`ja ← vi/en/wv`).
- **Slide 23 (`Phần 4.1`):** Tổng kết 5 phát hiện chính, lộ trình 16 tuần (đệm nghỉ Tết `06/02/2027`) & 4 rủi ro.
- **Slide 24 (`Phần 4.2`):** 3 câu hỏi chuyên môn + 2 việc hành chính xin ý kiến Cô Nguyễn Thị Hậu.

---

## 3. Phụ lục `A1–A8` (`Slide 25–32`)

| Phụ lục | Nội dung |
| :---: | :--- |
| **A1** (`S25`) | Tổng hợp 6 bài báo Khảo sát nền tảng (Surveys) kèm link DOI / ACL / arXiv / GitHub trực tiếp |
| **A2** (`S26`) | Biểu đồ số liệu Benchmark `BordIRLines` & `WikiContradict` |
| **A3** (`S27`) | Biểu đồ số liệu Benchmark `M4-RAG` & `SynthTRIPs` |
| **A4** (`S28`) | Biểu đồ thực nghiệm `BGE-M3` & `LAURA` |
| **A5** (`S29`) | Biểu đồ thực nghiệm `CrossRAG` & `Attribute First, then Generate` |
| **A6** (`S30`) | Biểu đồ thực nghiệm `MiniCheck` & `STEMF` |
| **A7** (`S31`) | Biểu đồ thực nghiệm `InfoGap` & `FaithfulRAG` |
| **A8** (`S32`) | Biểu đồ thực nghiệm `MADAM-RAG / RAMDocs` & phân tích chi phí vòng tranh luận |
