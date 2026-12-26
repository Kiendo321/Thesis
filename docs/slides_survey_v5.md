# Kịch bản & Nội dung Đồng bộ — Báo cáo Khảo sát Lần 1 (`v5`)

> **Tệp trình chiếu đi kèm:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v5.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v5.pptx) (`28` slide: `15` slide chính bám sát khung `0 → 1 → 2 → 3 → 4` + `13` phụ lục `A1–A13`)  
> **Bản mở rộng đầy đủ:** [`docs/survey_report_extended.md`](survey_report_extended.md)  
> **Bản giản lược cầm tay:** [`docs/survey_report_concise.md`](survey_report_concise.md)  
> **Đề tài:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*  
> **Sinh viên thực hiện:** Đỗ Trung Kiên (`23020085` · `K68-IT1`, Khoa CNTT, VNU-UET)  
> **Giảng viên hướng dẫn:** Cô Nguyễn Thị Hậu (Bộ môn Các Hệ thống Thông tin, VNU-UET)  
> **Ngày báo cáo:** `20/12/2026`

---

## 1. Hướng dẫn nhịp thời gian (15–18 phút)

| Nhóm slide | Phần tương ứng | Thời lượng gợi ý | Trọng tâm trình bày |
| :--- | :---: | :---: | :--- |
| **Slide 1–2** | Mở đầu | ~1 phút | Chốt 3 mục tiêu buổi họp & cấu trúc `Phần 0 → Phần 4` |
| **Slide 3** | **Phần 0** | ~1.5 phút | Ví dụ thật Văn Miếu (`Q1202019`), 5 nút thắt & ranh giới phạm vi |
| **Slide 4–8** | **Phần 1** | ~5 phút | 13 bài cốt lõi (`A1–A13`) + 5 survey Q1/A\* theo 4 nhánh & ma trận khoảng trống |
| **Slide 9–10** | **Phần 2** | ~2.5 phút | Bản đồ Public Datasets, đính chính khảo sát, thống kê Wikimedia & đề xuất 7 vs. 8 ngôn ngữ |
| **Slide 11–13** | **Phần 3** | ~4 phút | Ưu/nhược điểm 5 hướng → Pipeline MVP 4 bước → Đánh giá 2 tầng & Demo `ja ← vi/en/wv` |
| **Slide 14–15** | **Phần 4** | ~2.5 phút | Tổng kết 5 phát hiện, lộ trình 16 tuần (đệm Tết `06/02/2027`) & câu hỏi xin ý kiến Cô |
| **Phụ lục `A1–A13`** | Chi tiết | Theo Q&A | Mở từng bài báo khi Cô muốn kiểm tra sâu số liệu hoặc biểu đồ |

---

## 2. Kịch bản Trình bày — 15 Slide Chính (`Phần 0 → Phần 4`)

- **Slide 1 — Trang bìa:** Giới thiệu đề tài, thứ tự 3 trụ cột (`1. Cross-lingual Retrieval · 2. Evidence Alignment · 3. Conflict Detection`), bố cục 15 slide chính + 13 phụ lục.
- **Slide 2 — Mục tiêu & Khung 5 Phần:** Giới thiệu cấu trúc `0 → 1 → 2 → 3 → 4` đáp ứng đúng yêu cầu của Cô về khảo sát Q1/Q2, CORE A/A\*, phân tích ưu/nhược điểm và public datasets.
- **Slide 3 (`Phần 0`) — Động lực, Ví dụ Văn Miếu (`Q1202019`) & Ranh giới Đề tài:** Nhấn mạnh 3 bằng chứng thật từ Wikimedia ngày `20/12/2026` (bất đối xứng độ dài `58.2 / 20.0 / 16.7 KB`, khác biệt liên nguồn Khúc Phụ kèm `lastedit 04/2020`, mâu thuẫn nội tại `1946` vs. `1947`), 5 nút thắt triển khai và ranh giới Hướng 1 (không mở rộng sang Multimodal KG RAG hay Agentic).
- **Slide 4 (`Phần 1.0`) — Tổng quan Danh mục 13 Bài Cốt lõi (`A1–A13`) & Surveys Nền tảng:** Giải thích rõ sự phân minh 3 tầng nguồn (`Q1 / SJR cao`, `CORE A*/A & COLM`, và nguồn bổ trợ `LNNS / Preprint`), đồng thời nêu việc đính chính lỗi trùng `M4-RAG` và bổ sung đầy đủ repo chính chủ.
- **Slide 5 (`Phần 1.1`) — Nhánh 1: Cross-lingual Retrieval & mRAG (`A1–A4`):** `BGE-M3` làm nền (`MKQA vi = 76.9`), `LAURA` đo hổng reranker `14.7–16.5` điểm, `CrossRAG` cải thiện QA `+2.2` đến `+5.0` khi dịch tài liệu sang EN, `BordIRLines` đo thiên lệch ngôn ngữ hỏi (`1.64×`) và EN (`1.72×`).
- **Slide 6 (`Phần 1.2`) — Nhánh 2: Evidence Alignment & Faithfulness (`A5–A7`):** `Attribute First` giảm `41–53%` thời gian kiểm chứng, `MiniCheck` rẻ hơn `>400×` nhưng gộp bỏ `Contradiction`, `STEMF` chứng minh dịch EN làm giảm `1.5–5.4%` BAcc ở 8/9 cấu hình `DE/ES/FR` (đối lập có lý do khoa học với `CrossRAG`).
- **Slide 7 (`Phần 1.3`) — Nhánh 3: Knowledge Conflict Detection (`A8–A11`):** 3 cạm bẫy cần tránh (`WikiContradict` `52–56%` báo động giả, `InfoGap` NLI thuần thua ngẫu nhiên 3/4 chiều, `FaithfulRAG` `Naive CoT` giảm `17.1` pts) và đánh đổi của `MADAM-RAG / RAMDocs` (`~19–20` lượt gọi LLM/câu).
- **Slide 8 (`Phần 1.4`) — Nhánh 4: Văn hóa – Du lịch (`A12–A13`) & Ma trận Khoảng trống:** `M4-RAG` (bản PDF gốc CVPR'26: heading-aware, ngữ cảnh phi-Anh giảm tới `32.4%`), `SynthTRIPs` (hợp thức hóa `Wikivoyage`, đánh đổi phong cách vs. bám nguồn), ghi chú trung thực `ViTravelRAG` (LNNS, Multimodal), và ma trận chỉ rõ phần kế thừa vs. 3 cột trọng tâm.
- **Slide 9 (`Phần 2.1`) — Tài nguyên Công khai (`TC1–TC3`) & Kiểm chứng Wikimedia:** Gom bản đồ datasets công khai (bao gồm đính chính `EVJVQA` thay vì `"CCSK"`), và biểu đồ thực nghiệm độ phủ Wikipedia vs. Wikivoyage trên 12 ngôn ngữ.
- **Slide 10 (`Phần 2.2`) — Đính chính Khảo sát & Đề xuất 2 Phương án Ngôn ngữ:** Tóm tắt 4 điểm rà soát/đính chính trung thực, đặt cạnh 2 phương án ngôn ngữ (**Gợi ý 1 ưu tiên: 7 ngôn ngữ `en, vi, zh, ja, ko, fr, de`** vs. **Gợi ý 2: 8 ngôn ngữ thêm `ar, th`**).
- **Slide 11 (`Phần 3.1`) — Phân tích Ưu – Nhược điểm 5 Hướng Tiếp cận:** So sánh trực diện để giải trình mọi quyết định thiết kế (`MultiRAG` vs. `CrossRAG`, `LAURA` Stage-1 vs. `ViRanker` đơn ngữ, `Attribute First`, `STEMF` vs. `MiniCheck`, `InfoGap + Self-Think` vs. `MADAM-RAG`).
- **Slide 12 (`Phần 3.2`) — Kiến trúc Pipeline 4 Bước (`1 → 2 → 3 → 4`, MVP vs. Mở rộng):** Trình bày rõ luồng thuận chiều, 2 vai trò tách biệt của Trụ cột 2 (`Source-to-Source` ở Bước 2 & `Claim-to-Source` ở Bước 4), và lý do NLI đa ngữ hoạt động ổn định *sau* bước ghép khử `hubness`.
- **Slide 13 (`Phần 3.3`) — Khung Đánh giá 2 Tầng & Mô phỏng Demo Xuyên Ngôn ngữ (`ja ← vi/en/wv`):** 5 baselines (gồm cả `B3: CrossRAG / MiniCheck EN`) + Ablation; minh họa câu hỏi tiếng Nhật lấy nguồn `[vi-1]`, `[en-1]`, `[wv-1]` với 2 cảnh báo thật 100% trong kho Wikimedia.
- **Slide 14 (`Phần 4.1`) — Tổng kết 5 Phát hiện, Lộ trình 16 Tuần & Rủi ro:** Tóm lược 5 phát hiện cốt lõi, lịch thực thi có đệm nghỉ Tết Nguyên Đán (`06/02/2027`) và 4 rủi ro chính.
- **Slide 15 (`Phần 4.2`) — Nội dung Xin Ý kiến Cô Nguyễn Thị Hậu:** 3 câu hỏi chuyên môn (mỗi câu đều có đề xuất sẵn của sinh viên) + 2 việc hành chính (mẫu Đề cương `~22/12/2026` và lịch họp hàng tuần).

---

## 3. Danh mục Phụ lục `A1–A13` (Mở khi Q&A)

| Phụ lục | Bài báo | Nơi công bố · Năm | Nội dung trực quan |
| :---: | :--- | :--- | :--- |
| **A1** | BGE-M3 | Findings ACL 2024 | Tách 2 trục `nDCG@10` (`MIRACL`, `MLDR`) & `Recall@100` (`MKQA`) |
| **A2** | LAURA | ACL 2026 Main | Khoảng cách reranker vs. Oracle (`14.7–16.5`) & cải thiện `PEER` / `JS Div` |
| **A3** | CrossRAG & MultiRAG | Findings EACL 2026 | **Mới ở v5:** `character 3-gram recall` (`GPT-4o` & `Llama-3-8B`, Table 14) |
| **A4** | BordIRLines | Findings ACL 2025 | `Consistency CS` & thiên lệch truy xuất / trích dẫn (`nr`, `cr`) |
| **A5** | Attribute First, then Generate | ACL 2024 Main | Tách 2 trục riêng `AIS (%)` & `Thời gian kiểm chứng (giây)` |
| **A6** | MiniCheck | EMNLP 2024 Main | Biểu đồ điểm (dot/lollipop) & lưu ý Footnote 2 |
| **A7** | STEMF | Findings EACL 2026 | `Δ BAcc` dịch EN − trực tiếp (`-1.5` đến `-5.4%` ở 8/9 cấu hình `DE/ES/FR`) |
| **A8** | WikiContradict | NeurIPS 2024 D&B | So sánh đối xứng `GPT-4` vs. `Llama-3-70B` + `FPR` (`56%`, `52%`) |
| **A9** | InfoGap | EMNLP 2024 Main | `F1` ghép cặp xuyên ngữ & công thức khử `hubness` |
| **A10** | FaithfulRAG | ACL 2025 Main | Pipeline 3 bước & ablation (`Naive CoT` giảm `17.1` pts) |
| **A11** | MADAM-RAG / RAMDocs | COLM 2025 | **Mới ở v5:** Exact Match trên `FaithEval / AmbigDocs / RAMDocs` (Table 1) |
| **A12** | M4-RAG | CVPR 2026 | Inverse scaling (`27B–72B`) & mức giảm khi bằng chứng phi-Anh (`-32.4%`) |
| **A13** | SynthTRIPs | SIGIR 2025 | Đánh đổi bám ràng buộc vs. phong cách (`0.76 → 0.04`) & thiên lệch phổ biến `77%` |
