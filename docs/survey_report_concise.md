# Báo cáo Khảo sát — Bản Giản lược Trình bày GVHD (`0 → 1 → 2 → 3 → 4`)

> **Dùng để cầm theo khi báo cáo trực tiếp (~15–20 phút)** với Cô **Nguyễn Thị Hậu** · Ngày `20/12/2026`  
> **Slide trình chiếu đồng bộ (`v7`):** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx) (`23` slide chính + `8` phụ lục `A1–A8`)  
> **Bản mở rộng tra cứu sâu:** [`docs/survey_report_extended.md`](survey_report_extended.md)

---

## Tóm tắt nhanh (60 giây)

- **Đề tài:** *Trustworthy Cross-lingual RAG for Multilingual Tourism Narration* (3 trụ cột nối liền: `1. Cross-lingual Retrieval` → `2. Evidence Alignment` → `3. Conflict Detection`).
- **Nội dung khảo sát:** **9 bài báo đề xuất mô hình/phương pháp** (`Slide 6–14`, kèm sơ đồ kiến trúc gốc), **3 nhóm bộ dữ liệu & benchmark công khai** (`Slide 15–17`), **phân tích kho Wikimedia & chọn 6–8 ngôn ngữ** (`Slide 18`), cùng **5 bài survey nền tảng & toàn bộ biểu đồ số liệu** ở Phụ lục `A1–A8`.
- **3 kết luận then chốt:**
  1. Nút thắt không chỉ nằm ở truy xuất mà nằm ở **thiên vị của reranker** (`LAURA`: kém cận trên Oracle `14,7–16,5` điểm) và **khó khăn khi tổng hợp tài liệu ngoài tiếng Anh** (`M4-RAG`: giảm tới `32,4%`).
  2. **Dịch sang tiếng Anh cho hai kết quả trái ngược tùy tác vụ:** cải thiện tổng hợp QA (`CrossRAG`: `+2,2` đến `+5,0` điểm), nhưng làm giảm độ chính xác kiểm chứng độ trung thực trên các ngôn ngữ giàu tài nguyên (`STEMF`: giảm `1,5–5,4%` ở 8/9 cấu hình `DE/ES/FR`).
  3. **Tránh 3 cách làm đơn giản về xung đột:** hỏi thẳng LLM bắt lỗi nhầm **`52–56%`** (`WikiContradict`), dùng NLI tự ghép cặp câu thua ngẫu nhiên ở 3/4 chiều (`InfoGap`), và suy luận tự do (*Naive CoT*) làm giảm **`17,1`** điểm (`FaithfulRAG`).
- **Đề xuất chốt nhanh:** **7 ngôn ngữ** (`en, vi, zh, ja, ko, fr, de`) · **Wikipedia + Wikidata QID** làm xương sống (+ `Wikivoyage` bổ trợ) · **Pipeline MVP 4 bước**.

---

## Phần 0 — Động lực & 5 Vấn đề khi Triển khai *(Slide 3–4)*

- **Ví dụ thực tế trên Wikimedia (`20/12/2026`) — Văn Miếu – Quốc Tử Giám (`Q1202019`):**
  - *Chênh lệch độ dài:* Wikipedia `vi` **58,2 KB** (`37.105` ký tự) vs. `en` **20,0 KB** vs. `ja` **16,7 KB**.
  - *Khác biệt liên nguồn & thông tin cũ:* `en.wikivoyage` (`04/2020`) nói *"somewhat similar to Qufu"* và ghi giá vé `30.000đ` từ `04/2020`; `vi.wikipedia` lại khẳng định *"điểm giống nhau chỉ là tên gọi mà thôi"*.
  - *Mâu thuẫn nội tại:* ngay trong `vi.wikipedia`, mục Khu Thái Học ghi **`1947`**, mục Đền Khải Thánh ghi **`1946`**.
- **5 vấn đề cốt lõi khi triển khai thực tế:**
  1. Thiên vị ngôn ngữ ở bước tìm kiếm và xếp hạng lại (`LAURA`, `BordIRLines`).
  2. Khó khăn khi đọc hiểu và tổng hợp tài liệu bằng nhiều ngôn ngữ ngoài tiếng Anh (`CrossRAG`, `M4-RAG`).
  3. Xung đột giữa các nguồn và giữa nguồn với kiến thức có sẵn của mô hình, kèm tỷ lệ bắt lỗi nhầm cao (`WikiContradict`).
  4. Khác biệt góc nhìn văn hóa và thông tin lỗi thời theo thời gian (`BordIRLines`, `Pawar et al., 2025`).
  5. Thiếu công cụ kiểm chứng độ trung thực và gắn nguồn cho đa ngôn ngữ (`MiniCheck`, `STEMF`).

---

## Phần 1 — 9 Bài báo Mô hình / Phương pháp Cốt lõi *(Slide 5–14)*

| Nhóm | Mô hình / Phương pháp | Ý chính khi trình bày | Tài nguyên công khai |
| :--- | :--- | :--- | :--- |
| **Truy xuất & RAG đa ngữ** | **BGE-M3** (2024) [@chen2024bgem3] | Dense + Sparse + Multi-vector trong 1 encoder (8.192 token), huấn luyện tự chưng cất SKD. | `github.com/FlagOpen/FlagEmbedding` |
| | **LAURA** (2026) [@wang2026laura] | Lọc cân bằng theo ngôn ngữ (Stage 1) + chấm độ hữu ích qua 4 LLM (Stage 2) + độ đo `PEER`. | Paper mở (chưa kèm repo code) |
| | **CrossRAG** (2026) [@ranaldi2026crossrag] | Truy xuất đa ngữ rồi dịch top-5 tài liệu sang tiếng Anh trước khi sinh; giúp QA `+2,2` đến `+5,0`. | Paper mở (chưa kèm repo code) |
| **Gắn nguồn & Kiểm chứng** | **Attribute First** (2024) [@slobodkin2024attributefirst] | Chọn đoạn ngắn nguyên văn trước → lập kế hoạch câu → sinh từng câu (giảm `41–53%` công kiểm chứng). | `github.com/lovodkin93/attribute-first-then-generate` |
| | **MiniCheck** (2024) [@tang2024minicheck] | `770M` ngang GPT-4 với chi phí thấp hơn `>400×`, nhưng gộp bỏ lớp `Contradiction` (Footnote 2). | `github.com/Liyan06/MiniCheck` |
| | **STEMF** (2026) [@alfano2026stemf] | Tự huấn luyện verifier đa ngữ (`LoRA` 50% tầng giữa); dịch sang EN làm giảm `1,5–5,4%` ở `DE/ES/FR`. | `github.com/amazon-science/multilingual-faithfulness` |
| **Gióng hàng & Xung đột** | **InfoGap** (2024) [@samir2024infogap] | Khử `hubness` ghép cặp mệnh đề (`0,78–0,90 F1`); NLI thuần tự ghép thua ngẫu nhiên 3/4 chiều. | `github.com/smfsamir/infogap` |
| | **FaithfulRAG** (2025) [@zhang2025faithfulrag] | Căn chỉnh mức mệnh đề + `Self-Think` 4 bước cố định (`Naive CoT` giảm `17,1` điểm). | `github.com/DeepLearnXMU/Faithful-RAG` |
| | **MADAM-RAG** (2025) [@wang2025ramdocs] | Mỗi tài liệu 1 agent tranh luận 3 vòng + `RAMDocs`; mạnh nhưng tốn `~19–20` lượt gọi LLM/câu. | `github.com/HanNight/RAMDocs` |

*(Toàn bộ biểu đồ kết quả thực nghiệm tương ứng đặt gọn tại Phụ lục `A2–A8`; 5 bài survey nền tảng đặt tại Phụ lục `A1`.)*

---

## Phần 2 — Public Datasets, Benchmarks & Chọn 6–8 Ngôn ngữ *(Slide 15–18)*

- **Truy xuất & Hỏi đáp đa ngôn ngữ (`Slide 15`):** Chọn chính **`MKQA`** (26 ngôn ngữ, có `vi`) và **`BordIRLines`** (49 ngôn ngữ, có `vi`: 40 đoạn/3 thực thể, 5 chế độ IR, MIT); tham chiếu `MIRACL`, `NoMIRACL`, `MLQA`, `XOR-TyDi QA`, `XRAG`.
- **Gắn nguồn, Độ trung thực & Xung đột (`Slide 16`):** Chọn chính **`MEMERAG`** (2.322 câu nhãn người, 5 ngôn ngữ, chưa có `vi`) và **`WikiContradict`** (253 ca Wikipedia thực + cặp thống nhất đo `FPR`); tham chiếu `ALCE`, `LLM-AGGREFACT`, `RAGTruth`, `AttrScore`, `RAMDocs`, `FaithEval`.
- **Văn hóa – Du lịch (`Slide 17`):** chỉ giữ nguồn tái sử dụng được cho bài toán văn bản xuyên ngôn ngữ: `M4-RAG` (heading-aware chunking), `SynthTRIPs` (Wikivoyage 200 TP), `CulturalGround` (39 ngôn ngữ, có `vi`) và kho `Wikipedia + Wikidata + Wikivoyage`.
- **Kho Wikimedia & Chọn 6–8 ngôn ngữ (`Slide 18`):**
  - `Wikipedia + Wikidata QID` là xương sống (≥690K bài ở 11/12 ngôn ngữ); `Wikivoyage` bổ trợ vì thiếu `ko, ar, th` và rất thưa ở `vi/ja`.
  - **Gợi ý 1 *(Ưu tiên)* — 7 ngôn ngữ:** `en, vi, zh, ja, ko, fr, de` (`7/7 MKQA`, `6/7 MIRACL & BordIRLines`, `3/7 MEMERAG`, khớp thị trường khách du lịch Việt Nam).
  - **Gợi ý 2 — 8 ngôn ngữ (mở rộng đa hệ chữ):** `en, vi, zh, ja, fr, es, ar, th` (thêm `ar` RTL và `th` không tách từ; đánh đổi `ar/th` thiếu Wikivoyage và `th` chỉ ~170K bài Wikipedia).

---

## Phần 3 — Phân tích Ưu/Nhược điểm & Kiến trúc Đề xuất *(Slide 19–21)*

- **Quyết định thiết kế chính:**
  - Giữ **`BGE-M3` (Dense+Sparse)** + xếp hạng cân bằng ngôn ngữ (ý tưởng Stage 1 `LAURA`); không trộn điểm rerank giữa các ngôn ngữ khi chưa hiệu chuẩn.
  - Đặt **`CrossRAG`** (dịch tài liệu sang EN) làm baseline `B3` để đo trực tiếp đánh đổi trên văn bản du lịch.
  - Kết nối **`InfoGap` (khử `hubness`) → NLI đa ngữ hậu căn chỉnh + so khớp số liệu/niên đại → xác minh 4 bước `Self-Think`** (không bê nguyên `MADAM-RAG` tốn `~19–20` lượt gọi/câu; không xóa nguồn bằng trọng số cứng mà hiển thị hai phía kèm mốc `lastedit`).
- **Pipeline 4 bước thống nhất (`1 → 2 → 3 → 4`):** (1) Truy xuất & xếp hạng lại → (2) Căn chỉnh nguồn với nguồn → (3) Phát hiện xung đột 2 tầng → (4) Sinh thuyết minh gắn trích dẫn cấp câu, cảnh báo mâu thuẫn & hậu kiểm trung thực.
- **5 cấu hình đối chứng (`Slide 21`):** `B1` Monolingual (`qlang`) · `B2` `MultiRAG` · `B3` `CrossRAG / MiniCheck (dịch EN)` · `B4` Hỏi thẳng LLM tìm mâu thuẫn · `Abl` Tắt từng mô-đun.

---

## Phần 4 — Tổng kết, Lộ trình 16 tuần & Xin Ý kiến Cô *(Slide 22–23)*

- **Lộ trình:** Tuần 1 (nộp Đề cương `~22/12/2026`) → Tuần 2–5 (dữ liệu & baselines) → **Tuần 6–7 (đệm nghỉ Tết `06/02/2027`)** → Tuần 8–11 (hoàn thiện 3 trụ cột, ablation, rà tay `vi/en`) → Tuần 12–16 (Demo web, LaTeX, luyện bảo vệ).
- **3 câu hỏi chuyên môn + 2 việc hành chính:** (1) Chốt **7 vs. 8 ngôn ngữ**; (2) Cách đánh giá ngoài `vi/en` (bộ kiểm chứng hiệu chuẩn + rà tay `vi/en` + dịch ngược mẫu nhỏ `ja/ko/zh`); (3) Trục MVP 4 bước có đối chứng `CrossRAG` + mẫu Đề cương & lịch họp hàng tuần.

---

## Gợi ý trả lời nhanh khi Cô hỏi vặn (Q&A)

1. **Sao không dịch hết sang tiếng Anh như `CrossRAG`?** → `CrossRAG` giúp tổng hợp QA (`+2,2` đến `+5,0`), nhưng `STEMF` chứng minh dịch sang tiếng Anh giảm chất lượng kiểm chứng trung thực (`1,5–5,4%` ở `DE/ES/FR`) và dễ làm mất sắc thái tên riêng du lịch. Em đặt `CrossRAG` làm baseline `B3` để đo thực nghiệm trực tiếp.
2. **Sao không dùng `MADAM-RAG` trực tiếp?** → `MADAM-RAG` tốn `~19–20` lượt gọi LLM/câu (quá chậm và tốn cho Demo); khóa luận chỉ kế thừa tư duy xử lý độc lập từng nguồn và thay tranh luận nhiều vòng bằng bước ghép cặp + lọc 2 tầng.
3. **NLI thuần yếu sao vẫn dùng ở Bước 3?** → `InfoGap` chỉ ra NLI thất bại khi *tự ghép cặp câu* từ hai bài dài. Ở pipeline đề xuất, Bước 2 đã ghép sẵn cặp mệnh đề có khử `hubness`, nên Bước 3 chỉ dùng NLI đa ngữ để phân loại quan hệ trên cặp đã căn chỉnh.
4. **Chỉ dùng Wikipedia + Wikivoyage thì lấy đâu ra mâu thuẫn?** → Chính ca Văn Miếu (`Q1202019`) có sẵn cả khác biệt liên nguồn xuyên ngôn ngữ (`wv-en` vs. `wp-vi` về Khúc Phụ) lẫn mâu thuẫn nội tại (`1946` vs. `1947` trong `wp-vi`), kèm cảnh báo mốc thời gian (`04/2020`).


---

## Tài liệu đã loại khỏi bản v7 (không đúng hướng)

`ViRanker` + `MMARCO-VI` (đơn ngữ `vi–vi`, Springer LNNS) · `ViTravelRAG` + `VietnamTravel-VQA` (VQA ảnh, LNNS, chưa có link tải) · `EVJVQA` (VQA ảnh, VLSP 2022) · `Trust-RAG Compass / TRC Bench` (preprint arXiv, không đúng trọng tâm) · `BLEnD`, `MultiNativQA` (QA văn hóa closed-book, không có kho bằng chứng) · `TP-RAG` (lập lịch trình đơn ngữ). Chi tiết lý do: xem phần cuối `survey_report_extended.md`.
