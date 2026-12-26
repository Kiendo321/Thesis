# Slide Báo cáo Khảo sát Lần 1 (Bản v2 — 24 Slide, 11 Paper Full-Text)

- **Tệp PowerPoint tương ứng:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v2.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v2.pptx)
- **Sinh viên:** Đỗ Trung Kiên (`23020085`, Lớp `K68-IT1`, Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN / VNU-UET)
- **GVHD:** Cô Nguyễn Thị Hậu (Bộ môn Các Hệ thống Thông tin, VNU-UET)
- **Ngày báo cáo:** `20/12/2026` · **Cấu trúc:** 24 slide thoáng, mỗi bài cốt lõi 1 slide riêng (11/11 đã đọc full-text PDF = 255 trang)

---

## Phần 1 — Đặt bài toán & Danh mục khảo sát (Slide 1–3)

### Slide 1 — Trang bìa
- **Tiêu đề EN:** Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration
- **Phụ đề VI:** Hệ thống Truy xuất Tăng cường Sinh xuyên ngôn ngữ đáng tin cậy cho bài toán Thuyết minh Du lịch Đa ngôn ngữ
- **Nhãn báo cáo:** Báo cáo Kết quả Khảo sát Tài liệu & Trao đổi Định hướng (Lần 1)
- **Badges:** `1. Cross-lingual Retrieval` · `2. Evidence Alignment` · `3. Conflict Detection` · `Phạm vi dự kiến: 6–8 ngôn ngữ`
- **Thông tin:** SV: Đỗ Trung Kiên (23020085 – K68-IT1) · GVHD: Cô Nguyễn Thị Hậu · Khoa CNTT – VNU-UET · 20/12/2026
- **Speaker Notes:**
  > *"Em chào cô ạ. Hôm nay em xin báo cáo kết quả khảo sát tài liệu lần 1 cho hướng đề tài Cross-lingual Tourism RAG mà em đã đăng ký với cô. Để cô dễ theo dõi và tiện góp ý, em chia bài báo cáo thành 5 phần: (1) đặt bài toán kèm ví dụ minh họa và danh mục phân loại 11 bài báo cốt lõi em đã đọc toàn văn; (2) phân tích chi tiết từng bài — mỗi bài một slide riêng gồm cơ chế, ưu–nhược điểm và điểm áp dụng; (3) khảo sát chi tiết các bộ dataset/benchmark công khai cùng kiểm chứng thực tế kho dữ liệu du lịch mở để suy ra gợi ý phạm vi 6–8 ngôn ngữ; (4) phác thảo khoảng trống, hướng mô hình và khung đánh giá/Demo dự kiến; và (5) lộ trình cùng 5 câu hỏi xin ý kiến định hướng của cô trước khi chốt Đề cương chi tiết ạ."*

### Slide 2 — Đặt vấn đề, Ví dụ Minh họa & Ranh giới Phạm vi
- **Sơ đồ minh họa kịch bản thực tế *(Illustrative Scenario — Văn Miếu – Quốc Tử Giám)*:**
  1. Du khách hỏi bằng tiếng Nhật/Pháp (`ja/fr`) → Bản nguồn ngôn ngữ đích còn sơ sài → Cần **Cross-lingual Retrieval** kéo thêm tài liệu từ bản gốc `vi/en` (*InfoGap*, EMNLP'24: trùng lặp `en–fr` chỉ `35%`, `en–ru` chỉ `23%`).
  2. Các bản ngôn ngữ & cẩm nang du lịch có chi tiết lệch nhau *(minh họa: mốc niên đại, số lượng bia tiến sĩ, giờ mở cửa)* → Cần **Conflict Detection** (*WikiCollide*, EMNLP'25: ngay trong Wikipedia `en` đã có `≥3.3%` mệnh đề tự mâu thuẫn).
  3. RAG thông thường dễ ảo giác, thiếu trích dẫn nguồn hoặc âm thầm chọn 1 phía → Cần **Evidence Alignment** để gắn trích dẫn tinh và minh bạch hóa thông tin xung đột.
- **Đầu vào / Đầu ra bài toán:**
  - *Đầu vào:* Truy vấn/địa điểm (POI) bằng ngôn ngữ đích $L_t$ + kho tri thức du lịch đa ngôn ngữ.
  - *Đầu ra:* Bản thuyết minh bằng $L_t$ có căn chỉnh bằng chứng xuyên ngôn ngữ và cảnh báo minh bạch khi nguồn mâu thuẫn.
- **Ranh giới Phạm vi (In-scope vs. Out-of-scope):**
  - *Tập trung (In-scope):* Cross-lingual Text Retrieval + Evidence Alignment + Conflict Detection trong thuyết minh du lịch.
  - *Ngoài phạm vi (tách 2 hướng còn lại của cô):* Không đi sâu *Multimodal Knowledge Graph RAG* hay *Agentic / Adaptive Personalized Narration*.
- **Speaker Notes:**
  > *"Để cô thấy rõ 3 trụ cột không phải 3 bài toán rời rạc mà là 1 chuỗi nhân quả, em lấy kịch bản minh họa về một di sản như Văn Miếu – Quốc Tử Giám. Khi du khách hỏi bằng tiếng Nhật hoặc Pháp, tài liệu ở ngôn ngữ đích thường thiếu chiều sâu nên ta bắt buộc phải truy xuất xuyên ngôn ngữ. Nhưng ngay khi gom nguồn từ nhiều ngôn ngữ, ta gặp xung đột thông tin thực tế — nghiên cứu WikiCollide cho thấy ngay trong Wikipedia tiếng Anh đã có ít nhất 3.3% sự kiện tự mâu thuẫn. Và nếu chỉ đưa vào RAG thông thường, mô hình dễ ảo giác hoặc tự chọn một phía mà không báo nguồn. Em cũng vạch rõ ranh giới để không lấn sang hai hướng còn lại cô gợi ý là Multimodal KG và Agentic cá nhân hóa."*

### Slide 3 — Danh mục & Phân loại 11 Bài báo Cốt lõi đã đọc
- **Tiêu chí chọn lọc:** **11/11 bài** giai đoạn **2024–2026** · **100% hội nghị CORE A\*/A** (ACL, EMNLP, EACL, SIGIR, NeurIPS, CVPR) · **11/11 đã đọc toàn văn PDF (255 trang)**.
- **Bảng phân loại 4 Nhánh × 3 Vai trò:**
  - *Nhánh 1 — Cross-lingual Retrieval (3):* `BGE-M3` (Findings ACL'24, `[Method]`) · `LAURA` (ACL'26 Main, `[Method]`) · `BordIRLines` (Findings ACL'25, `[Benchmark]`).
  - *Nhánh 2 — Evidence Alignment (3):* `Attribute First, then Generate` (ACL'24 Main, `[Method]`) · `MiniCheck` (EMNLP'24 Main, `[Method]`) · `STEMF` (Findings EACL'26, `[Method]`).
  - *Nhánh 3 — Conflict Detection (3):* `WikiContradict` (NeurIPS'24 D&B, `[Benchmark]`) · `InfoGap` (EMNLP'24 Main, `[Method+Data]`) · `FaithfulRAG` (ACL'25 Main, `[Method]`).
  - *Nhánh 4 — Du lịch & Di sản (2):* `M4-RAG` (CVPR'26, `[Benchmark]`) · `SynthTRIPs` (SIGIR'25, `[Method+Data]`).
- **Tóm tắt 3 vai trò:** **`6 [Method]`** (học cơ chế/thuật toán) · **`2 [Method+Data]`** (thuật toán + quy trình dữ liệu) · **`3 [Benchmark]`** (chẩn đoán SOTA + thước đo công khai).
- **Speaker Notes:**
  > *"Đây là danh mục cô đọng 11 bài báo cốt lõi nhất em chọn lọc và đọc toàn văn cả 11 file PDF. Toàn bộ đều thuộc giai đoạn 2024–2026 và đạt chuẩn hội nghị CORE A* hoặc A. Em phân rõ 3 vai trò để không bị lẫn: 6 bài Method giúp học cơ chế giải quyết bài toán; 2 bài lai Method+Data vừa có thuật toán vừa có quy trình xử lý dữ liệu thực; và 3 bài Benchmark giúp chẩn đoán lỗi của các mô hình hiện tại đồng thời cung cấp bộ dữ liệu công khai phục vụ so sánh đánh giá sau này."*

---

## Phần 2 — Phân tích Chi tiết 11 Paper (Slide 4–14 · 1 Paper / 1 Slide)

### Slide 4 — [Nhánh 1 · 1/11] `BGE-M3` (`M3-Embedding` · Findings ACL 2024 · A\* · `[Method]`)
- **Liên quan đến KLTN:** Xương sống truy xuất đa ngữ/xuyên ngữ trên 100+ ngôn ngữ (có `vi`), hỗ trợ tài liệu dài tới 8.192 token.
- **Cơ chế / Thiết lập lõi:** Backbone `XLM-RoBERTa-Large` (RetroMAE) tiền huấn luyện trên **1,2 tỷ cặp văn bản** (194 ngôn ngữ, 2.655 cặp xuyên ngữ). Xuất đồng thời **Dense (`[CLS]`) + Sparse/Lexical + Multi-Vector (ColBERT)**, tối ưu bằng **Self-Knowledge Distillation (SKD)** từ tổng điểm ensemble.
- **Ưu điểm:**
  - Vượt `mE5-large` và `E5-mistral-7b` trên cả 3 tác vụ: `MIRACL` `nDCG@10` **71.5** (vs `66.6` / `63.4`), `MKQA` `R@100` **75.5** (`vi`: **76.9** vs `OpenAI-3`: `71.1`), `MLDR` **65.0** (Tables 1–3).
  - SKD cực quan trọng: bỏ SKD làm Sparse tụt **-17.2 điểm** (`53.9 → 36.7`, Table 5).
- **Nhược điểm & Hạn chế:**
  - Chế độ **Sparse tụt mạnh ở truy xuất xuyên ngữ `MKQA`** (`45.3` vs `Dense 75.1`, Table 2) do ít token trùng khi khác ngôn ngữ/hệ chữ.
  - *Limitations (p. 9):* Chưa phân tích kỹ chênh lệch theo ngữ hệ; tài liệu quá dài tốn tài nguyên; độ khái quát miền thực tế cần kiểm chứng thêm.
- **Biểu đồ riêng (`chart_s04_bgem3.png`):** So sánh `nDCG@10` / `R@100` trên `MIRACL`, `MKQA` và `MLDR` giữa `BM25`, `OpenAI-3`, `mE5-large`, `E5-mistral-7b`, `M3-Dense`, `M3-Sparse`, `M3-All`.
- **Quan tâm & Áp dụng cho KLTN:** Dùng `BGE-M3` (`Dense+Sparse`) làm retriever nền (mở rộng thêm `vi`), nhưng cần tầng rerank cân bằng ngôn ngữ ở bước sau vì bản thân retriever vẫn có bias ngôn ngữ.
- **Speaker Notes:**
  > *"Bài đầu tiên là BGE-M3 tại Findings ACL 2024. Điểm mạnh lớn nhất là một mô hình duy nhất xuất được cả 3 biểu diễn Dense, Sparse và Multi-vector cho hơn 100 ngôn ngữ, có tiếng Việt, nhờ kỹ thuật tự chưng cất tri thức SKD — bỏ SKD riêng nhánh Sparse tụt tới 17.2 điểm. Ở trên MKQA tiếng Việt, BGE-M3 đạt Recall@100 là 76.9, vượt cả OpenAI-3 là 71.1. Tuy nhiên biểu đồ bên phải cũng chỉ ra rõ điểm yếu: khi hỏi xuyên ngôn ngữ khác hệ chữ trên MKQA, nhánh Sparse tụt xuống chỉ còn 45.3 do thiếu từ trùng, nên trong bài toán du lịch ta không thể dùng riêng Sparse mà phải phối hợp Dense+Sparse."*

### Slide 5 — [Nhánh 1 · 2/11] `LAURA` (`All Languages Matter` · ACL 2026 Main · A\* · `[Method]`)
- **Liên quan đến KLTN:** Chỉ ra **thiên lệch ngôn ngữ hệ thống ở khâu reranker đa ngữ** — nút cổ chai trực tiếp của Trụ cột 1.
- **Cơ chế / Thiết lập lõi:** `BGE-M3` lấy top-50 trên Wikipedia **13 ngôn ngữ** (`MKQA ∩ KILT NQ`, 2.7K test) → reranker (`BGE-Reranker-V2-M3`, `Qwen3-Reranker-0.6B`). Đề xuất **LAURA** 2 giai đoạn: *Stage 1 lọc cân bằng theo ngôn ngữ* + *Stage 2 gán nhãn utility từ 4 LLM* ($\theta=0.8$) để fine-tune listwise; đo công bằng bằng **`PEER`** (Kruskal–Wallis H, Eq. 6).
- **Ưu điểm:**
  - Chẩn đoán chính xác cận trên **Oracle** và cải thiện mạnh sau huấn luyện: `BGE-Reranker` tăng `NDCG@5` `0.467 → 0.553`, `PEER` `0.594 → 0.663`, giảm JS divergence hơn nửa (`0.203 → 0.090`, Tables 3–6).
  - Tương quan giữa điểm reranker và chất lượng sinh tăng **+25%** (BGE) và **+108%** (Qwen3).
- **Nhược điểm & Hạn chế:**
  - Reranker mặc định dồn **>70% top-5 vào EN + ngôn ngữ truy vấn**, kém Oracle **14.7–16.4 điểm** (Pearson < 0.20, Table 1–2).
  - *Limitations (p. 9):* Mới can thiệp reranker; gán nhãn utility tốn suy luận 4 LLM; tối ưu cho QA ngắn và **chưa có tiếng Việt (`vi`)**.
- **Biểu đồ riêng (`chart_s05_laura.png`):** So sánh `Qwen3-Rerank`, `BGE-Rerank`, `Oracle Upper` trên `Llama-8B` và `Qwen2.5-7B` (Table 1) + panel phụ hiệu quả `LAURA` trên `NDCG@5` & `PEER`.
- **Quan tâm & Áp dụng cho KLTN:** Kế thừa tư tưởng *Stage 1 phân nhóm cân bằng theo ngôn ngữ* (dạng training-free trên reranker nhẹ) và dùng độ đo **`PEER`** để kiểm định công bằng ngôn ngữ cho hệ thống du lịch.
- **Speaker Notes:**
  > *"Sang bài LAURA ở ACL 2026 — đây là phát hiện rất đắt cho Trụ cột 1. Nhiều người tưởng dùng BGE-M3 tốt là xong, nhưng LAURA chứng minh ngay cả khi retriever đã kéo đúng tài liệu về top-50, bộ reranker mặc định như BGE-Reranker-V2-M3 lại dồn hơn 70% kết quả top-5 về tiếng Anh và ngôn ngữ truy vấn, thua cận trên Oracle tới 14.7 đến 16.4 điểm! Dù gán nhãn toàn bộ 4 LLM khá nặng và bài chưa có tiếng Việt, ta có thể lấy trực tiếp ý tưởng Stage 1 phân nhóm cân bằng ngôn ngữ kết hợp độ đo PEER để giảm thiên lệch."*

### Slide 6 — [Nhánh 1 · 3/11] `BordIRLines` (Findings ACL 2025 · A\* · `[Benchmark]`)
- **Liên quan đến KLTN:** **Public Benchmark** gần nhất nối cả 3 trụ cột (truy xuất đa ngữ, trích dẫn `<docN>` và xung đột góc nhìn địa lý–văn hóa), có tiếng Việt.
- **Cơ chế / Thiết lập lõi:** **720 truy vấn**, 251 lãnh thổ, **49 ngôn ngữ** (7.436 đoạn Wikipedia). Chuẩn hóa **5 chế độ IR** (`no_ir`, `qlang`, `en_only`, `qlang+en`, `rel_langs` + đối chứng `swap_docs`). Đo độ nhất quán `CS`, thiên lệch `ΔCS`, tỷ lệ đưa vào ngữ cảnh `nr` và tỷ lệ trích dẫn `cr`.
- **Ưu điểm:**
  - Chứng minh **truy xuất đa ngữ (`rel_langs`) tăng mạnh độ nhất quán** (Command-R `+17.2`, kéo `ΔCS` của GPT xuống `2.4–3.6`), trong khi `qlang` làm giảm Consistency của `GPT-4o` (`-5.8`, Fig. 3).
  - Công khai toàn bộ dữ liệu + code `BGE-M3`/Faiss (`MIT`).
- **Nhược điểm & Hạn chế:**
  - *Bằng chứng thiên lệch (Sec. 6.1):* `BGE-M3` thiên ngôn ngữ hỏi **1.64×**, OpenAI embedding thiên EN **1.72×**; tiếng Hàn `ko` bị trích dẫn thấp (`cr=28.5%` dù `nr=54.7%`).
  - *Limitations (pp. 9–10) & Table 2 (p. 13):* Miền tranh chấp lãnh thổ; giải thích bắt buộc viết bằng **tiếng Anh**; **tiếng Việt chỉ có 40 đoạn / 3 thực thể**.
- **Biểu đồ riêng (`chart_s06_bordirlines.png`):** 2 panel: (a) Sơ đồ 5 chế độ IR + chênh lệch Consistency; (b) Thiên lệch truy xuất/trích dẫn (`BGE-M3` vs. `OpenAI` & `ko` `nr vs cr`).
- **Quan tâm & Áp dụng cho KLTN:** Dùng làm Public Benchmark Trụ cột 1, học thẳng **thiết kế ablation 5 chế độ IR** và cặp chỉ số `nr/cr` để kiểm tra xem bản thuyết minh viết *bằng ngôn ngữ đích* có thiên trích nguồn tiếng Anh không.
- **Speaker Notes:**
  > *"BordIRLines tại Findings ACL 2025 là một bài Benchmark cực giá trị vì nó cho ta cả dữ liệu công khai lẫn góc nhìn chẩn đoán SOTA. Khi so sánh 5 chế độ truy xuất, họ chứng minh truy xuất đa ngữ rel_langs nhất quán hơn hẳn so với chỉ truy xuất cùng ngôn ngữ qlang. Đồng thời bài cũng bắt bệnh trực tiếp cho hai embedding phổ biến nhất: BGE-M3 thiên ngôn ngữ câu hỏi 1.64 lần còn OpenAI thiên tiếng Anh 1.72 lần. Điểm cần lưu ý từ Phụ lục Table 2 là tiếng Việt trong BordIRLines chỉ có 40 đoạn văn trên 3 thực thể nên không thể đánh giá riêng tiếng Việt nếu chỉ dựa vào bộ này."*

### Slide 7 — [Nhánh 2 · 1/11] `Attribute First, then Generate` (ACL 2024 Main · A\* · `[Method]`)
- **Liên quan đến KLTN:** Định hình cách thiết kế **sinh thuyết minh gắn trích dẫn tinh từ gốc** (Trụ cột 2), thay vì sinh tự do rồi mới gán nguồn.
- **Cơ chế / Thiết lập lõi:** Tách bài toán sinh có căn cứ thành **3 bước tuần tự**: *(a) Content Selection* (trích span ngắn nguyên văn) → *(b) Sentence Planning* (gom cụm span theo từng câu) → *(c) Sentence-by-Sentence Generation* $p(s_{i+1}\mid s_{1:i}, C_{i+1})$. Thử trên `MDS` (DUC/TAC/Multi-News) và `LFQA` (`Gemini ICL-CoT` & `PRIMERA 447M`).
- **Ưu điểm:**
  - Trên `LFQA` (`ATTR. FIRST ICL-CoT`, Tables 2 & 4): **`AutoAIS 89.3%`** (vs `ALCE 49.8%`), câu không nguồn **`0.0%`** (vs `26.9%`), độ dài trích dẫn ngắn hơn **~45×** (`48.2` vs `2.153` tok); `AIS` người chấm **`94.4%`** (vs `87.6%`).
  - Giảm mạnh thời gian con người kiểm chứng: **-53% trên MDS** (`47s → 22s`, Table 3) và **-41% trên LFQA** (`59s → 35s`, Table 4).
- **Nhược điểm & Hạn chế:**
  - Trên `MDS`, `AIS` người chấm thấp hơn `ALCE` (`79.9` vs `89.3`), nhưng ~42% câu bị chấm lỗi thực chất được nâng đỡ một phần từ câu sát cạnh (p. 7).
  - *Limitations (p. 9):* Tốn nhiều lượt gọi mô hình hơn sinh trực tiếp; **có thể lan truyền lỗi giữa các bước**; chỉ mới thử trên **tiếng Anh**.
- **Sơ đồ/Biểu đồ riêng (`chart_s07_attrfirst.png`):** 2 panel: (a) Sơ đồ 3 bước *Select → Plan → Generate*; (b) So sánh `ALCE` vs. `ATTR. FIRST ICL-CoT` trên `LFQA` (`AutoAIS`, `AIS` người chấm, thời gian kiểm chứng giây).
- **Quan tâm & Áp dụng cho KLTN:** Kế thừa thẳng triết lý *chọn bằng chứng trước → phát hiện xung đột → sinh thuyết minh từng phần* (**Select–Verify–Narrate**) để người dùng du lịch dễ kiểm chứng từng câu.
- **Speaker Notes:**
  > *"Sang Trụ cột 2, bài Attribute First then Generate ở ACL 2024 giải quyết đúng câu hỏi: làm sao để người đọc kiểm chứng trích dẫn mà không phải đọc lại cả một trang Wikipedia? Họ tách thành 3 bước: chọn các đoạn ngắn nguyên văn, gom cụm theo câu, rồi mới sinh từng câu theo cụm đó. Kết quả trên LFQA rất ấn tượng: AutoAIS tăng từ 49.8 lên 89.3%, độ dài đoạn trích dẫn ngắn hơn gần 45 lần và giảm từ 41 đến 53% thời gian người đọc kiểm chứng. Nhược điểm là phải gọi mô hình nhiều lượt hơn và mới chỉ thử trên tiếng Anh."*

### Slide 8 — [Nhánh 2 · 2/11] `MiniCheck` (EMNLP 2024 Main · A\* · `[Method]`)
- **Liên quan đến KLTN:** Cung cấp mô hình **kiểm chứng trung thực (faithfulness verifier) siêu nhẹ** và bằng chứng lý thuyết để tách Trụ cột 2 với Trụ cột 3.
- **Cơ chế / Thiết lập lõi:** Tổng hợp tương phản **C2D** (7.1K) + **D2C** (7.3K) + **ANLI** (21K) = **35K mẫu** (so với 4.7M của `AlignScore`) để fine-tune **`MiniCheck-FT5` (770M)** và **`MiniCheck-DBTA` (355M)**. Đánh giá zero-shot ngưỡng cố định $t=0.5$ trên **`LLM-AggreFact`** (10 bộ dữ liệu, 13K câu test).
- **Ưu điểm:**
  - `MiniCheck-FT5` (770M) đạt **`74.7% BAcc`**, bám sát **`GPT-4` (`75.3%`)** nhưng **chi phí rẻ hơn >400×** (`$0.24` vs `$107`), vượt `AlignScore` (`70.4%`) và `T5-NLI-11B` (`61.0%`, Table 2).
  - Không cần tinh chỉnh ngưỡng theo từng miền; công khai toàn bộ code và benchmark `LLM-AggreFact`.
- **Nhược điểm & Hạn chế:**
  - **Chi tiết sống còn (Footnote 2, p. 2):** Chủ động **loại bỏ hoàn toàn lớp `Contradiction`**, gộp cả *mâu thuẫn* và *trung tính* về chung nhãn `0 (unsupported)`.
  - *Limitations (pp. 9–10):* **Chỉ hỗ trợ tiếng Anh**; không giải thích vị trí lỗi; tách mệnh đề không tăng BAcc (`74.7 → 73.3`, Table 5) nhưng vẫn cần cho định vị lỗi.
- **Biểu đồ riêng (`chart_s08_minicheck.png`):** So sánh `BAcc (%)` vs. chi phí suy luận (`$`) trên `LLM-AggreFact` (thang log) + nhãn cảnh báo Footnote 2.
- **Quan tâm & Áp dụng cho KLTN:** Dùng làm baseline *Translate-to-EN + MiniCheck*; đồng thời Footnote 2 là bằng chứng học thuật chứng minh **verifier nhị phân Trụ cột 2 KHÔNG thể thay thế bộ phát hiện xung đột (Trụ cột 3)**.
- **Speaker Notes:**
  > *"MiniCheck tại EMNLP 2024 là một bài rất thực dụng: chỉ cần 35 nghìn mẫu tổng hợp tương phản, họ huấn luyện mô hình 770M tham số đạt 74.7% Balanced Accuracy, ngang GPT-4 nhưng rẻ hơn hơn 400 lần. Tuy nhiên khi đọc toàn văn đến Footnote 2 ở trang 2, em phát hiện một chi tiết cực kỳ quan trọng: MiniCheck chủ động bỏ lớp Contradiction, gộp cả 'mâu thuẫn' và 'không đủ thông tin' về chung nhãn 0. Điều này chứng minh rạch ròi rằng Trụ cột 2 kiểm tra trung thực không thể thay thế Trụ cột 3 phát hiện xung đột."*

### Slide 9 — [Nhánh 2 · 3/11] `STEMF` (Findings EACL 2026 · A · `[Method]`)
- **Liên quan đến KLTN:** Kiểm chứng trực tiếp câu hỏi lớn: *"Có nên dịch hết câu trả lời sang tiếng Anh rồi chấm bằng verifier tiếng Anh không?"*
- **Cơ chế / Thiết lập lõi:** Khung **Self-Taught** lặp 3–5 vòng trên `WikiLingua` bằng **Indirect Corruption** (làm sai tài liệu gốc rồi tóm tắt) + chỉ lấy mẫu khớp nhãn → **LoRA chỉ huấn luyện 50% tầng giữa** trên LLM 2B–9B. Chấm cấp câu theo rubric JSON **9 loại lỗi `FineSurE`**.
- **Ưu điểm:**
  - Trên `MEMERAG`, `mFACE`, `FRANK` (7 langs): **`gemma-2-9b + STEMF` (`78.5% BAcc`)** và **`Qwen2.5-7B + STEMF` (`77.4%`)** vượt `Bespoke-MiniCheck-7B` (`76.1%`) và bám sát `Qwen2.5-72B` (`80.0%`, Table 1).
  - Huấn luyện tầng giữa giảm nửa bộ nhớ LoRA và hội tụ nhanh hơn (`+6.1` vs `+3.0` vòng 1); **dữ liệu tiếng Anh chuyển giao xuyên ngữ tốt nhất (`+7.8%`, Fig. 2)**.
- **Nhược điểm & Hạn chế:**
  - **Bằng chứng phản bác `Translate-to-EN` (Table 4, p. 8):** Dịch sang tiếng Anh trước khi chấm làm **TỤT `-1.8%` đến `-5.4%` BAcc** trên FR/DE/ES (chỉ giúp Hindi vốn yếu `+1.4% → +4.1%`).
  - *Limitations (p. 9):* Sinh giải thích CoT chậm hơn classifier; chỉ mới kiểm thử *within-language* (cùng ngôn ngữ) và **thiếu `vi` / CJK**.
- **Biểu đồ riêng (`chart_s09_stemf.png`):** Biểu đồ `Δ BAcc (%)` khi `Translate-to-EN` so với `Native Multilingual` trên 3 mô hình (`gemma-2-9b`, `Qwen2.5-7B`, `Qwen2.5-3B`) ở `DE, ES, FR` vs. `HI` (Table 4).
- **Quan tâm & Áp dụng cho KLTN:** Loại bỏ giả định ngây thơ *"cứ dịch sang EN để chấm"*; tái sử dụng **rubric JSON 9 loại lỗi `FineSurE`** và cân nhắc nhánh fine-tune nhẹ 50% tầng giữa nếu được Cô góp ý.
- **Speaker Notes:**
  > *"Với bài toán đa ngôn ngữ, câu hỏi rất tự nhiên là sao không dịch hết sang tiếng Anh rồi dùng MiniCheck chấm cho tiện? Bài STEMF tại EACL 2026 đã thực nghiệm trực tiếp và trả lời rất rõ trên Table 4: dịch sang tiếng Anh làm tụt từ 1.8 đến 5.4 điểm Balanced Accuracy ở tiếng Pháp, Đức, Tây Ban Nha do méo nghĩa dịch thuật — nó chỉ có lợi với tiếng Hindi vốn mô hình nền còn yếu. Do đó hướng đúng cho khóa luận là hậu kiểm trung thực đa ngữ trực tiếp theo rubric 9 loại lỗi thay vì đi vòng qua tiếng Anh."*

### Slide 10 — [Nhánh 3 · 1/11] `WikiContradict` (NeurIPS 2024 D&B · A\* · `[Benchmark]`)
- **Liên quan đến KLTN:** **Public Benchmark** xung đột tri thức **thực tế trên Wikipedia** sát miền lịch sử–địa danh nhất cho Trụ cột 3.
- **Cơ chế / Thiết lập lõi:** Thu thập ~1.200 bài Wikipedia gắn thẻ biên tập (`inconsistent`, `contradict-other`) → người gán nhãn **253 ca thực** (**64% Explicit / 36% Implicit**, 4 trục phân loại). Thử nghiệm **5 mẫu prompt** (Template 1→5) và đề xuất judge **`WikiContradictEval`** (F1 `80.4–82.5`).
- **Ưu điểm:**
  - Phản ánh đúng xung đột tự nhiên (số liệu, niên đại, công trình, suy luận ẩn) — sát dữ liệu du lịch/di sản hơn các bài thay thực thể giả lập.
  - Công khai dữ liệu (`MIT`) và phát hiện **mẫu đánh giá sống còn** về tỷ lệ báo động giả trên ngữ cảnh không xung đột.
- **Nhược điểm & Hạn chế:**
  - Prompt chuẩn (Template 4): cả 5 LLM thất bại (`Correct` chỉ **`2.1%–10.4%`**); ngay cả Template 5 chỉ đạt `43.8%` trên `Llama-3-70B` (`60%` Explicit vs **`17.6%` Implicit**, Table 2).
  - **CẢNH BÁO ĐỎ (Sec. 4, p. 7):** Trên cặp **KHÔNG xung đột**, **`GPT-4` tự bịa mâu thuẫn 56% ca** (chỉ xác nhận đúng `44%`), **`Llama-3-70B` báo động giả 52%**!
  - *Limitations (p. 8):* Quy mô nhỏ (253 ca), **đơn ngữ EN**, QA ngắn (tác giả ghi chú phụ ca EN–FR ngoài tập chính).
- **Biểu đồ riêng (`chart_s10_wikicontradict.png`):** 2 panel: (a) Prompt Template 4 vs Template 5 (Explicit vs Implicit); (b) Độ chính xác phát hiện trên cặp *Có xung đột* vs. *Không xung đột (báo động giả >50%)*.
- **Quan tâm & Áp dụng cho KLTN:** Dùng làm Public Benchmark Trụ cột 3 + học thang chấm 3 mức (*Correct/PC/IC*) + **tuyệt đối không prompt LLM trần** mà phải đo song song **False Positive Rate** trên tập *conflict-free*.
- **Speaker Notes:**
  > *"Ở Trụ cột 3, WikiContradict tại NeurIPS 2024 mang lại một cú tỉnh táo rất lớn. Trên các mâu thuẫn Wikipedia thật — đặc biệt 36% là mâu thuẫn ẩn cần suy luận — LLM dùng prompt chuẩn chỉ trả lời đúng từ 2 đến 10%. Nguy hiểm hơn, ở phần đánh giá phụ trang 7, khi đưa hai đoạn văn hoàn toàn nhất quán đã sửa hết mâu thuẫn và hỏi 'có xung đột không?', GPT-4 lại tự bịa lý do mâu thuẫn ở 56% trường hợp, còn Llama-3-70B là 52%! Điều này bắt buộc thiết kế của ta phải có tầng lọc trước và luôn đo tỷ lệ báo động giả trên cặp không xung đột."*

### Slide 11 — [Nhánh 3 · 2/11] `InfoGap` (EMNLP 2024 Main · A\* · `[Method+Data]`)
- **Liên quan đến KLTN:** **Cầu nối kỹ thuật cốt lõi giữa Trụ cột 2 & 3** — ghép cặp mệnh đề cùng chủ đề giữa các phiên bản Wikipedia khác ngôn ngữ.
- **Cơ chế / Thiết lập lõi:** 2 mô-đun trên 2.7K tiểu sử Wikipedia **3 ngôn ngữ (`en, fr, ru`)**:
  1. **`X-FACTALIGN`:** Tách mệnh đề theo đoạn → nhúng **`LaBSE`** → đồ thị hai phía `MaxSim` + **hiệu chỉnh hubness** $D(e_i,f_j) = d(e_i,f_j) - \text{hubness}(f_j)$.
  2. **`X-FACTMATCH`:** Kiểm tra kéo theo kèm 2 mệnh đề ngữ cảnh, chưng cất sang `flan-t5-large` (EN–FR) / `mt5-large` (EN–RU).
- **Ưu điểm:**
  - `X-FACTALIGN` rất nhẹ và chính xác (`F1 = 0.78–0.90` so với nhãn người $\kappa = 0.71\text{–}0.78$, Table 2).
  - Định lượng rõ hiệu ứng **Local Heroes** (Sec. 3.2, Fig. 3): trung vị độ phủ `En→Fr = 0.35`, `En→Ru = 0.23`; nhân vật bản địa có lượng tin riêng cao hơn `+17%` đến `+26%`!
- **Nhược điểm & Hạn chế:**
  - **Chứng minh NLI thuần thất bại xuyên ngữ (Table 2, p. 4):** `cross-encoder/nli-roberta-base` đạt `0.27–0.52 F1`, **thua cả Random (`0.35–0.62`) ở 3/4 chiều**; `flan-t5-large` vỡ hoàn toàn trên chữ Cyrillic.
  - *Limitations (pp. 9–10):* Miền tiểu sử, mới 3 ngôn ngữ, **chưa có ablation cho từng thành phần `X-FACTALIGN`**, chưa tích hợp vào RAG.
- **Biểu đồ riêng (`chart_s11_infogap.png`):** Biểu đồ cột F1 trên 4 chiều xuyên ngữ (`En→Fr`, `Fr→En`, `En→Ru`, `Ru→En`) giữa `INFOGAP`, `nli-roberta-base` và `Random` + hộp công thức hiệu chỉnh hubness.
- **Quan tâm & Áp dụng cho KLTN:** Trong du lịch, mọi câu về cùng 1 địa danh đều lặp tên địa danh đó → **công thức hiệu chỉnh hubness** là vũ khí tránh ghép nhầm câu trước khi chạy kiểm chứng mâu thuẫn xuyên ngữ.
- **Speaker Notes:**
  > *"InfoGap tại EMNLP 2024 là cầu nối kỹ thuật đẹp nhất giữa Trụ cột 2 và 3. Họ chỉ ra nếu lấy nguyên một mô hình NLI có sẵn chạy xuyên ngôn ngữ, điểm F1 chỉ đạt 0.27 đến 0.52 — thua cả đoán ngẫu nhiên ở 3 trên 4 chiều! Thay vào đó, họ dùng thuật toán X-FACTALIGN kết hợp hiệu chỉnh hubness: trừ đi độ 'hút' trung bình của mỗi mệnh đề trước khi ghép cặp. Công thức này cực kỳ hợp với miền du lịch, vì hàng chục câu nói về Văn Miếu đều lặp lại chữ 'Văn Miếu', rất dễ bị ghép nhầm nếu không khử hubness."*

### Slide 12 — [Nhánh 3 · 3/11] `FaithfulRAG` (ACL 2025 Main · A\* · `[Method]`)
- **Liên quan đến KLTN:** Giải quyết câu hỏi: *"Khi đã phát hiện xung đột, sinh câu trả lời thế nào để không bám mù trí nhớ cũng không hiểu sai ngữ cảnh?"*
- **Cơ chế / Thiết lập lõi:** Pipeline 3 giai đoạn không cần fine-tune LLM: *(1) Self-Fact Mining* (tách mệnh đề tham số $F_{\text{self}}$) → *(2) Contextual Knowledge Alignment* (cosine similarity chọn top-$k$ đoạn căn chỉnh) → *(3) `Self-Think` (`RSTR`)* lập luận có cấu trúc `[Fact Analysis] → [Option Matching] → [Context Check] → [Final Verification]`. Đo `ACC` và **`M_R` (Memorization Ratio)**.
- **Ưu điểm:**
  - Giảm đồng thời lỗi bám trí nhớ (**Case 1: `-6.8%`**) lẫn lỗi hiểu sai ngữ cảnh (**Case 2: `-1.6%`**, so với phương pháp cũ làm vọt Case 2 `+12.8%`).
  - Không làm hỏng ca **không xung đột** (`MuSiQue-golden`: `+1.3%`, `SQuAD-golden`: `+1.4%`, Table 2; trong khi `KRE` tụt **`-13.8%`**).
- **Nhược điểm & Hạn chế:**
  - *Ablation Table 3 (p. 8):* Dùng **`Naive CoT`** trên ngữ cảnh mâu thuẫn làm tụt **`-17.1` điểm** (`81.9 → 64.8`); bỏ toàn bộ `Self-Think` tụt **`-22.2` điểm** (`81.9 → 59.8`).
  - *Limitations (p. 9):* Mới giải xung đột *context–memory* **đơn ngữ tiếng Anh**; tốn nhiều lượt gọi LLM.
- **Biểu đồ riêng (`chart_s12_faithfulrag.png`):** Biểu đồ Ablation từ Table 3 (`Full 81.9`, `w/o Think 75.2`, `Only CoT 64.8`, `w/o Self-Think 59.8`) + sơ đồ mini 3 giai đoạn.
- **Quan tâm & Áp dụng cho KLTN:** Mở rộng bước căn chỉnh từ *self-fact vs. context* sang **mệnh đề giữa các nguồn ngôn ngữ $L_1$ vs. $L_2$**; dùng khuôn lập luận cấu trúc thay vì Naive CoT.
- **Speaker Notes:**
  > *"Sau khi phát hiện mâu thuẫn, câu hỏi tiếp theo là sinh thuyết minh thế nào? FaithfulRAG tại ACL 2025 chỉ ra một cái bẫy rất lớn ở bảng ablation Table 3: nếu cứ bảo LLM suy nghĩ từng bước kiểu Naive CoT trên ngữ cảnh mâu thuẫn, độ chính xác tụt tới 17.1 điểm vì mô hình tự hoang mang trước thông tin trái chiều! Quy trình Self-Fact Mining kết hợp căn chỉnh mức mệnh đề và lập luận có cấu trúc Self-Think giúp giảm cả hai loại lỗi và thậm chí còn tăng nhẹ điểm khi không có xung đột. Tuy nhiên bài mới làm đơn ngữ tiếng Anh cho xung đột context-memory, nên ta có dư địa mở rộng sang liên nguồn đa ngôn ngữ."*

### Slide 13 — [Nhánh 4 · 1/2] `M4-RAG` (CVPR 2026 · A\* · `[Benchmark]`)
- **Liên quan đến KLTN:** Benchmark văn hóa–địa danh đa ngôn ngữ quy mô lớn nhất giai đoạn 2025–2026; kiểm chứng **tác động thật của bằng chứng phi-Anh lên LLM lớn**.
- **Cơ chế / Thiết lập lõi:** **>80K VQA** (`CVQA` + `WorldCuisines`) + **~530K bài Wikipedia** (04/2025) trên **42 ngôn ngữ**, **tách chunk theo đề mục (`heading-aware`)**. So sánh 4 chế độ (*No-RAG, Oracle, Text-RAG `mE5`, Multimodal RAG*) trên 11 model (3B–72B). Đo `Macro Accuracy`, `Correctness Retention` và `Correction Rate`.
- **Ưu điểm:**
  - Quy mô lớn, mã nguồn mở; quy trình tách chunk theo cấu trúc đề mục Wikipedia giữ nguyên ngữ cảnh lịch sử/văn hóa.
  - Chỉ ra **2 quy luật thực nghiệm lớn** (*Inverse Scaling* do *inertial priors* + *cú sập ngữ cảnh phi-Anh*) giúp thiết kế phân tích lỗi sắc bén.
- **Nhược điểm & Hạn chế:**
  - **Bằng chứng phi-Anh làm tụt mạnh (Sec. 4.4, Fig. 6):** Đổi *oracle context* sang ngôn ngữ đích làm giảm tới **`-32.4%`** (`Qwen2.5-VL 32B`) và **`-28.8%`** (`Pangea 7B`); khoảng trống Oracle–RAG còn `20–30%`.
  - *Table 5 (p. 20):* **Không có tiếng Việt (`vi`) và tiếng Đức (`de`)**; chỉ VQA trắc nghiệm ngắn, thiếu citation & conflict.
- **Biểu đồ riêng (`chart_s13_m4rag.png`):** 2 panel: (a) *Inverse Scaling* (`Gemma3 4B +5.74%`, `Qwen2.5-VL 3B +7.34%` vs `Gemma3 27B -1.75%`, `Qwen2.5-VL 72B -1.48%`); (b) Mức sụt giảm khi ngữ cảnh bằng chứng không phải tiếng Anh (`-32.4%` / `-28.8%`).
- **Quan tâm & Áp dụng cho KLTN:** Học kỹ thuật **heading-aware chunking** cho kho du lịch Wikipedia/Wikivoyage; dùng cặp chỉ số *Retention vs. Correction Rate* để đo xem LLM lớn có bị "cứng đầu" bỏ qua bằng chứng bản địa không.
- **Speaker Notes:**
  > *"Sang nhánh miền văn hóa – du lịch, M4-RAG tại CVPR 2026 là một benchmark cực kỳ quy mô với hơn 530 nghìn bài Wikipedia trên 42 ngôn ngữ. Ngoài kỹ thuật tách đoạn theo đề mục heading-aware rất đáng học, họ phát hiện hai quy luật gây bất ngờ: thứ nhất là Inverse Scaling — RAG giúp mô hình nhỏ tăng điểm rõ rệt nhưng lại làm mô hình lớn 27B đến 72B giảm nhẹ do quán tính tri thức cũ; thứ hai, đổi ngữ cảnh bằng chứng sang ngôn ngữ không phải tiếng Anh làm độ chính xác sụt tới 32.4%. Đáng tiếc là bộ này chưa có tiếng Việt và tiếng Đức, và mới dừng ở câu hỏi trắc nghiệm ngắn."*

### Slide 14 — [Nhánh 4 · 2/2] `SynthTRIPs` (SIGIR 2025 · A\* · `[Method+Data]`)
- **Liên quan đến KLTN:** Tiền lệ **hội nghị IR hạng A\*** công nhận **Wikivoyage** là nguồn dữ liệu du lịch mở hợp chuẩn; định lượng trực tiếp **đánh đổi giữa văn phong và độ bám nguồn**.
- **Cơ chế / Thiết lập lõi:** Xây **KB 200 thành phố / 43 quốc gia châu Âu** từ 4 nguồn (**`Wikivoyage Listings`** phân loại bằng `bart-large-mnli`, Tripadvisor, Where&When, Nomadlist). Gom cụm `PersonaHub` (200 persona) → sinh **4.604 truy vấn** bởi `Llama-3.2-90B` & `Gemini-1.5-Pro` ở 3 chế độ: `q_v` (vanilla), `q_p0` (zero-shot persona), `q_p1` (single-shot persona).
- **Ưu điểm:**
  - Quy trình xây KB & đánh giá kép (`GPT-4o J-LLM` + 2 chuyên gia, `MAE clarity = 0.011`, `groundedness = 0.083`) tái lập 100%, công khai trên HuggingFace/GitHub.
  - Phơi bày rõ **Popularity Bias (Sec. 5.8, p. 9):** Ngay cả khi yêu cầu thành phố *ít phổ biến*, `RecGenLLM` (web grounding) vẫn gợi ý thành phố nổi tiếng tới **77%** số lần!
- **Nhược điểm & Hạn chế:**
  - **Sụp đổ Groundedness khi thiên về phong cách/persona (Table 2, p. 7):** `q_v → q_p1`, filter recall tụt thảm **`0.759 → 0.043`** (`Llama J-LLM`) và **`0.717 → 0.042`** (`Gemini J-LLM`), dù Persona Alignment vọt lên `60–61%`!
  - *Sec. 6 (p. 9):* **Chỉ tiếng Anh & 200 TP châu Âu**; sinh truy vấn gợi ý chứ không sinh thuyết minh hay kiểm tra xung đột đa ngữ.
- **Biểu đồ riêng (`chart_s14_synthtrips.png`):** Biểu đồ đánh đổi `Groundedness (F)` vs. `Persona Alignment (p)` qua 3 chế độ `q_v → q_p0 → q_p1` trên `Llama-3.2-90B` & `Gemini-1.5-Pro` (Table 2) + thanh chú thích `77% Popularity Bias`.
- **Quan tâm & Áp dụng cho KLTN:** Xác nhận giá trị của nguồn **Wikivoyage** (lớp bổ trợ phong cách du lịch) và củng cố lý do phải ràng buộc **Evidence Alignment** chặt để bài thuyết minh không bị "phiêu" xa nguồn dữ liệu.
- **Speaker Notes:**
  > *"Bài cốt lõi thứ 11 là SynthTRIPs tại SIGIR 2025. Đây là tiền lệ hội nghị A* công nhận Wikivoyage làm nguồn tri thức du lịch mở. Biểu đồ Table 2 bên phải cho thấy một sự đánh đổi cực kỳ sắc nét của miền du lịch: khi đẩy mạnh phong cách cá nhân hóa từ q_v sang q_p1, độ khớp phong cách tăng lên 60%, nhưng độ bám nguồn tụt thẳng từ 0.76 xuống chỉ còn 0.04! Hơn nữa ngay cả khi có web grounding, LLM vẫn thiên vị điểm đến nổi tiếng tới 77%. Điều đó củng cố thêm rằng thuyết minh du lịch bắt buộc phải có cơ chế neo bằng chứng chặt chứ không thể thả cho LLM tự kể."*

---

## Phần 3 — Phân tích Chi tiết Datasets / Benchmarks & Suy luận Ngôn ngữ (Slide 15–19)

### Slide 15 — Datasets & Benchmarks · Trụ cột 1 (Cross-lingual Retrieval)
- **4 bộ công khai đã xác minh chi tiết:**
  1. **`BordIRLines`** *(ACL'25 · MIT)* — **Có gì:** 720 câu hỏi, 251 lãnh thổ, 7.436 đoạn Wikipedia (kho đầy đủ 61.834 đoạn), nhãn `relevance`, `viewpoint`, `nr/cr` · **Ngôn ngữ:** 49 langs (**có `vi`**, nhưng chỉ **40 đoạn / 3 thực thể**) · **Hạn chế:** Chính trị–lãnh thổ; câu trả lời giải thích bằng EN · **Dùng làm gì:** Benchmark chính kiểm định bias truy xuất/trích dẫn + ablation 5 chế độ IR.
  2. **`MKQA`** *(TACL'21 · CC BY-SA 3.0)* — **Có gì:** 10.000 câu hỏi mở song song (lọc giao KILT như `LAURA`) · **Ngôn ngữ:** 26 langs (**có `vi`**) · **Hạn chế:** Không có nhãn trích dẫn hay xung đột; QA ngắn · **Dùng làm gì:** Benchmark xuyên ngữ `qlang → EN/multi` đo `Recall@k`, `nDCG@k`, `PEER`.
  3. **`MIRACL`** *(TACL'23 · Apache-2.0)* — **Có gì:** Ad-hoc retrieval trên Wikipedia kèm `qrels` người gán nhãn · **Ngôn ngữ:** 18 langs (**KHÔNG có `vi`**) · **Hạn chế:** Truy vấn & tài liệu cùng ngôn ngữ · **Dùng làm gì:** Tham chiếu đánh giá chất lượng retriever/reranker đa ngữ *(có thể dùng nếu mở nhánh fine-tune nhẹ)*.
  4. **`NoMIRACL`** *(EMNLP'24 · Apache-2.0)* — **Có gì:** Mở rộng MIRACL gồm 2 tập: có đoạn liên quan vs. **không có đoạn liên quan** · **Ngôn ngữ:** 18 langs (**KHÔNG có `vi`**) · **Hạn chế:** Thiếu `vi` và nhãn xung đột · **Dùng làm gì:** Đo khả năng biết từ chối (*abstention*) khi kho du lịch thiếu dữ liệu.
- **Speaker Notes:**
  > *"Chuyển sang phần 3, em phân tích chi tiết các bộ dataset và benchmark công khai theo từng trụ cột thay vì chỉ liệt kê tên. Ở Trụ cột 1 ta có 4 bộ mạnh: BordIRLines nối cả 3 trụ cột nhưng phần tiếng Việt chỉ có 40 đoạn; MKQA rất đẹp vì có 26 ngôn ngữ song song bao gồm tiếng Việt để kiểm tra truy xuất xuyên ngữ và công bằng ngôn ngữ; còn MIRACL và NoMIRACL cực chuẩn để kiểm tra chất lượng xếp hạng và khả năng biết từ chối khi thiếu dữ liệu nhưng lại vắng tiếng Việt."*

### Slide 16 — Datasets & Benchmarks · Trụ cột 2 (Evidence Alignment & Faithfulness)
- **4 bộ công khai đã xác minh chi tiết:**
  1. **`MEMERAG`** *(ACL'25 · Eval-only)* — **Có gì:** **2.322 câu** trả lời RAG từ ngữ cảnh MIRACL, gán nhãn **người bản ngữ cấp câu** (`Supported` / `Not Supported` / `Challenging`) · **Ngôn ngữ:** 5 langs (`en, fr, de, es, hi`; **KHÔNG có `vi`/CJK**) · **Hạn chế:** Chỉ *within-language*, không được dùng để train · **Dùng làm gì:** Benchmark vàng kiểm định verifier đa ngữ trực tiếp.
  2. **`LLM-AggreFact` (`MiniCheck`)** *(EMNLP'24 · MIT/mở)* — **Có gì:** Tổng hợp **10 bộ kiểm chứng** (13K mẫu test cấp câu), nhãn nhị phân `Supported / Unsupported` · **Ngôn ngữ:** Chỉ **`en`** · **Hạn chế:** Không tách lớp `Contradiction`; đơn ngữ EN · **Dùng làm gì:** Hiệu chuẩn verifier cục bộ & chạy baseline `Translate-to-EN + MiniCheck`.
  3. **`RAGTruth`** *(ACL'24 · MIT)* — **Có gì:** ~**18.000 phản hồi RAG** (QA, Data-to-Text, News) gán nhãn ảo giác cấp **đoạn/span** (gồm *subtle/evident conflict*) · **Ngôn ngữ:** Chỉ **`en`** · **Hạn chế:** Chưa đa ngữ, không chuyên du lịch · **Dùng làm gì:** Tham khảo kiểm thử phát hiện ảo giác chi tiết cấp span trên tiếng Anh.
  4. **`ALCE`** *(EMNLP'23 · MIT)* — **Có gì:** ASQA, QAMPARI, ELI5 (sinh văn bản dài kèm trích dẫn `[1][2]`) · **Ngôn ngữ:** Chỉ **`en`** · **Hạn chế:** Verifier gốc `TRUE-11B` nặng · **Dùng làm gì:** Tái sử dụng **giao thức & định nghĩa `Citation Precision / Recall`**.
- **Speaker Notes:**
  > *"Ở Trụ cột 2, điểm sáng nhất là MEMERAG của ACL 2025 với 2.322 câu được người bản ngữ gán nhãn trực tiếp trên 5 ngôn ngữ — cực chuẩn để kiểm định bộ chấm trung thực đa ngữ. Tuy nhiên MEMERAG chưa có tiếng Việt và các ngôn ngữ Đông Á, còn 3 bộ còn lại là LLM-AggreFact, RAGTruth và ALCE đều chỉ có tiếng Anh. Dù vậy ta vẫn khai thác được nhãn span của RAGTruth, tập hiệu chuẩn của MiniCheck và công thức đo Citation Precision/Recall từ ALCE."*

### Slide 17 — Datasets & Benchmarks · Trụ cột 3 (Conflict) & Miền Du lịch/Di sản
- **5 bộ công khai đã xác minh chi tiết:**
  - *Conflict Detection:*
    1. **`WikiContradict`** *(NeurIPS'24 · MIT)* — **253 ca xung đột thực Wikipedia** (`64% Explicit`, `36% Implicit`) + tập đối chứng *conflict-free* · **Ngôn ngữ:** Chỉ **`en`** · **Dùng làm gì:** Benchmark chính kiểm thử phát hiện xung đột & **False Positive Rate**.
    2. **`FaithEval`** *(ICLR'25 · Apache-2.0)* — **~4.9K mẫu** chia 3 tập (`unanswerable`, `inconsistent`, `counterfactual`) · **Ngôn ngữ:** Chỉ **`en`** · **Dùng làm gì:** Kiểm chứng khả năng chống bám trí nhớ & đối chiếu trực tiếp với `FaithfulRAG`.
  - *Miền Văn hóa / Du lịch:*
    3. **`M4-RAG`** *(CVPR'26 · Mở)* — >80K VQA + ~530K bài Wikipedia tách đề mục · **Ngôn ngữ:** 42 langs (**thiếu `vi` và `de`**) · **Hạn chế:** Trắc nghiệm ngắn, thiếu nhãn citation/conflict.
    4. **`SynthTRIPs`** *(SIGIR'25 · Mở)* — 200 TP châu Âu từ `Wikivoyage` + 4.604 truy vấn · **Ngôn ngữ:** Chỉ **`en`** · **Hạn chế:** Gợi ý điểm đến, không phải thuyết minh.
    5. **`CulturalGround`** *(EMNLP'25 · Apache-2.0)* — Wikidata/Wikimedia Commons · **Ngôn ngữ:** 39 langs (**có `vi`**) · **Dùng làm gì:** Làm hạt giống thực thể di sản (*seed POIs*).
- **Chốt Khoảng trống Dữ liệu:** *Có sẵn public benchmark tốt cho **từng trụ cột riêng lẻ**, nhưng **CHƯA tồn tại bất kỳ dataset du lịch đa ngữ (6–8 tiếng có `vi`) nào tích hợp đủ cả 3 nhãn**.*
- **Speaker Notes:**
  > *"Ở Trụ cột 3 và miền du lịch, tình hình tương tự nhưng rõ khoảng trống hơn: WikiContradict và FaithEval rất chuẩn cho phát hiện xung đột nhưng đều chỉ có tiếng Anh; còn M4-RAG, SynthTRIPs và CulturalGround sát miền du lịch – di sản nhưng hoặc thiếu tiếng Việt hoặc không có nhãn trích dẫn và mâu thuẫn. Tóm lại qua toàn bộ 13 bộ khảo sát ở 3 trang vừa rồi, chưa có bất kỳ bộ công khai nào đủ cả 3 nhãn trong miền thuyết minh du lịch 6 đến 8 ngôn ngữ có tiếng Việt."*

### Slide 18 — Kiểm chứng Thực tế Kho Tri thức Du lịch Mở (`Wikipedia/Wikidata` vs. `Wikivoyage`)
- **Biểu đồ cột thực chứng (`chart_s18_wikimedia_12langs.png`):** Số lượng bài **Wikipedia (triệu bài)** vs. **Wikivoyage (nghìn bài)** trên **12 ngôn ngữ ứng viên** (`en, de, fr, es, ru, zh, ja, vi, id, ko, ar, th`).
- **3 Phát hiện Thực nghiệm (từ dữ liệu Wikimedia thực tế):**
  1. **KHÔNG thể xây kho đa ngữ chỉ bằng `Wikivoyage`:** Tiếng Nhật (`~1.830`), tiếng Indonesia (`~1.730`) và tiếng Việt (`~1.590`) quá thưa; đặc biệt **`ko`, `ar`, `th` = 0 bài** (chưa có phiên bản Wikivoyage độc lập!).
  2. **`Multilingual Wikipedia (CC BY-SA 4.0)` + `Wikidata QID (CC0 1.0)` là xương sống khả thi nhất:** Phủ mạnh `690K–7.28M` bài ở 11/12 ngôn ngữ (`th`: `170K`), và `Wikidata QID` nối chính xác cùng 1 địa danh xuyên ngôn ngữ (vd. Di sản UNESCO `P1435 = Q9259`).
  3. **Ghép `Wikivoyage` làm lớp bổ trợ phong cách:** Với các ngôn ngữ có sẵn (`en, de, fr, es, ru, zh, ja, vi`), việc chồng `Wikivoyage` lên `Wikipedia` tạo văn phong du lịch thực tế và **xung đột liên nguồn tự nhiên** (*Wikipedia vs. Wikivoyage*).
- **Speaker Notes:**
  > *"Vì thiếu bộ du lịch tích hợp sẵn, em kiểm chứng tiếp các kho tri thức mở hợp pháp để xem có nguồn nào đủ độ phủ hay không. Nhiều người nghĩ du lịch thì cứ lấy Wikivoyage, nhưng biểu đồ thực tế trên 12 ngôn ngữ chứng minh điều ngược lại: tiếng Việt chỉ có hơn 1.500 bài, tiếng Nhật hơn 1.800, còn tiếng Hàn, Ả Rập và Thái hoàn toàn bằng 0 chưa có bản riêng! Ngược lại, Wikipedia kết hợp mã thực thể Wikidata QID phủ từ 690 nghìn đến hơn 7 triệu bài mỗi ngôn ngữ (riêng tiếng Thái 170 nghìn) và ánh xạ chính xác cùng một địa danh xuyên ngôn ngữ. Do đó ta phải lấy Wikipedia+Wikidata làm xương sống, còn Wikivoyage làm lớp bổ trợ."*

### Slide 19 — Từ Dữ liệu Thực tế → Gợi ý 6–8 Ngôn ngữ & Bài toán Dữ liệu Đánh giá *(Xin Cô Định hướng)*
- **Ma trận độ phủ giao nhau (Public Benchmarks × Kho mở):**
  - *Cơ sở chọn:* Điểm giao của `MKQA` / `MIRACL` / `NoMIRACL` / `BordIRLines` / `MEMERAG` + `Wikipedia` + `Wikivoyage` + tính đa dạng hệ chữ viết.
- **2 Phương án Gợi ý (chưa chốt cứng — trình Cô xem xét):**
  - **Gợi ý 1 — 7 ngôn ngữ (`en, vi, zh, ja, ko, fr, de`):**
    - *Độ phủ:* **`7/7 MKQA`** · **`6/7 MIRACL/NoMIRACL`** · **`6/7 BordIRLines`** · **`3/7 MEMERAG`** · tất cả **≥690K bài Wikipedia**.
    - *Ý nghĩa:* **4 hệ chữ viết** (Latin, Hanzi, Kanji/Kana, Hangul); phản ánh đúng các thị trường khách quốc tế hàng đầu đến Việt Nam + `vi` dễ tự rà lỗi sâu.
    - *Đánh đổi:* `ko` chưa có Wikivoyage; ít đại diện nhóm tài nguyên thấp thực sự.
  - **Gợi ý 2 — 8 ngôn ngữ (`en, vi, zh, ja, fr, es, ar, th`):**
    - *Độ phủ:* **`8/8 MKQA & BordIRLines`** · **`7/8 MIRACL/NoMIRACL`** · **`3/8 MEMERAG`**.
    - *Ý nghĩa:* **6 hệ chữ viết** (thêm RTL `ar` và `th` không tách từ) — bài test học thuật khắc nghiệt hơn cho khoảng cách tài nguyên thấp.
    - *Đánh đổi:* `ar, th` thiếu Wikivoyage; Wikipedia `th` chỉ ~170K; rất khó tự kiểm chứng lỗi thủ công bằng tiếng Ả Rập/Thái.
- **Vấn đề Mở xin Cô Định hướng:** *Cách kết hợp đánh giá trên **Public Benchmarks sẵn có** (kiểm định từng trụ cột) với **một tập kiểm thử du lịch thu thập từ Wikipedia/Wikidata/Wikivoyage** nên giữ quy mô và quy trình gán nhãn thế nào cho vừa khách quan vừa kịp tiến độ 3–4 tháng?*
- **Speaker Notes:**
  > *"Từ toàn bộ kết quả khảo sát độ phủ dữ liệu ở 4 trang trước, em mới rút ra 2 gợi ý phạm vi ngôn ngữ để xin cô chốt chứ không tự chọn cảm tính. Gợi ý 1 gồm 7 ngôn ngữ Anh, Việt, Trung, Nhật, Hàn, Pháp, Đức có độ chồng lấp cao với các benchmark công khai, mọi ngôn ngữ đều có từ gần 700 nghìn bài Wikipedia trở lên, đa dạng 4 hệ chữ và khớp đúng thị trường khách du lịch Việt Nam. Gợi ý 2 thay Hàn, Đức bằng Tây Ban Nha, Ả Rập, Thái để kiểm thử sâu hơn với chữ RTL và không tách từ nhưng đánh đổi là dữ liệu mỏng hơn và khó rà lỗi thủ công. Đồng thời em xin ý kiến cô về cách xây tập kiểm thử miền du lịch bổ sung sao cho khách quan và vừa sức."*

---

## Phần 4 — Khoảng trống, Phác thảo Hướng Mô hình & Dự kiến (Slide 20–22 · *Dự kiến xin Cô góp ý*)

### Slide 20 — Ma trận Khoảng trống (Gap Matrix) từ 11 Bài & 4 Yêu cầu Thiết kế
- **Bảng đối chiếu `✓ / △ / ✗` của 11 bài cốt lõi + `Hướng đề xuất KLTN`** trên **5 tiêu chí:**
  1. *Đa ngữ (có `vi`)* · 2. *Cross-lingual IR* · 3. *Evidence Alignment* · 4. *Conflict Detection* · 5. *Tourism Narration*.
  - *Kết luận trực quan:* Chưa có bất kỳ công trình A\*/A nào phủ trọn cả 5 cột (chỉ `Hướng đề xuất KLTN` đặt mục tiêu tích hợp thống nhất).
- **4 Yêu cầu Thiết kế rút trực tiếp từ nhược điểm 11 bài:**
  1. **Giảm thiên lệch reranker** *(từ `LAURA` >70%, `BordIRLines` 1.64×–1.72×)*.
  2. **Căn chỉnh mệnh đề xuyên ngữ & khử hubness** *(từ `InfoGap` NLI thuần thua Random)*.
  3. **Phát hiện xung đột 2 tầng & kiểm soát báo động giả** *(từ `WikiContradict` FP >50%, `FaithfulRAG` Naive CoT -17.1đ)*.
  4. **Sinh gắn nguồn từ gốc & hậu kiểm đa ngữ trực tiếp** *(từ `Attribute First`, `MiniCheck` thiếu Contradiction, `STEMF` dịch EN -5.4%, `SynthTRIPs` trôi nguồn)*.
- **Speaker Notes:**
  > *"Bảng ma trận này gói gọn toàn bộ 11 bài báo trên 5 tiêu chí. Cô có thể thấy rất rõ: mỗi bài mạnh ở 1 đến 2 cột nhưng chưa có bài nào kết nối trọn vẹn cả 3 trụ cột vào miền thuyết minh du lịch đa ngữ có tiếng Việt. Từ đó em rút ra 4 yêu cầu thiết kế trực tiếp — mỗi yêu cầu đều xuất phát từ một nhược điểm định lượng cụ thể của các bài trước."*

### Slide 21 — Phác thảo Hướng Mô hình Đề xuất *(Mức khái niệm — Xin Cô góp ý)*
- **Sơ đồ khối vector 4 bước chạy ngang (mỗi khối ánh xạ rõ nguồn kế thừa):**
  1. **Trụ cột 1 — Cross-lingual Retrieval:** `BGE-M3` (Dense+Sparse trên corpus tách theo đề mục kiểu `M4-RAG`) → *Language-Balanced Reranking* (lấy cảm hứng Stage-1 `LAURA` & chế độ `rel_langs` `BordIRLines`).
  2. **Bước nối — Fact Decomposition & Alignment:** Tách mệnh đề nguyên tử → ghép cặp xuyên ngữ hiệu chỉnh hubness $D(e_i,f_j)=d(e_i,f_j)-\text{hubness}(f_j)$ (`InfoGap`).
  3. **Trụ cột 3 — Two-Stage Conflict Detection:** *Tầng 1:* Lọc ứng viên (mNLI đa ngữ + kiểm tra số/niên đại) → *Tầng 2:* Xác minh có cấu trúc kiểu `Self-Think` (`FaithfulRAG`) để chặn báo động giả >50% (`WikiContradict`).
  4. **Trụ cột 2 — Select–Verify–Narrate & Audit:** Sinh thuyết minh từng phần gắn `[doc_id]` + cảnh báo xung đột minh bạch (`Attribute First`) → Hậu kiểm đa ngữ trực tiếp theo rubric `STEMF/FineSurE` (không dịch qua EN).
- **3 Điểm Mở Kỹ thuật cần Xin ý kiến Cô:**
  1. *Mức độ huấn luyện:* Chốt trục chính là **pipeline mô-đun đối chứng đa backbone (API + open-weights 7B–8B trên Kaggle/Colab)** trước, hay đặt mục tiêu **fine-tune nhẹ 1 mô-đun** (reranker hoặc verifier) ngay trong Đề cương?
  2. *Chính sách trình bày xung đột:* Ưu tiên **cảnh báo minh bạch 2 phía** (giống `WikiContradict`) hay kết hợp chấm độ tin cậy nguồn?
  3. *Tích hợp ngữ liệu:* Cách phân vai `Wikipedia` (sự kiện nền) và `Wikivoyage` (thông tin trải nghiệm du lịch).
- **Speaker Notes:**
  > *"Dựa trên 4 yêu cầu thiết kế đó, em phác thảo kiến trúc tổng thể 4 bước nối liền 3 trụ cột ở mức khái niệm. Điểm cốt lõi là bước tách mệnh đề và căn chỉnh hiệu chỉnh hubness ở giữa đóng vai trò cầu nối dùng chung cho cả phát hiện xung đột lẫn gắn trích dẫn. Em để riêng 3 điểm mở kỹ thuật ở bên dưới để xin định hướng của cô trước khi chốt thành thiết kế chính thức trong Đề cương."*

### Slide 22 — Dự kiến Khung Đánh giá (Baselines, Metrics) & Hình dung Demo *(Xin Cô góp ý)*
- **Cột Trái (52%) — Baselines & Metrics dự kiến (rút từ 11 bài):**
  - *Baselines:* `B0` No-RAG · `B1` Monolingual (`qlang`) · `B2` Translate-Test (`tRAG`) · `B3` Standard Cross-lingual RAG (`BGE-M3` + vanilla rerank) · `B4` `Translate-to-EN + MiniCheck` · `B5` Direct Conflict Prompting + **Ablations** (bỏ lần lượt từng cải tiến).
  - *Metrics:*
    - **P1:** `Recall@k`, `nDCG@k`, `PEER`, `nr/cr`
    - **P2:** `Citation P/R/F1`, `Faithfulness BAcc`, `OpenLID`
    - **P3:** `Conflict P/R/Macro-F1`, **`FPR` trên cặp *conflict-free***, `Correct/PC/IC`
  - *Đa backbone dự kiến:* LLM API (Gemini/OpenRouter) + open-weights 7B–8B chạy trên **Kaggle/Colab**.
- **Cột Phải (48%) — Wireframe Giao diện Demo tối giản (Hạn ~03–04/2027):**
  - Thanh chọn: `POI / Địa điểm` + `Ngôn ngữ đích (6–8 langs)` + nút `So sánh: Baseline RAG vs. Đề xuất`.
  - Khung trái: Bản thuyết minh đa ngôn ngữ có **highlight `[doc]` tương tác**.
  - Khung phải: **Thẻ nguồn bằng chứng đa ngôn ngữ** (khi nhấn `[doc]`) + **Hộp cảnh báo xung đột** đặt song song 2 nguồn mâu thuẫn.
- **Speaker Notes:**
  > *"Về khung đánh giá dự kiến, em rút thẳng 6 baseline đối chứng cùng bộ độ đo khách quan từ chính 11 bài báo đã đọc, đặc biệt giữ chỉ số False Positive Rate trên ngữ cảnh không xung đột và chạy đối chứng trên cả API LLM lẫn mô hình mở 7B–8B trên Kaggle/Colab. Bên phải là hình dung tối giản cho bản Demo sau 3 đến 4 tháng: giao diện tập trung trực quan hóa đúng 3 trụ cột — nhấn vào trích dẫn sẽ sáng đoạn nguồn ở ngôn ngữ gốc, kèm khung cảnh báo song song các nguồn mâu thuẫn và nút so sánh với RAG thông thường."*

---

## Phần 5 — Lộ trình & Nội dung Xin Định hướng (Slide 23–24)

### Slide 23 — Lộ trình Dự kiến (12/2026 – 04/2027 · 20 giờ/tuần) & Rủi ro Cần Kiểm soát
- **Timeline 4 chặng (16 tuần):**
  - *Tuần 1 (20–22/12/2026):* Tiếp thu góp ý Slide lần 1 → Hoàn thiện & nộp **Đề cương chi tiết**.
  - *Tháng 01/2027 (Tuần 2–5):* Dựng Public Benchmarks (`BordIRLines`, `MKQA`, `MEMERAG`, `WikiContradict`), thu thập kho dữ liệu du lịch từ nguồn mở & chạy Baselines (`pilot → dev`).
  - *Tháng 02/2027 (Tuần 6–9):* Hoàn thiện 3 trụ cột, chạy thực nghiệm so sánh đa backbone, Ablation Study *(+ fine-tune nhẹ 1 mô-đun nếu cô khuyến nghị)*.
  - *Tháng 03–04/2027 (Tuần 10–16):* Error Analysis theo ngôn ngữ & loại xung đột, hoàn thiện & **nộp Demo**, viết báo cáo LaTeX/Overleaf.
- **3 Rủi ro Kỹ thuật & Hướng Phòng ngừa:**
  1. **Báo động giả xung đột (>50%):** Dùng tầng lọc 2 bước + kiểm thử bắt buộc trên tập *conflict-free*.
  2. **Thiên lệch LLM-as-a-Judge:** Hiệu chuẩn trên nhãn người (`MEMERAG`, `WikiContradict`) + kết hợp chỉ số khách quan & kiểm duyệt tay mẫu `vi/en`.
  3. **Kiểm soát chi phí API & thời gian:** Tách rõ `pilot/dev/test`, cache toàn bộ JSONL ngay từ đầu để tái tính metric không tốn lại request.
- **Speaker Notes:**
  > *"Với cam kết 20 giờ mỗi tuần, em chia lộ trình 16 tuần thành 4 chặng rõ ràng từ Đề cương chi tiết cuối tháng 12 đến hạn Demo và báo cáo tháng 3–4/2027. Em cũng chủ động lường trước 3 rủi ro lớn nhất là báo động giả xung đột, thiên lệch LLM-Judge và kiểm soát chi phí/thời gian để xử lý sớm ngay từ khâu thiết kế."*

### Slide 24 — 5 Nội dung Xin Ý kiến & Định hướng của Cô Nguyễn Thị Hậu
1. **Phạm vi 6–8 ngôn ngữ:** Từ bảng khảo sát độ phủ dữ liệu, giữa *Gợi ý 1 (7 ngôn ngữ: `en, vi, zh, ja, ko, fr, de`)* và *Gợi ý 2 (8 ngôn ngữ thêm `ar, th`)*, cô khuyên em chọn hướng nào?
2. **Chiến lược Dữ liệu Đánh giá:** Tỷ trọng giữa *Public Benchmarks sẵn có* với *tập kiểm thử miền du lịch thu thập từ Wikipedia/Wikidata/Wikivoyage*, và mức độ đánh giá thủ công cô kỳ vọng?
3. **Hướng Mô hình Đề xuất:** Nên chốt Đề cương theo hướng *hoàn thiện vững pipeline mô-đun kết hợp đối chứng đa backbone* trước hay đặt *fine-tune nhẹ 1 mô-đun (reranker/verifier)* làm mục tiêu bắt buộc ngay?
4. **Biểu mẫu & Duyệt Đề cương Chi tiết:** Xin cô xác nhận biểu mẫu của Khoa/Bộ môn và mốc thời gian gửi bản nháp nhờ cô góp ý trước hạn nộp (~22/12).
5. **Lịch Báo cáo Tiến độ Hàng tuần:** Xin cô chốt khung giờ họp cố định hàng tuần để em chủ động chuẩn bị.
- **Speaker Notes:**
  > *"Cuối cùng, em có 5 câu hỏi ngắn mong được cô góp ý và định hướng ngay hôm nay để em hoàn thiện Đề cương chi tiết trong tuần tới và chốt lịch báo cáo tiến độ hàng tuần ạ. Em cảm ơn cô rất nhiều vì đã lắng nghe!"*
