# Báo cáo Khảo sát Tổng hợp & Đề xuất Định hướng — Khóa luận Tốt nghiệp

> **Đề tài:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*  
> *(Truy xuất tăng cường sinh xuyên ngôn ngữ đáng tin cậy cho bài toán thuyết minh du lịch đa ngôn ngữ)*  
> **3 trụ cột kỹ thuật:** `1. Cross-lingual Retrieval` · `2. Evidence Alignment` · `3. Conflict Detection`  
> **Sinh viên thực hiện:** Đỗ Trung Kiên (`23020085` · `K68-IT1`, Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN / VNU-UET)  
> **Giảng viên hướng dẫn:** TS. Nguyễn Thị Hậu (Chủ nhiệm Bộ môn Các Hệ thống Thông tin, VNU-UET)  
> **Ngày hoàn thiện báo cáo:** `23/12/2026` · **Quỹ thời gian:** 1 sinh viên, ~20 giờ/tuần, ~16 tuần (3–4 tháng)

> [!NOTE]
> **Mục đích và nguồn tổng hợp của tài liệu này:**  
> Tài liệu được xây dựng theo **khung báo cáo 4 trụ cột / 5 phần** (kèm chuẩn bị phản biện) và hợp nhất đầy đủ 3 nguồn dữ liệu đã kiểm chứng:
> - **Nguồn 1 — Kết quả đọc sâu toàn văn & kiểm chứng thực nghiệm trong repo:** 13 bài báo cốt lõi (`Q1` / `CORE A*` / `CORE A` / `COLM`), 5 bài survey nền tảng, thống kê thực tế độ phủ 12 ngôn ngữ trên Wikimedia và ca kiểm chứng trực tiếp di tích **Văn Miếu – Quốc Tử Giám (`Wikidata Q1202019`, ngày `20/12/2026`)** từ [`docs/survey_report_extended.md`](survey_report_extended.md) và [`report/references.bib`](../report/references.bib).
> - **Nguồn 2 — 4 truy vấn Elicit Research Agent (Pillar A, B, C, D):** Tổng hợp có trích dẫn từ Elicit về (A) 4 trường phái truy xuất xuyên ngôn ngữ (82 nguồn), (B) phát hiện mâu thuẫn & trung thực trong RAG giai đoạn 2024–2026 (130 nguồn ứng viên), (C) xung đột tri thức xuyên ngôn ngữ & khoảng trống nghiên cứu (130 nguồn, 66 nguồn lập chỉ mục so sánh), và (D) bản đồ 13 ứng dụng LLM có neo tri thức trong du lịch & di sản văn hóa từ file `Elicit - Grounded LLMs in Tourism and Cultural Heritage Dataset, Language, and Evaluation Map.csv`.
> - **Nguồn 3 — Nguyên tắc báo cáo trung thực:** Ưu tiên **liệt kê đầy đủ thông tin tìm hiểu được dạng danh sách rõ ràng**, hạn chế tự sáng tạo cơ chế mới chưa kiểm chứng, phân tách minh bạch tầng uy tín công bố, và kết thúc mỗi phần lớn bằng **(i) Phân tích hạn chế & khoảng trống** và **(ii) Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu**.

---

## Quy ước Trích dẫn & Phân tầng Uy tín Nguồn

- **Trích dẫn `[@key]`:** Dùng cho 37 tài liệu đã được kiểm chứng và lưu đầy đủ BibTeX tại [`report/references.bib`](../report/references.bib).
- **Trích dẫn trực tiếp `(Tác giả, Năm · Venue · DOI/URL)`:** Dùng cho các tài liệu mới bổ sung từ 4 truy vấn Elicit và bảng CSV chưa đưa vào `references.bib` (giữ nguyên tính minh bạch, không tự bịa khóa `[@key]`).
- **3 tầng uy tín công bố (đáp ứng yêu cầu Q1/Q2 hoặc CORE A/A\* của Cô):**
  - **`[Q1 / SJR cao]`**: Tạp chí đầu ngành (`ACM TOIS`, *Computational Linguistics*, `TACL`).
  - **`[CORE A* / A / COLM]`**: Hội nghị hàng đầu (`ACL`, `EMNLP`, `EACL`, `NAACL`, `SIGIR`, `NeurIPS`, `ICLR`, `KDD`, `CVPR`, `CIKM`, `COLM`).
  - **`[Tham khảo bổ trợ / Workshop / Domain Venue / Preprint]`**: Bài workshop ACL (`KnowLLM`, `ArabicNLP`), tạp chí/hội nghị chuyên ngành ứng dụng (`Cluster Computing`, `Applied Sciences`, `IJSWIS`, `IEEE RASSE/GCCE/ICSTW/ICAICTA`, `ROCLING`, `ICIC`, `CESSMUDS`) hoặc bản thảo `arXiv` chưa qua bình duyệt — **được đánh dấu rõ để không nhầm với chuẩn Q1/A\***.
- **3 đính chính metadata quan trọng so với đầu ra tự động của Elicit:**
  - `CrossRAG` (Ranaldi, Haddow & Birch): Elicit ghi năm `2025`, nhưng nơi đăng chính thức trên ACL Anthology là **Findings of EACL 2026** (`2026.findings-eacl.35`) [@ranaldi2026crossrag].
  - `BordIRLines` (Li et al.): Elicit ghi năm `2024` (bản preprint cũ), nhưng nơi đăng chính thức trên ACL Anthology là **Findings of ACL 2025** (`2025.findings-acl.219`) [@li2025bordirlines].
  - `Faux Polyglot` (Sharma, Murray & Xiao): Elicit ghi `NAACL 2024`, nhưng bản xuất bản chính thức trên ACL Anthology là **NAACL 2025** (bản preprint ra giữa 2024).

---

## Mục lục

- **Phần 1.** Bài toán, Động lực (Motivation) & Các Dạng Thất bại Đã Chứng minh
- **Phần 2.** Khảo sát Tài liệu Toàn diện theo 4 Trụ cột Elicit & Tổng hợp Khoảng trống Nghiên cứu
  - `2.1` Trụ cột A — Cross-Lingual Retrieval, Reranking & Alignment
  - `2.2` Trụ cột B — Conflict Detection, NLI Verification & Fine-Grained Attribution (2024–2026)
  - `2.3` Trụ cột C — Cross-Lingual Knowledge Conflicts & Xác minh Mệnh đề Xuyên Ngôn ngữ
  - `2.4` Trụ cột D — Ứng dụng RAG & LLM có Neo Tri thức trong Du lịch & Di sản Văn hóa (13 bài CSV + 4 nguồn CORE A\*)
  - `2.5` Tổng hợp 6 Khoảng trống Nghiên cứu Lớn, Hạn chế & Thắc mắc (Phần 2)
- **Phần 3.** Tổng hợp các Mẫu Kiến trúc Hiện có & Định hướng Pipeline Tham khảo
- **Phần 4.** Khảo sát Dữ liệu, Public Benchmarks & Chiến lược Tập 6–8 Ngôn ngữ
- **Phần 5.** Kế hoạch Đánh giá, Bộ Độ đo, Baselines & Lộ trình 16 Tuần
- **Phần 6.** Tổng hợp Câu hỏi Xin Ý kiến Cô Nguyễn Thị Hậu & Chuẩn bị Phản biện
- **Phụ lục.** Bảng Kiểm Minh bạch Uy tín & Đính chính Metadata các Nguồn Mới từ Elicit

---

## Phần 1. Bài toán, Động lực (Motivation) & Các Dạng Thất bại Đã Chứng minh

### 1.1. Bất đối xứng tri thức văn hóa – du lịch & ca kiểm chứng thực tế trên Wikimedia

- **Đặc thù của miền du lịch – di sản:** Du khách quốc tế thường đặt câu hỏi bằng **Ngôn ngữ $A$** (ví dụ: tiếng Anh, tiếng Nhật, tiếng Pháp), trong khi thông tin chính xác, sâu và giàu bản sắc địa phương lại nằm chủ yếu ở **Ngôn ngữ $B$** (ví dụ: tiếng Việt, tiếng Nhật, tiếng Trung).
- **Bằng chứng định lượng về bất đối xứng ngôn ngữ (`local heroes`):**
  - Nghiên cứu `InfoGap` [@samir2024infogap] (EMNLP 2024, **`CORE A*`**) chứng minh phiên bản Wikipedia ngôn ngữ bản địa chứa nhiều sự kiện đặc thù hơn bản tiếng Anh từ **+17% đến +26%**.
  - `M4-RAG` [@anugraha2026m4rag] (CVPR 2026, **`CORE A*`**) cho thấy với tác vụ văn hóa – đa ngôn ngữ, việc đổi ngôn ngữ *câu hỏi* chỉ giảm nhẹ `1–2%`, nhưng **đổi *ngữ cảnh bằng chứng* sang ngôn ngữ không phải tiếng Anh làm độ chính xác giảm tới `-32.4%`** (trên `Qwen2.5-VL 32B`).
- **Ví dụ thực tế đã truy xuất trực tiếp từ Wikimedia (`20/12/2026`) — Văn Miếu – Quốc Tử Giám (`Wikidata Q1202019`):**
  - **Chênh lệch dung lượng giữa các phiên bản ngôn ngữ:**
    - Bài Wikipedia tiếng Việt (`vi`, `rev 15/12/2026`): **58.2 KB** (`37.105` ký tự).
    - Bài Wikipedia tiếng Anh (`en`): **20.0 KB** (`12.695` ký tự — bản `vi` dài gấp **~2.9×**).
    - Bài Wikipedia tiếng Nhật (`ja`): **16.7 KB** (`3.989` ký tự — bản `vi` dài gấp **~9.3×** lượng ký tự).
    - *Hệ quả:* Nếu du khách Nhật chỉ dùng RAG đơn ngữ tiếng Nhật, hệ thống mất phần lớn thông tin lịch sử, kiến trúc và bia Tiến sĩ bản địa.
  - **Mâu thuẫn liên nguồn xuyên ngôn ngữ & dữ liệu lỗi thời:**
    - `en.wikivoyage.org/wiki/Hanoi` (`lastedit=2020-04-07`) mô tả: *"somewhat similar to the original Confucian Temple in Qufu"*, đồng thời ghi giờ mở cửa và giá vé **`08:00–18:00 · Adult 30,000 dong`** từ **tháng 04/2020**.
    - `vi.wikipedia.org` ngược lại khẳng định: *"điểm giống nhau chỉ là tên gọi mà thôi"*.
    - *Hệ quả:* Hệ thống thuyết minh phải căn chỉnh mệnh đề giữa hai nguồn, phát hiện mâu thuẫn và cảnh báo mốc thời gian cập nhật (`lastedit`) thay vì chọn bừa một phía.
  - **Mâu thuẫn nội tại ngay trong cùng một bài viết Wikipedia:**
    - Trong chính `vi.wikipedia.org` (`rev 15/12/2026`), mục *Khu Thái Học* ghi sự kiện phá hủy xảy ra *"Đầu năm **1947**..."*, còn mục *Đền Khải Thánh* lại ghi *"Năm **1946**..."* (lệch 1 năm cho cùng một biến cố).
    - Hiện tượng này hoàn toàn khớp với khảo sát quy mô lớn `CLAIRE / WikiCollide` [@semnani2025claire] (EMNLP 2025, **`CORE A*`**): ít nhất **3.3%** mệnh đề trên Wikipedia tiếng Anh tự mâu thuẫn nội tại.

### 1.2. Danh sách các dạng thất bại của RAG đơn giản & đa ngôn ngữ đã được chứng minh

- **Thất bại 1 — Bỏ sót bằng chứng ở RAG đơn ngữ (`monoRAG`):**
  - Chỉ truy xuất trong cùng ngôn ngữ với câu hỏi nên bỏ lỡ hoàn toàn tri thức bản địa (`vi`) hoặc nguồn quốc tế (`en`).
  - Trong `CrossRAG` [@ranaldi2026crossrag] (Findings EACL 2026, **`CORE A`**), truy xuất đa ngữ (`MultiRAG`) vượt `monoRAG` trung bình **+5.4% (`GPT-4o`) đến +7.1% (`Llama-3-8B`)** và tới **+8.4%** ở nhóm ngôn ngữ ít tài nguyên.
- **Thất bại 2 — Lỗi dịch thuật tên riêng & thuật ngữ văn hóa trong `tRAG` (dịch câu hỏi rồi tìm):**
  - Elicit Pillar A tổng hợp: dịch câu hỏi sang tiếng Anh phụ thuộc chất lượng máy dịch, tăng độ trễ/chi phí, dễ làm méo nghĩa, thuật ngữ và tên riêng địa danh.
  - Ví dụ thực tế từ Table 15 của `CrossRAG` [@ranaldi2026crossrag]: dịch nhầm *"Campanita del lugar"* của Mozart thành *"Tinkerbell of the Place"*, khiến retriever kéo về toàn tài liệu phim Disney.
  - Trên benchmark chính phủ Sinhala–Tamil (Balasubramaniyam & Madushanka, 2026 · `arXiv` `[Preprint]`), dịch câu hỏi thắng `monoRAG` nhưng vẫn thua embedding đa ngữ `BGE-M3` ở `Recall@15` (`92.4%/93.0%` so với **`96.2%/95.6%`**).
- **Thất bại 3 — Thiên vị ngôn ngữ ở cả bộ truy xuất (`retriever`) lẫn xếp hạng lại (`reranker`):**
  - `LAURA` [@wang2026laura] (ACL 2026 Main, **`CORE A*`**): `BGE-Reranker-V2-M3` dồn **>70%** vị trí top-5 vào tiếng Anh và ngôn ngữ truy vấn (trung bình trên 13 ngôn ngữ `MKQA`), khiến hiệu năng tụt **14.7–16.5 điểm** so với cận trên *Oracle*.
  - `BordIRLines` [@li2025bordirlines] (Findings ACL 2025, **`CORE A*`**): `BGE-M3` ưu tiên tài liệu cùng ngôn ngữ truy vấn gấp **1.64×**, còn `OpenAI text-embedding-3-large` ưu tiên tài liệu tiếng Anh gấp **1.72×** so với `BGE-M3`.
  - Nghiên cứu kho doanh nghiệp Ả Rập–Anh (Amiraz et al., 2025 · *ArabicNLP* `[Workshop]`, 8 trích dẫn): ghi nhận sụt giảm mạnh khi ngôn ngữ câu hỏi và tài liệu hỗ trợ khác nhau, với bước xếp hạng xuyên ngôn ngữ là điểm gãy chính.
  - `Investigating Language Preference of Multilingual RAG Systems` (Park & Lee, 2025 · *Findings of ACL 2025* **`CORE A*`**, 35 trích dẫn): retriever thiên về ngôn ngữ giàu tài nguyên và ngôn ngữ hỏi; generator lại thiên về ngôn ngữ hỏi và chữ viết Latin, dẫn đến câu trả lời thiếu nhất quán hoặc xung đột.
  - `Faux Polyglot` (Sharma, Murray & Xiao, 2025 · *NAACL 2025* **`CORE A*`**, 19 trích dẫn): LLM thiên về tài liệu cùng ngôn ngữ truy vấn và dồn sang ngôn ngữ giàu tài nguyên khi dữ liệu bản địa ít — tạo hiệu ứng "bong bóng thông tin" và **làm lẫn lộn giữa lỗi xử lý xung đột với lỗi thiên vị/thiếu độ phủ truy xuất**.
- **Thất bại 4 — Nút thắt suy luận xuyên ngôn ngữ & hiện tượng "trôi về tiếng Anh" (*English drift*):**
  - `XRAG` [@liu2025xrag] (Findings EMNLP 2025, **`CORE A*`**): khi đã truy xuất đa ngôn ngữ, khó khăn trung tâm không chỉ là sinh văn bản phi tiếng Anh mà là **suy luận trên bằng chứng trộn lẫn nhiều ngôn ngữ**.
  - `Retrieval-augmented generation in multilingual settings` (Chirkova et al., 2024 · *KnowLLM @ ACL 2024* `[Workshop]`, 67 trích dẫn): trên đánh giá 13 ngôn ngữ (`mRAG`), mô hình vẫn mắc lỗi đọc hiểu tài liệu, lỗi trôi chảy/chuyển mã (*code-switching*), và yêu cầu bộ đánh giá tính đến biến thể chính tả tên riêng.
  - `CrossRAG` [@ranaldi2026crossrag]: `MultiRAG` khi đưa tài liệu trộn ngôn ngữ vào LLM dễ bỏ sót ý hoặc trả lời sai ngôn ngữ đích (đo bằng `OpenLID`).
- **Thất bại 5 — Bất nhất tri thức thực tế xuyên ngôn ngữ ngay trong nội tại LLM:**
  - `Cross-Lingual Consistency of Factual Knowledge` (Qi, Fernández & Bisazza, 2023 · *EMNLP 2023 Main* **`CORE A*`**, 164 trích dẫn): đề xuất độ đo `RankC` và chứng minh **tăng kích thước mô hình giúp tăng độ chính xác nhưng không tự động cải thiện tính nhất quán xuyên ngôn ngữ**.
  - `Lost in Multilinguality` (Wang, Adel et al., 2025 · *ACL 2025 Main* **`CORE A*`**, 69 trích dẫn): bằng phân tích cơ chế (*mechanistic interpretability*), phát hiện LLM mã hóa sự kiện ở không gian khái niệm chung qua phần lớn các tầng ẩn, nhưng **bị gãy ở các tầng cuối khi chuyển đổi sang không gian đầu ra của ngôn ngữ đích**.
- **Thất bại 6 — Xung đột tri thức, tỷ lệ báo động giả cao & suy luận CoT thiếu ổn định:**
  - Theo phân loại của `Xu et al.` [@xu2024knowledgeconflicts] (EMNLP 2024, **`CORE A*`**), hệ thống đối mặt cả `Context–Memory Conflict` (nguồn mới/bản địa ngược trí nhớ tham số của LLM) lẫn `Inter-Context Conflict` (các nguồn mâu thuẫn nhau).
  - `WikiContradict` [@hou2024wikicontradict] (NeurIPS 2024 D&B, **`CORE A*`**): **hỏi thẳng LLM *"có mâu thuẫn không?"* gây báo động giả >50% trên các cặp hoàn toàn nhất quán** (`GPT-4`: **56%** lỗi, `Llama-3-70B`: **52%** lỗi); đồng thời với mâu thuẫn ẩn (*Implicit*), `Llama-3-70B` chỉ đạt **17.6%** (so với `60.0%` ở *Explicit*).
  - `Contradiction Detection in RAG Systems` (Gokul, Tenneti et al., 2025 · `arXiv:2504.00180` `[Preprint]`, 12 trích dẫn): bộ kiểm định LLM có xu hướng **bảo thủ (`Precision > Recall`)**, dễ bỏ sót mâu thuẫn thật; mâu thuẫn *tự mâu thuẫn trong 1 bài* và *mâu thuẫn có điều kiện* khó hơn nhiều so với mâu thuẫn cặp đôi; hiệu quả *Chain-of-Thought (CoT)* biến thiên thất thường giữa các kiến trúc LLM.
  - `FaithfulRAG` [@zhang2025faithfulrag] (ACL 2025 Main, **`CORE A*`**): thay suy luận có cấu trúc bằng **Naive CoT** làm tụt **`-17.1` điểm** (`81.9 → 64.8`), còn bỏ hoàn toàn `Self-Think` làm tụt **`-22.2` điểm**.
  - `MADAM-RAG / RAMDocs` [@wang2025ramdocs] (COLM 2025): khi tiêm thêm 1–3 tài liệu sai lệch hợp lý, cả prompt gộp lẫn `Astute RAG` đều sụt **`46%`**.
- **Thất bại 7 — Thiên kiến văn hóa & góc nhìn địa chính trị:**
  - `Pawar et al.` [@pawar2025culturalawareness] (*Computational Linguistics* 2025, **`Q1`**): tổng kết >300 nghiên cứu cho thấy LLM thiên mạnh về góc nhìn phương Tây (`WEIRD`).
  - `BordIRLines` [@li2025bordirlines]: ở ca *Quần đảo Trường Sa* (`vi` vs. `zhs`), ngay cả khi đưa **cùng 1 đoạn Wikipedia tiếng Anh trung lập**, `GPT-4o` vẫn diễn giải lệch góc nhìn theo ngôn ngữ đặt câu hỏi; đổi tài liệu (`swap_docs`) đảo dấu độ lệch `ΔCS` (`-9.0` Llama, `-4.5` GPT-4o).
- **Thất bại 8 — Nút thắt kiểm chứng độ trung thực & gắn nguồn cho đa ngôn ngữ:**
  - Phần lớn công cụ chuẩn (`ALCE` [@gao2023alce], `MiniCheck` [@tang2024minicheck], `RAGTruth` [@niu2024ragtruth], `Attribute First` [@slobodkin2024attributefirst]) mới dừng ở tiếng Anh.
  - `MiniCheck` [@tang2024minicheck] **chủ động gộp `Contradiction` và `Neutral` về nhãn `0` (Footnote 2)** nên không phân biệt được *"chưa có bằng chứng"* với *"mâu thuẫn trực tiếp"*.
  - `STEMF` [@alfano2026stemf] (Findings EACL 2026, **`CORE A`**): dịch câu trả lời sang tiếng Anh để dùng verifier tiếng Anh làm **giảm `1.5–5.4%` Balanced Accuracy ở 8/9 cấu hình `DE/ES/FR`**.
  - `InfoGap` [@samir2024infogap]: dùng NLI thuần (`cross-encoder/nli-roberta-base`) để tự ghép cặp câu xuyên ngôn ngữ chỉ đạt `0.27–0.52 F1` — **thua cả đoán ngẫu nhiên ở 3/4 chiều ngôn ngữ**.
  - Phân tích lỗi của `RAGHalu` (Zimmerman et al., 2024 · *EMNLP 2024 Industry Track* **`CORE A*`**): một câu tổng hợp chứa nhiều ý có thể đúng phần lớn nhưng sai/thiếu căn cứ ở đúng 1 chi tiết — nhãn nhị phân cấp câu thô sẽ che khuất lỗi này.

### 1.3. Ranh giới phạm vi so với 3 hướng của Cô Nguyễn Thị Hậu

- **Hướng 1 — *Cross-lingual Tourism RAG* (`ĐÃ CHỌN 07/12/2026`, trục chính 100%):** Hệ thống RAG **văn bản đa ngôn ngữ (6–8 ngôn ngữ)** nối liền 3 trụ cột *Cross-lingual Retrieval + Evidence Alignment + Conflict Detection*.
- **Hướng 2 — *Multimodal KG RAG* *(không mở rộng)*:** Kết hợp ảnh địa danh, VLM (`InternVL 14B`), đồ thị tri thức đa phương thức. Các bài đa phương thức (như `M4-RAG`, `Hemudu VQA`) chỉ đọc để học kỹ thuật tách đoạn văn bản hoặc nắm bối cảnh, không xây hệ thống xử lý ảnh.
- **Hướng 3 — *Agentic & Adaptive Tourism Narration* *(không mở rộng)*:** Hệ thống đa tác tử cá nhân hóa hồ sơ du khách, hội thoại thích ứng nhiều lượt. Chỉ tham khảo nguyên lý xử lý độc lập từng tài liệu/phản biện của `MADAM-RAG` [@wang2025ramdocs] và các ràng buộc thực tế ở bài đa tác tử du lịch.
- **Tham chiếu tiền lệ hướng dẫn của Cô tại UET:** Nhóm sinh viên K67 HTTT – UET do Cô hướng dẫn vừa công bố bài **`GRACE`** *(Phan et al., SoICT 2025, Springer, DOI `10.1007/978-981-92-2587-3_30`)* — thiết kế RAG nhiều chặng **không fine-tune LLM nặng (*training-free*)**, truy xuất lai 3 nhánh, đánh giá trên public benchmarks chuẩn (`ReDial`, `INSPIRED`) bằng `Recall@k` và chứng minh đóng góp bằng *Ablation Study*. Đây là tham chiếu thực tế tốt cho phong cách triển khai KLTN cá nhân trong 16 tuần.

### 1.4. Phân tích hạn chế & Thắc mắc cần xin ý kiến Cô (Phần 1)

- **Phân tích hạn chế của phần đặt vấn đề hiện tại:**
  - Ví dụ thực tế (`Văn Miếu Q1202019`) hiện mới khảo sát định tính **1 địa danh Việt Nam** trên 3 ngôn ngữ (`vi, en, ja`); chưa có thống kê tần suất mâu thuẫn tự nhiên trên mẫu lớn hơn (ví dụ 50–100 địa danh).
  - Các bằng chứng định lượng về thất bại (`LAURA`, `WikiContradict`, `M4-RAG`) đến từ các bài toán và ngôn ngữ khác nhau (MKQA, Wikipedia `en`, VQA văn hóa) — **chưa có số đo trực tiếp trên văn bản thuyết minh du lịch đa ngôn ngữ có tiếng Việt**.
  - Lưu ý từ Elicit Pillar C: khẳng định *"hồ sơ di sản văn hóa đặc biệt bị bỏ ngỏ"* hiện là suy luận hợp lý từ bức tranh tài liệu, chưa được kiểm chứng trực tiếp bằng benchmark RAG chuyên biệt.
- **Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu:**
  - Khi trình bày Đề cương và mở đầu khóa luận, Cô có muốn em khảo sát nhanh thêm **10–20 địa danh thực tế** trên Wikipedia/Wikivoyage (trước khi chạy thực nghiệm lớn) để minh họa tỷ lệ bất đối xứng & mâu thuẫn tự nhiên có số liệu hơn không?
  - Cô xác nhận giúp em giữ chặt phạm vi **văn bản thuần (text-only)** ở Hướng 1, không tích hợp ảnh hay cá nhân hóa hồ sơ du khách để đảm bảo độ sâu và tính khả thi trong 16 tuần?

---

## Phần 2. Khảo sát Tài liệu Toàn diện theo 4 Trụ cột Elicit & Tổng hợp Khoảng trống Nghiên cứu

### 2.1. Trụ cột A — Cross-Lingual Retrieval, Reranking & Alignment

#### (a) So sánh 4 trường phái (paradigms) truy xuất xuyên ngôn ngữ *(từ Elicit Pillar A, 82 nguồn)*

- **Trường phái 1 — Dịch câu hỏi rồi truy xuất (`tRAG` / Translate query → retrieve, thường sang `en`):**
  - *Bức tranh benchmark:* Trên bộ chính phủ Sinhala–Tamil có người kiểm chứng (Balasubramaniyam & Madushanka, 2026 · `arXiv` `[Preprint]`), dịch câu hỏi thắng vượt trội truy xuất đơn ngữ nhưng vẫn thua `BGE-M3` ở `Recall@15` (`92.4%/93.0%` vs. `96.2%/95.6%`).
  - *Ưu điểm:* Thực tế khi bằng chứng uy tín tập trung ở một ngôn ngữ giàu tài nguyên; tận dụng được chỉ mục và mô hình đơn ngữ mạnh.
  - *Hạn chế:* Dịch sai nghĩa, thuật ngữ và tên riêng; phụ thuộc chất lượng dịch máy; tốn thêm độ trễ/chi phí mỗi truy vấn; độ phủ bị giới hạn trong ngôn ngữ đích.
- **Trường phái 2 — Truy xuất dày đặc đa ngôn ngữ dùng chung không gian vector (`Shared multilingual dense` / `MultiRAG`):**
  - *Bức tranh benchmark:* Thường là baseline mạnh và dễ mở rộng (`BGE-M3` thắng dịch câu hỏi trên Sinhala–Tamil), nhưng trên kho doanh nghiệp Ả Rập–Anh (Amiraz et al., 2025 · *ArabicNLP* `[Workshop]`), hiệu năng giảm mạnh khi ngôn ngữ hỏi và tài liệu khác nhau do lỗi xếp hạng xuyên ngôn ngữ.
  - *Ưu điểm:* Không cần dịch từng truy vấn; tìm xuyên ngôn ngữ trực tiếp và nâng độ phủ nguồn bản địa.
  - *Hạn chế:* Độ căn chỉnh embedding không đều giữa các ngôn ngữ, miền dữ liệu và mức tài nguyên; tài liệu đa ngôn ngữ trả về khó để LLM tự đối chiếu/tổng hợp.
- **Trường phái 3 — Truy xuất đa ngôn ngữ rồi dịch bằng chứng về ngôn ngữ trung gian (`CrossRAG` / Retrieve → translate evidence to pivot `en`):**
  - *Bức tranh benchmark:* Trong `CrossRAG` [@ranaldi2026crossrag] (Findings EACL 2026, **`CORE A`**), vượt cả `monoRAG`, `tRAG` và `MultiRAG` ở cả nhóm ngôn ngữ giàu lẫn ít tài nguyên (`+2.2` đến `+5.0` điểm trên 3 bộ `MKQA / MLQA / XOR-TyDi QA`; thậm chí dịch sang `en` thắng dịch sang ngôn ngữ gần loại hình ở **10/11 ngôn ngữ** — Table 20).
  - *Ưu điểm:* Giữ được độ phủ nguồn đa ngôn ngữ ở bước tìm kiếm, đồng thời đưa ngữ cảnh đồng nhất tiếng Anh cho LLM dễ suy luận hơn.
  - *Hạn chế:* Tốn thêm chi phí/độ trễ dịch tài liệu (dịch bằng `GPT-4o` tốt hơn Google Translate rõ rệt); có thể mất sắc thái văn hóa và tên riêng khi dịch dài. *Lưu ý từ Elicit:* chưa có bảng effect-size chung quy chuẩn trên mọi dataset nên không được suy rộng thành xếp hạng phổ quát.
- **Trường phái 4 — Truy xuất hỗn hợp / cân bằng theo ngôn ngữ (`Mixed / Balanced retrieval`):**
  - *Bức tranh benchmark:* Trong kho Ả Rập–Anh (Amiraz et al., 2025), ép buộc truy xuất từ cả hai ngôn ngữ cải thiện rõ hiệu năng xuyên ngôn ngữ. Trong `BordIRLines` [@li2025bordirlines], chế độ đa nguồn `rel_langs` tăng độ nhất quán câu trả lời (`Command-R +17.2 Consistency CS`) và giảm thiên kiến địa chính trị so với đơn ngữ.
  - *Ưu điểm:* Mở rộng độ phủ bằng chứng; giảm thiên vị ngôn ngữ thống trị và góc nhìn đơn lẻ.
  - *Hạn chế:* Bằng chứng đa dạng hơn kéo theo **nhiều mâu thuẫn hơn** và đòi hỏi năng lực suy luận xuyên ngôn ngữ cao hơn (`XRAG` [@liu2025xrag]).

#### (b) Danh sách các mô hình, phương pháp & benchmark cốt lõi đã kiểm chứng (Trụ cột A)

- **`BGE-M3` (`M3-Embedding`)** [@chen2024bgem3] *(Findings ACL 2024 **`CORE A*`**; Code: `github.com/FlagOpen/FlagEmbedding`, Model: `BAAI/bge-m3`)*:
  - Kiến trúc `XLM-RoBERTa-Large` (568M tham số), mở rộng tối đa **8.192 token** qua tiền huấn luyện `RetroMAE` trên 1.2 tỷ cặp văn bản (194 ngôn ngữ, 2.655 cặp xuyên ngữ).
  - Xuất đồng thời 3 loại biểu diễn trong 1 lượt forward: **Dense (`[CLS]`) + Sparse (lexical) + Multi-Vector (`ColBERT MaxSim`)**, huấn luyện bằng tự chưng cất **`SKD`** (bỏ `SKD` làm `Sparse` tụt **`-17.2` điểm**: `53.9 → 36.7`).
  - Số liệu chuẩn: `MIRACL nDCG@10` = **`71.5`** (`M3-All`) / `70.4` (`Dense+Sparse`) vs. `OpenAI-3 54.9`, `BM25 31.9`; `MKQA Recall@100` = **`75.5` (riêng `vi`: `76.9` vs. `OpenAI-3 71.1`)**; `MLDR nDCG@10` = **`65.0`** vs. `mE5-large 34.2`.
  - Hạn chế: nhánh `Sparse` yếu khi khác hệ chữ viết (`MKQA 45.3`); chỉ mục `Multi-vector` tốn bộ nhớ lưu trữ.
- **`mGTE`** [@zhang2024mgte] *(EMNLP 2024 Industry **`CORE A*`**)*:
  - Mô hình biểu diễn & reranker đa ngôn ngữ ngữ cảnh dài; lựa chọn đối chứng tham chiếu cho `BGE-M3` và `BGE-Reranker-V2-M3`.
- **`LAURA`** [@wang2026laura] *(ACL 2026 Main **`CORE A*`**; **lưu ý: PDF chính chưa kèm URL repo code riêng**)*:
  - Chẩn đoán thiên vị reranker bằng *Oracle Evidence Estimation* (chia top-50 theo ngôn ngữ, rerank riêng từng nhóm) → chứng minh reranker mặc định kém Oracle **14.7–16.5 điểm** (`Llama-8B`: BGE `48.9` vs. Oracle `63.6`; `Qwen2.5-7B`: BGE `46.7` vs. Oracle `61.3`).
  - Phương pháp 2 giai đoạn: **(1) Language-Debiased Subset Selection** (giữ top-5 mỗi ngôn ngữ) + **(2) Utility Scoring** bằng 4 LLM (`θ = 0.8`, 17.360 truy vấn train) để tinh chỉnh listwise softmax CE trên `BGE-Reranker-V2-M3` / `Qwen3-Reranker-0.6B`.
  - Đề xuất độ đo công bằng **`PEER`** (kiểm định Kruskal–Wallis): `NDCG@5` tăng `0.4666 → 0.5531`, `PEER` tăng `0.5941 → 0.6627`, `JS divergence` với Oracle giảm hơn nửa (**`0.203 → 0.090`**), Pearson với chất lượng sinh tăng `+25%` (BGE) đến `+108%` (Qwen3).
  - Hạn chế: xây dữ liệu bằng 4 LLM tốn tài nguyên; mới dùng 3-gram recall cho câu hỏi ngắn và **chưa hỗ trợ tiếng Việt**.
- **`CrossRAG & MultiRAG`** [@ranaldi2026crossrag] *(Findings EACL 2026 **`CORE A`**; **lưu ý: PDF chính chưa kèm URL repo code chính thức**)*:
  - So sánh hệ thống `no-RAG`, `monoRAG`, `tRAG`, `MultiRAG`, `CrossRAG` và *Translation-following (TF)* trên `MKQA` (12 langs), `MLQA` (7 langs, **có `vi`**) và `XOR-TyDi QA` (8 langs) với `GPT-4o`, `Command-R-35B`, `Llama-3-8B-Inst`.
  - Table 14 (`character 3-gram recall` trên `GPT-4o` `MKQA / MLQA / XOR-TyDi`): `monoRAG 49.5 / 50.4 / 39.7` → `tRAG 50.2 / 50.4 / 38.6` → `MultiRAG 55.7 / 55.9 / 42.1` → **`CrossRAG 58.0 / 58.6 / 44.7`**.
  - `Δ = CrossRAG − MultiRAG`: `GPT-4o +3.5`, `Command-R +2.2`, `Llama-3-8B +2.9` (ngôn ngữ ít tài nguyên hưởng lợi lớn hơn: `+3.7` đến `+5.0`).
  - Table 13 (`vi` trên `MLQA`): bộ truy xuất `Cohere` lấy `32.2% EN`, `55.4% VI`, `12.4%` ngôn ngữ khác.
- **`BordIRLines`** [@li2025bordirlines] *(Findings ACL 2025 **`CORE A*`**; Code: `github.com/manestay/bordIRlines`, HF: `borderlines/bordirlines`, MIT)*:
  - 5 chế độ IR (`no_ir`, `qlang`, `en_only`, `qlang+en`, `rel_langs`, cộng `swap_docs`); đo `KB CS`, `Consistency CS`, `ΔCS`, tỷ lệ vào ngữ cảnh `nr` và tỷ lệ trích dẫn `cr`.
  - 720 câu hỏi, 251 lãnh thổ, 7.436 đoạn Wikipedia, 49 ngôn ngữ (**có `vi` nhưng rất nhỏ: 3 thực thể / 7 bài / 40 đoạn / 58 cặp; không có `de`**).
  - Hỏi bằng `en` ở `rel_langs` đạt `nr = 93.9%`, `cr = 94.8%`; ngôn ngữ ít tài nguyên có `cr` dao động cực rộng `0–100%`.
- **`XRAG`** [@liu2025xrag] *(Findings EMNLP 2025 **`CORE A*`**; Code: `github.com/amazon-science/XRAG`)*:
  - Benchmark thời sự & Wikipedia 2024 trên 5 ngôn ngữ (`en, ar, zh, de, es`; **không có `vi`**); tách riêng lỗi truy xuất với lỗi sinh/suy luận đa ngôn ngữ và *English drift*.
- **`DKM-RAG` (Park & Lee, 2025 · *Findings of ACL 2025* **`CORE A*`**, 35 trích dẫn)**:
  - Điều tra thiên vị ngôn ngữ ở cả retriever lẫn generator trong `mRAG`; đề xuất kết hợp các đoạn đa ngôn ngữ đã dịch với tri thức bổ sung từ mô hình (*Dual Knowledge Multilingual RAG*).
- **Các bài bổ trợ Elicit Pillar A (chủ yếu Workshop / arXiv):**
  - `Retrieval-augmented generation in multilingual settings` (Chirkova et al., 2024 · *KnowLLM @ ACL 2024* `[Workshop]`, 67 trích dẫn): hướng dẫn cấu hình `mRAG` trên 13 ngôn ngữ, lưu ý lỗi chính tả tên riêng và thiết kế prompt riêng từng tác vụ.
  - `The Cross-Lingual Cost` (Amiraz et al., 2025 · *ArabicNLP 2025* `[Workshop]`, 8 trích dẫn): minh chứng suy giảm nghiêm trọng khi truy vấn–tài liệu khác ngôn ngữ trên dữ liệu miền chuyên biệt Ả Rập–Anh.
  - `Query Translation vs. Cross-Lingual Embeddings` (Balasubramaniyam & Madushanka, 2026 · `arXiv` `[Preprint]`): minh chứng `BGE-M3` vượt dịch câu hỏi trên Sinhala–Tamil (`Recall@15`: `96.2%/95.6%` vs `92.4%/93.0%`).
- **Bộ ba benchmark truy xuất chuẩn toàn cầu:**
  - `MKQA` [@longpre2021mkqa] (`TACL 2021` **`Q1`**, 26 ngôn ngữ, **có `vi`**).
  - `MIRACL` [@zhang2023miracl] (`TACL 2023` **`Q1`**, 18 ngôn ngữ, **không có `vi`**).
  - `NoMIRACL` [@thakur2024nomiracl] (Findings EMNLP 2024 **`CORE A*`**, 18 ngôn ngữ, **không có `vi`**, đo khả năng từ chối khi thiếu bằng chứng).

### 2.2. Trụ cột B — Conflict Detection, NLI Verification & Fine-Grained Attribution (2024–2026)

#### (a) Hệ phân loại (Taxonomy) chuẩn rút ra từ Elicit Pillar B & các bài Survey Q1/A\*

- **3 nhóm xung đột tri thức** [@xu2024knowledgeconflicts] *(EMNLP 2024 **`CORE A*`**)* & Elicit Pillar B:
  - **`Context–Context` (`Inter-Context`):** Các đoạn tài liệu truy xuất mâu thuẫn trực tiếp với nhau. Gồm 3 dạng con (Gokul et al., 2025 · `arXiv:2504.00180`): *(i) Explicit pairwise* (2 đoạn trái ngược rõ), *(ii) Self-contradictory* (tự mâu thuẫn trong 1 bài — như `1946` vs. `1947` ở Văn Miếu), và *(iii) Conditional contradiction* (2 câu tương thích nếu xét riêng nhưng mâu thuẫn khi ghép thêm mệnh đề thứ 3).
  - **`Context–Memory`:** Tài liệu truy xuất mâu thuẫn với tri thức tham số LLM đã học sẵn (dẫn đến hành vi *stubborn sloth* — cố giữ trí nhớ cũ — hoặc *chameleon* — dễ bị nhiễu bẻ lái).
  - **`Intra-Memory`:** LLM tự mâu thuẫn chính kiến thức nội tại khi đổi cách hỏi hoặc đổi ngôn ngữ.
- **Phân biệt rõ bản chất của "sai khác" & "ảo giác"** [@huang2025hallucinationsurvey] *(ACM TOIS 2025 **`Q1`**)* & Elicit Pillar B:
  - *Factuality hallucination* (sai sự thật thế giới thực) ≠ *Faithfulness hallucination* (lệch khỏi tài liệu nguồn đã đưa).
  - *False / Contradictory* (trái ngược nguồn) ≠ *Unsupported / Neutral* (chưa có nguồn entail) ≠ *Unfaithful* (có trích dẫn đoạn liên quan nhưng đoạn đó thực sự không chống lưng cho mệnh đề).
  - *Xung đột thật* ≠ *Cập nhật thời gian* (giá vé `2020` vs `2026`) ≠ *Khác phạm vi/định nghĩa* ≠ *Nhầm thực thể trùng tên* (như ví dụ *Michael Jordan* trong `RAMDocs` [@wang2025ramdocs]).
- **Phân biệt 2 khái niệm trích dẫn (Elicit Pillar B):**
  - *Citation correctness* (nguồn được dẫn có entail mệnh đề hay không).
  - *Citation faithfulness* (nguồn được dẫn có **thực sự ảnh hưởng** đến câu trả lời lúc sinh, hay chỉ được dán vào sau *post-hoc* để hợp thức hóa kiến thức tham số).
- **Nguyên tắc vàng lặp lại xuyên suốt 2024–2026 (Elicit Pillar B):**
  - **Tách bạch 3 khâu:** *(1) phát hiện xung đột (`conflict detection`)* · *(2) phân xử độ tin cậy nguồn (`conflict adjudication`)* · *(3) kiểm chứng độ trung thực câu trả lời (`answer faithfulness`)*. NLI rất hữu ích để gắn cờ quan hệ ngữ nghĩa (*entail/contradict/neutral*), **nhưng không thể tự làm trọng tài sự thật** quyết định nguồn nào uy tín hơn.

#### (b) Danh sách công trình về Attribution, Faithfulness & Verifier nhẹ

- **`ALCE`** [@gao2023alce] *(EMNLP 2023 Main **`CORE A*`**; `github.com/princeton-nlp/ALCE`)*: chuẩn hóa sinh trích dẫn `[1][2]` và định nghĩa cặp độ đo **`Citation Recall` / `Citation Precision`** qua `AutoAIS` (`TRUE` T5-11B) trên `ASQA, QAMPARI, ELI5` (`en`).
- **`Self-RAG`** [@asai2024selfrag] *(ICLR 2024 Oral **`CORE A*`**; `github.com/AkariAsai/self-rag`)*: huấn luyện LLM sinh *reflection tokens* (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) — nền tảng lý thuyết nhưng cần SFT white-box (`en`), khó áp dụng thẳng lên API LLM đa ngữ.
- **`FActScore`** [@min2023factscore] & **`Multilingual FActScore`** [@kim2024multilingualfactscore] *(EMNLP 2023 & 2024 Main **`CORE A*`**)*: tách văn bản dài thành mệnh đề nguyên tử (*atomic facts*) để chấm tỷ lệ được hỗ trợ; bản 2024 mở rộng sang đa ngôn ngữ (**có `vi`**).
- **`Attribute First, then Generate`** [@slobodkin2024attributefirst] *(ACL 2024 Main **`CORE A*`**; `github.com/lovodkin93/attribute-first-then-generate`)*:
  - Quy trình 3 bước: *Content Selection* (chọn verbatim spans ngắn) → *Sentence-level Planning* → *Sentence-by-Sentence Generation* ($p(s_{i+1} \mid s_{1:i}, C_{i+1})$).
  - Trên `LFQA`, độ dài đoạn trích dẫn ngắn hơn **~45 lần** so với `ALCE` (`48.2` vs. `2.153,3` token), câu không nguồn giảm `26.9% → 0.0%`, `AutoAIS` tăng `49.8% → 89.3%`, **thời gian người kiểm chứng giảm `41%` (LFQA: `59s → 35s`) đến `53%` (MDS: `47s → 22s`)**.
  - Hạn chế: nhiều bước gọi, có thể lan truyền lỗi từ bước chọn span; mới kiểm thử trên tiếng Anh.
- **`MiniCheck`** [@tang2024minicheck] *(EMNLP 2024 Main **`CORE A*`**; `github.com/Liyan06/MiniCheck`, HF `lytang/LLM-AggreFact`)*:
  - Tạo dữ liệu tương phản tổng hợp `C2D` (7.076) + `D2C` (7.319) + `21K ANLI` = 35K mẫu để huấn luyện bộ chấm gọn nhẹ `MiniCheck-DBTA (355M)` và `MiniCheck-FT5 (770M)`.
  - Đạt **`74.7% BAcc`** (ngưỡng cố định `t = 0.5`, chi phí ~`\$0.24`) trên 13K mẫu test `LLM-AGGREFACT`, bám sát `GPT-4` (`75.3%`, ~`\$107`) — **rẻ hơn >400 lần**.
  - Hạn chế quan trọng: chỉ tiếng Anh, không sinh giải thích, **Footnote 2 gộp `Contradiction` & `Neutral` về `0`**.
- **`Provenance`** *(Sankararaman, Yasin et al., 2024 · **EMNLP 2024 Industry Track** **`CORE A*`**, `arXiv:2411.01022`, 17 trích dẫn)*:
  - Bộ kiểm tra sự thật gọn nhẹ dùng NLI cross-encoder mã nguồn mở: lọc ngữ cảnh theo độ liên quan truy vấn → chấm từng cặp *(mệnh đề câu trả lời, nguồn)* → tổng hợp điểm theo trọng số độ liên quan nguồn thành điểm factuality đặt ngưỡng được.
  - Ưu điểm: độ trễ/chi phí thấp, đưa **câu truy vấn** vào ngữ cảnh kiểm chứng và truy vết ngược được đoạn nguồn gây ảo giác.
- **`RAGHalu` — *Two-tiered Encoder-based Hallucination Detection*** *(Zimmerman, Tredup et al., 2024 · **EMNLP 2024 Industry Track** **`CORE A*`**, `2024.emnlp-industry.2`, 7 trích dẫn)*:
  - Bộ phát hiện 2 tầng nhẹ cho môi trường thực tế: *(Tầng 1)* tách mệnh đề **có thể kiểm chứng** (*verifiable*) khỏi hội thoại xã giao/phi sự thật → *(Tầng 2)* phân loại `Supported / Unsupported` so với KB.
  - Tránh nhầm lẫn giữa *"unsupported"* và *"no information"* thường gặp ở mô hình 3 nhãn đơn lẻ; phát hiện lỗi câu ghép (*compound sentence*) đúng phần lớn ý nhưng lọt 1 chi tiết sai. Lưu ý: cải thiện mạnh sau khi train miền chăm sóc khách hàng, cần kiểm định lại khi chuyển miền.
- **`STEMF`** [@alfano2026stemf] *(Findings EACL 2026 **`CORE A`**; `github.com/amazon-science/multilingual-faithfulness`)*:
  - Vòng lặp tự huấn luyện verifier đa ngôn ngữ trên `WikiLingua` (3–5 vòng): **Indirect Corruption** (làm sai tài liệu gốc rồi tóm tắt) vượt Direct Corruption; **LoRA chỉ 50% tầng giữa** bảo toàn năng lực đa ngữ; prompt JSON chấm **9 loại lỗi `FineSurE`**.
  - Kết quả: `gemma-2-9b + STEMF` (**`78.5% BAcc`**) và `Qwen2.5-7B + STEMF` (**`77.4%`**) vượt `Bespoke-MiniCheck-7B` (`76.1%`), tiệm cận `Qwen2.5-72B` (`80.0%`).
  - **Phát hiện then chốt (Table 4):** dịch câu trả lời sang `en` trước khi chấm làm **giảm `1.5–5.4%` BAcc ở 8/9 cấu hình `DE/ES/FR`** (chỉ có lợi cho `hi` yếu). Chưa hỗ trợ `vi`, CJK hoặc cặp nguồn–đáp khác ngôn ngữ.
- **Các bộ dữ liệu & khảo sát nền tảng Trụ cột B:**
  - `MEMERAG` [@cruzblandon2025memerag] (ACL 2025 Main **`CORE A*`**): 2.322 câu RAG nhãn người (`en, fr, de, es, hi`; chưa có `vi`).
  - `RAGTruth` [@niu2024ragtruth] (ACL 2024 Main **`CORE A*`**): ~18K phản hồi RAG `en` gán span ảo giác.
  - `AttrScore` [@yue2023attrscore] (Findings EMNLP 2023 **`CORE A*`**): sơ đồ **3 nhãn chuẩn** (`Attributable / Extrapolatory / Contradictory`).
  - `Mu-SHROOM` [@vazquez2025mushroom] (SemEval-2025): shared-task ảo giác đa ngôn ngữ.
  - `Schreieder et al.` [@schreieder2026attributecitequote] (ACL 2026 Main **`CORE A*`**, `github.com/faerber-lab/AttributeCiteQuote`): tổng quan PRISMA 134 bài & 300 độ đo attribution/citation.
  - `Huang et al.` [@huang2025hallucinationsurvey] (*ACM TOIS* 2025 **`Q1`**) & `Fan et al.` [@fan2024ragsurvey] (*ACM KDD* 2024 **`CORE A*`**).

#### (c) Danh sách công trình về Phát hiện & Xử lý Xung đột Tri thức (Conflict Detection & Resolution)

- **`WikiContradict`** [@hou2024wikicontradict] *(NeurIPS 2024 D&B **`CORE A*`**; HF: `ibm-research/Wikipedia_contradict_benchmark`, MIT)*:
  - 253 ca mâu thuẫn thật từ thẻ bảo trì Wikipedia (`64% Explicit`, `36% Implicit`) + 1.200 mẫu HumanEval (`en`) + **cặp đã sửa sạch hết mâu thuẫn** để đo `FPR`.
  - Prompt chuẩn đạt `6.3%` (`GPT-4`) / `10.4%` (`Llama-3-70B`); thêm chỉ dẫn rõ kéo `Llama-3-70B` lên `43.8%` (`60.0% Explicit` nhưng chỉ **`17.6% Implicit`**); **báo động giả `56%` (`GPT-4`) và `52%` (`Llama-3-70B`)** trên cặp nhất quán.
- **`Contradiction Detection in RAG Systems`** *(Gokul, Tenneti et al., 2025 · `arXiv:2504.00180` `[Preprint]`, 12 trích dẫn)*:
  - Đánh giá LLM làm *context validator* cho 3 loại mâu thuẫn (*self-contradictory*, *pairwise*, *conditional*) kèm nhiệm vụ chỉ đúng tài liệu chứa lỗi.
  - Kết quả: validator LLM thiên bảo thủ (`Precision > Recall`), bỏ sót nhiều mâu thuẫn ẩn/có điều kiện; hiệu quả CoT không đồng nhất giữa các mô hình.
- **`FaithfulRAG`** [@zhang2025faithfulrag] *(ACL 2025 Main **`CORE A*`**; `github.com/DeepLearnXMU/Faithful-RAG`)*:
  - 3 mô-đun cấp mệnh đề (training-free): *Self-Fact Mining* → *Contextual Knowledge Alignment* (cosine similarity) → *Self-Think* 4 bước cố định `[Fact Analysis] → [Option Matching] → [Context Check] → [Final Verification]`.
  - Trên `Llama3.1-8B`: đạt `79.8%` `FaithEval`, `81.4%` `RealtimeQA`, giảm đồng thời lỗi bám trí nhớ (`-6.8%`) lẫn hiểu sai ngữ cảnh (`-1.6%`), vẫn tăng `+1.3–1.4%` khi không xung đột. Ablation: **bỏ `Self-Think` giảm `-22.2`**, **thay bằng `Naive CoT` giảm `-17.1` điểm**.
- **`MADAM-RAG & RAMDocs`** [@wang2025ramdocs] *(COLM 2025; `github.com/HanNight/RAMDocs`, MIT)*:
  - Gán mỗi tài liệu cho 1 LLM agent riêng → tranh luận `T=3` vòng (có dừng sớm) → `Aggregator` trộn ngẫu nhiên thứ tự để giữ đáp án thiểu số hợp lệ và lọc nhiễu.
  - Vượt `Astute RAG` trên `AmbigDocs` (`+11.4%`) và `FaithEval`, nhưng Exact Match cao nhất trên `RAMDocs` mới đạt **`34.4%`**.
  - **Chi phí quá lớn:** trung bình `5.53` tài liệu/câu × `T=3` vòng ≈ **`19–20` lượt gọi LLM/truy vấn**.
- **`CLAIRE & WikiCollide`** [@semnani2025claire] *(EMNLP 2025 Main **`CORE A*`**; `github.com/stanford-oval/inconsistency-detection`)*:
  - Phát hiện mâu thuẫn cấp kho văn bản (*corpus-level*) bằng agent lặp ReAct; xác nhận **≥3.3%** mệnh đề Wikipedia tiếng Anh tự mâu thuẫn; **tác giả chỉ rõ phát hiện mâu thuẫn Wikipedia xuyên ngôn ngữ là hướng mở**.
- **`ConRAG`** *(Sun, Chen et al., 2024 · *Journal of Advanced Computing Systems* `[Domain Proposal]`, 24 trích dẫn)*:
  - Đưa xác minh lên trước bước sinh (*upstream*): gắn nhãn tài liệu `Support / Refute / Irrelevant`, gom cụm bằng chứng nhất quán, dùng độ cân bằng giữa 2 phe để kích hoạt trạng thái `disputed / NotEnoughInfo` thay vì trả lời quả quyết, và **bắt buộc trích dẫn cả hai phía** khi có tranh chấp. *(Lưu ý: đây là thiết kế kiến trúc tham khảo, chưa có đối đầu chuẩn hóa đa miền).*
- **Các benchmark xung đột tiếng Anh quy mô lớn khác:** `FaithEval` [@ming2025faitheval] (ICLR 2025 **`CORE A*`**, ~4.9K mẫu), `ConflictBank` [@su2024conflictbank] (NeurIPS 2024 D&B **`CORE A*`**), `ClashEval` [@wu2024clasheval] (NeurIPS 2024 D&B **`CORE A*`**).

### 2.3. Trụ cột C — Cross-Lingual Knowledge Conflicts & Xác minh Mệnh đề Xuyên Ngôn ngữ

- **Bức tranh chung từ Elicit Pillar C (130 nguồn, 66 nguồn so sánh):** Nghiên cứu hiện đang **mới nổi nhưng phân mảnh**. Từng mảnh ghép đã xuất hiện (*truy xuất đa ngữ gây khó tổng hợp*, *thiên vị ngôn ngữ*, *bất nhất tri thức nội tại*, *mâu thuẫn Wikipedia thật*, *kiểm chứng claim xuyên ngữ*), nhưng **chưa hội tụ thành benchmark hay pipeline RAG kiểm chứng bất đồng giữa các phiên bản ngôn ngữ khác nhau của cùng một thực thể/hồ sơ**.
- **Danh sách các công trình liên quan trực tiếp nhất:**
  - **`InfoGap`** [@samir2024infogap] *(EMNLP 2024 Main **`CORE A*`**; `github.com/smfsamir/infogap`)*:
    - Hai bước: **`X-FACTALIGN`** (tách mệnh đề cấp đoạn → nhúng `LaBSE` → đồ thị `MaxSim` → **hiệu chỉnh `hubness`**: $D(e_i,f_j)=d(e_i,f_j)-\text{hubness}(f_j)$, lấy top-2) và **`X-FACTMATCH`** (kiểm tra kéo theo kèm 2 mệnh đề ngữ cảnh, chưng cất sang `flan-t5-large` EN–FR / `mt5-large` EN–RU).
    - Thử trên 2.700 tiểu sử Wikipedia (`en, fr, ru`): đạt **`0.78–0.90 F1`** (`κ = 0.71–0.78`), chứng minh hiệu ứng `local heroes` (`+17–26%`). Dùng `nli-roberta-base` trực tiếp không ghép cặp chỉ đạt `0.27–0.52 F1` (thua `Random` ở 3/4 chiều); `flan-t5` vỡ trên chữ Cyrillic nên phải đổi sang `mt5-large`.
  - **`CrossRAG`** [@ranaldi2026crossrag] *(Findings EACL 2026 **`CORE A`**)*: minh chứng trộn tài liệu đa ngữ làm sinh câu trả lời bất nhất/sai; dịch về tiếng Anh giúp cải thiện QA nhưng **chưa đo xem hai phiên bản ngôn ngữ có mâu thuẫn sự thật hay không**.
  - **`Investigating Language Preference` / `DKM-RAG`** *(Park & Lee, 2025 · Findings ACL 2025 **`CORE A*`**, 35 trích dẫn)*: chỉ ra thiên vị ngôn ngữ ở cả khâu truy xuất lẫn sinh khiến mô hình bỏ qua bằng chứng ít tài nguyên và phát sinh xung đột.
  - **`Faux Polyglot`** *(Sharma, Murray & Xiao, 2025 · NAACL 2025 **`CORE A*`**, 19 trích dẫn)*: thử nghiệm xung đột tổng hợp đa ngôn ngữ phát hiện ưu tiên ngôn ngữ bản địa và năng lực tổng hợp kém từ hai phía — phơi bày **yếu tố nhiễu (`confound`)**: điều trông giống *"xử lý xung đột kém"* thực ra có thể là *thất bại về độ phủ truy xuất hoặc thiên vị ngôn ngữ*.
  - **`WikiContradict`** [@hou2024wikicontradict] *(NeurIPS 2024 D&B **`CORE A*`**)*: tuy benchmark chỉ có tiếng Anh, nhưng **trong ví dụ gán nhãn có đề cập ca lệch ngày giữa Wikipedia tiếng Anh và tiếng Pháp**.
  - **`Cross-Lingual Consistency` (`RankC`)** *(Qi, Fernández & Bisazza, 2023 · EMNLP 2023 Main **`CORE A*`**, 164 trích dẫn)*: đo độ nhất quán tri thức nội tại giữa các ngôn ngữ bằng truy vấn song song (chưa dùng RAG đối chiếu tài liệu nguồn xung đột).
  - **`Lost in Multilinguality`** *(Wang, Adel et al., 2025 · ACL 2025 Main **`CORE A*`**, 69 trích dẫn)*: định vị lỗi bất nhất ở bước chuyển đổi từ không gian khái niệm chung sang từ vựng ngôn ngữ đích tại các tầng cuối; đề xuất *linear shortcut*.
  - **`XFEVER`** *(Chang, Kruengkrai et al., 2023 · ROCLING 2023 `[Conference]`, 10 trích dẫn)*: khảo sát kiểm chứng mệnh đề (`fact verification`) xuyên ngôn ngữ — tuy nhiên tập trung vào gán nhãn claim–evidence chứ chưa xét bài toán *xung đột giữa các phiên bản ngôn ngữ của cùng một hồ sơ trong RAG*.
  - **`FAIR Digital Object KGs for Cultural Heritage`** *(Boukhers, Kong et al., 2026 · ACM CIKM 2026 **`CORE A`**, **chỉ có Abstract trong Elicit**)*: tự động xây đồ thị tri thức từ hồ sơ di sản văn hóa dạng phẳng — liên kết thực thể/bản ghi di sản chứ chưa gắn vào kiểm chứng mâu thuẫn đầu cuối của RAG.

### 2.4. Trụ cột D — Ứng dụng RAG & LLM có Neo Tri thức trong Du lịch & Di sản Văn hóa

*(Tổng hợp đầy đủ 13 bài từ file CSV của Elicit + 4 nghiên cứu `CORE A*` / `Q1` đã đọc sâu trong repo — chia thành 4 nhóm để tiện theo dõi và không bỏ sót chi tiết nào.)*

#### Nhóm D1 — Thuyết minh Bảo tàng & Diễn giải Di sản Tại chỗ *(6 bài từ Elicit CSV)*

- **`DocentGemma` & `SC-Retriever`** *(Jung & Joe, 2025-08-27 · Applied Sciences `[Domain Journal]`, DOI `10.3390/app15179398`)*:
  - *Ứng dụng:* Hướng dẫn viên hội thoại bảo tàng/phòng trưng bày; truy xuất nhận biết vị trí (`SC-Retriever` kết hợp tương đồng ngữ nghĩa + khoảng cách không gian). `Gemma2-9B` fine-tune LoRA + `FAISS` + `OpenSearch` + `LangChain`.
  - *Dữ liệu / Ngôn ngữ:* >199.000 mô tả hiện vật + 102.000 cặp QA gắn persona; hỗ trợ giọng nói & phụ đề đa ngôn ngữ (**tên ngôn ngữ không nêu trong abstract**).
  - *Đánh giá:* Accuracy **`85.55%`**, perplexity `3.78`, `Recall@1 = 53.45%`, `MRR = 68.12%` (+17.5–20% so với `GTE` và `SpatialNN`). Thử nghiệm thực tế tại 3 bảo tàng ở Seoul (`n = 110`), mức hài lòng **`4.24/5`**.
- **`Artistic Chatbot`** *(Kucia, Wróblewska, Grabek & Trochimiak, 2025-08-30 · **ACM CIKM 2025 Demo** **`CORE A`**, DOI `10.1145/3746252.3761485`, GitHub: `github.com/cinekucia/artistic-chatbot-cikm2025`)*:
  - *Ứng dụng:* Hỏi đáp giọng nói thời gian thực (đóng vai giám tuyển nghệ thuật) tại triển lãm kỷ niệm 15 năm Khoa Nghệ thuật Truyền thông, ĐH Mỹ thuật Warsaw.
  - *Dữ liệu / Ngôn ngữ:* Kho tri thức tuyển chọn gồm **226 tài liệu** của ban tổ chức (tạp chí, sách, thông tin khoa). **Tiếng Ba Lan (`pl`)**.
  - *Đánh giá:* Phân tích tương tác thực tế cho thấy `60%` câu trả lời liên quan trực tiếp nội dung triển lãm ngay cả khi khách hỏi ngoài miền.
- **`CultureBot`** *(Karampinis et al., 2026-10-12 · `arXiv:2610.16435` `[Preprint]`, DOI `10.48550/arXiv.2610.16435`)*:
  - *Ứng dụng:* Khám phá bộ sưu tập di sản số bằng ngôn ngữ tự nhiên, kết hợp truy xuất dẫn đường bởi KG + lexical-semantic + sinh câu trả lời **có gắn liên kết ngược về bản ghi kho lưu trữ**.
  - *Dữ liệu / Ngôn ngữ:* **81.852 bản ghi SearchCulture**; ngôn ngữ không nêu trong nguồn.
  - *Đánh giá:* Đánh giá chuyên gia gồm 6 nhà nghiên cứu di sản, 55 câu hỏi theo persona, 250 lượt chấm — vượt có ý nghĩa thống kê 2 trợ lý đa dụng và bản bỏ KG (nổi bật ở grounding, diversity, reasoning, completeness).
- **`Kotta Cinna Cultural Interpretation RAG`** *(Eka & Saari, 2026-11-25 · CESSMUDS `[Domain Conf]`, DOI `10.64803/cessmuds.v2.173`, URL `proceeding.raskhamedia.or.id/.../173/227`)*:
  - *Ứng dụng:* Diễn giải khảo cổ tại chỗ (di chỉ Kotta Cinna thế kỷ 11–14, Medan, Indonesia) qua mã QR ở 5 khu vực; **điểm rất sát kỹ thuật với KLTN:** dùng **`BGE-M3`** truy xuất dày đặc + **cổng từ chối ngoài phạm vi (`relevance gate / refusal`)** + mô hình `SEA-LION` sinh thuyết minh có trích dẫn nguồn.
  - *Dữ liệu / Ngôn ngữ:* Kho tri thức chuyên gia xác minh cho Kotta Cinna; giao thức benchmark **100 truy vấn**; dùng retriever đa ngữ `BGE-M3` (**ngôn ngữ trả lời chưa nêu trong abstract**).
  - *Đánh giá:* Kiểm thử chức năng hộp đen 11 hành vi bắt buộc; giao thức đo đề xuất `precision/recall`, `refusal accuracy`, `expert-rated faithfulness` (có *inter-rater reliability*), `hallucination rate`, và `latency`.
- **`Hakka Heritage Chatbot`** *(Chang, Chang & Lee, 2024-10-21 · IEEE RASSE 2024 `[Conf]`, `arXiv:2410.15572`, DOI `10.1109/RASSE64357.2024.10773731`)*:
  - *Ứng dụng:* Chatbot RAG bảo tồn và giới thiệu văn hóa Khách Gia (Hakka) Đài Loan.
  - *Dữ liệu / Ngôn ngữ:* Cơ sở dữ liệu văn hóa tuyển chọn riêng (chưa nêu kích thước); nhắm vào văn hóa/ngôn ngữ Hakka (**chưa rõ ngôn ngữ giao diện đầu ra**).
  - *Đánh giá:* Khảo sát usability báo cáo cải thiện hài lòng/tương tác (abstract chưa nêu công cụ hay điểm số).
- **`Nanliao Village Heritage Interpretation`** *(Chao, 2024-10-29 · IEEE GCCE 2024 `[Conf]`, DOI `10.1109/GCCE62371.2024.10760483`)*:
  - *Ứng dụng:* Thuyết minh di sản cá nhân hóa bằng `Llama 3` + RAG, nối điều du khách đã quen biết với ý nghĩa địa điểm (làng Nanliao, đảo Penghu).
  - *Dữ liệu / Ngôn ngữ:* Tài liệu liên quan làng Nanliao (chưa nêu quy mô/thành phần); ngôn ngữ không nêu trong nguồn.
  - *Đánh giá:* Chạy thử nghiệm định tính (chưa có độ đo định lượng chính thức).

#### Nhóm D2 — Hỏi đáp Di sản dùng Ontology, NER & Đa phương thức *(3 bài từ Elicit CSV)*

- **`OB-RAG` (Ontology-Based RAG)** *(Clarizia, De Santo, Gaeta & Loffredo, 2025-11-07 · IJSWIS `[Domain Journal]`, DOI `10.4018/ijswis.392507`)*:
  - *Ứng dụng:* Nhúng bộ ba `(subject–predicate–object)` từ ontology miền di sản văn hóa vào không gian vector thay vì văn bản phi cấu trúc để neo chặt câu trả lời.
  - *Dữ liệu / Ngôn ngữ:* Ontology thủ công và bán tự động (chưa nêu quy mô corpus); ngôn ngữ không nêu trong nguồn.
  - *Đánh giá:* `Faithfulness`, `Answer Relevancy` và kiểm định chuyên gia (báo cáo giảm ảo giác).
- **`Nanjing Paper-Cutting ICH QA`** *(Lu & Wu, 2026-05-15 · ACM `[Conf]`, DOI `10.1145/3832928.3833023`)*:
  - *Ứng dụng:* Hỏi đáp di sản văn hóa phi vật thể (cắt giấy Nam Kinh) kết hợp ràng buộc KB và lọc thực thể bằng `BERT` NER tiếng Trung (so sánh 5 biến thể `M1–M5`: fuzzy, LLM-only, LLM+KB, LLM+NER, LLM+KB+NER).
  - *Dữ liệu / Ngôn ngữ:* **559 cặp QA** miền chuyên biệt, tập test **81 câu hỏi**. **Tiếng Trung (`zh`)**.
  - *Đánh giá:* Độ chính xác và độ ổn định (`M5` tốt nhất).
- **`Cultural Heritage Assistant` (Hemudu Artifacts)** *(Wang, 2025 · ICIC 2025 `[Conf]`, DOI `10.65286/icic.v21i3.52280`, URL `poster-openaccess.com/files/ICIC2025/2250.pdf`)*:
  - *Ứng dụng:* RAG đa phương thức gọn nhẹ (truy xuất ảnh + văn bản) tăng cường cho VLM nhỏ *(lưu ý: thuộc biên đa phương thức, ngoài phạm vi văn bản của KLTN)*.
  - *Dữ liệu / Ngôn ngữ:* Bộ VQA hiện vật Hemudu tự xây (chưa nêu kích thước); ngôn ngữ không nêu.
  - *Đánh giá:* Báo cáo thực nghiệm trên bộ VQA (abstract không ghi con số).

#### Nhóm D3 — Gợi ý Du lịch, Lập Lịch trình, Kiểm thử QA & Tinh chỉnh Miền *(4 bài từ Elicit CSV)*

- **`UGuideRAG`** *(Tang, Kong & Wang, 2025-11-03 · ACM `[Conf]`, DOI `10.1145/3748636.3762712`, GitHub: `github.com/tangjsysu/UGuideRAG`)*:
  - *Ứng dụng:* Gợi ý *citywalk* đô thị cá nhân hóa từ nội dung người dùng (UGC), tăng cường hiểu ý định và tối ưu lộ trình không gian.
  - *Dữ liệu / Ngôn ngữ:* Dữ liệu thực tế tổng hợp từ UGC (không nêu chi tiết/ngôn ngữ trong abstract).
  - *Đánh giá:* Thử nghiệm so sánh báo cáo cải thiện mức phù hợp ngữ cảnh và tối ưu lộ trình (abstract không nêu con số).
- **`Process-Supervised Multi-Agent RAG` (Bandung)** *(Pratama & Maulidevi, 2026-10-01 · IEEE ICAICTA 2026 `[Conf]`, DOI `10.1109/ICAICTA72237.2026.11811765`)*:
  - *Ứng dụng:* Lập lịch trình du lịch vùng Bandung (Indonesia) bằng đa tác tử có **giám sát quy trình** (cổng LLM, kiểm tra tất định/deterministic checks, validator ràng buộc, giới hạn số lần thử lại).
  - *Dữ liệu / Ngôn ngữ:* POI vùng Bandung, 20 kịch bản × 2 lượt (`n = 40` prompt); ngôn ngữ không nêu.
  - *Đánh giá:* `Constraint fulfillment = 0.861`, `Faithfulness = 0.960`, `Answer relevance = 0.629`, `Context precision = 0.675`, `Micro pass = 0.796`, `Macro pass = 0.575`, `Delivery = 1.000`, `SUS = 77.93` (`n = 30`).
- **`Tourism RAG Quality Assurance` (Värmland)** *(Ahmed, Baader, Bayram, Jagstedt & Magnusson, 2025-02-09 · IEEE ICSTW 2025 `[Conf]`, `arXiv:2502.05782`, DOI `10.1109/ICSTW64639.2025.10962487`)*:
  - *Ứng dụng:* Khung kiểm thử đảm bảo chất lượng (QA) cho hệ thống gợi ý du lịch Värmland (Thụy Điển) so sánh 3 LLM qua nhiều cấu hình `temperature`/`top-p`.
  - *Dữ liệu / Ngôn ngữ:* Hệ thống du lịch Värmland (abstract chưa mô tả dữ liệu/ngôn ngữ).
  - *Đánh giá:* **17 chỉ số** (cú pháp, ngữ nghĩa, hành vi qua LLM-judge); phát hiện LLM đời mới thay đổi mạnh *độ dài & độ phức tạp* hơn là chất lượng ngữ nghĩa.
- **`CTourLLM` & `Cultour`** *(Wei, Yang, Wang, Mao, Xu & Ning, 2024-06-18 · Cluster Computing `[Domain Journal]`, `arXiv:2407.12791`, DOI `10.1007/s10586-024-05009-x`, GitHub: `github.com/mrweiqk/Cultour`)*:
  - *Ứng dụng:* Fine-tune `Qwen` trên miền văn hóa – du lịch Trung Quốc *(không dùng RAG lúc suy luận)*.
  - *Dữ liệu / Ngôn ngữ:* **`Cultour`** (KB du lịch + bút ký du lịch + QA du lịch). **Tiếng Trung (`zh`)**.
  - *Đánh giá:* Đề xuất rubric người chấm **`RRA`** *(Relevance, Readability, Availability)* + tự động: `+1.21 BLEU-1`, `+1.54 ROUGE-L` so với ChatGPT.

#### Nhóm D4 — Nghiên cứu & Benchmark `CORE A*` / `Q1` về Văn hóa – Du lịch *(đã đọc sâu trong repo)*

- **`M4-RAG`** [@anugraha2026m4rag] *(CVPR 2026 **`CORE A*`**; `github.com/davidanugraha/M4-RAG`, HF `davidanugraha/M4-RAG`)*:
  - ~530K bài Wikipedia `04/2025`, >80K VQA, **42 ngôn ngữ (thiếu `vi` và `de`)**; tách chunk theo đề mục (**`heading-aware chunking`**).
  - 2 phát hiện lớn: *(i) Inverse scaling* (mô hình 3B–4B `+5.7–7.3%`, mô hình lớn 27B–72B giảm `1.5–1.8%` khi bật RAG); *(ii)* ngữ cảnh ngoài tiếng Anh làm độ chính xác **giảm tới `-32.4%`**.
- **`SynthTRIPs`** [@banerjee2025synthtrips] *(SIGIR 2025 **`CORE A*`**; `github.com/ashmibanerjee/synthTRIPS-code`, HF `ashmib/SynthTRIPs`)*:
  - Trích xuất POI từ **`Wikivoyage`** (200 TP / 43 quốc gia châu Âu, chỉ `en`), sinh 4.604 truy vấn từ `PersonaHub`.
  - Chứng minh đánh đổi gay gắt giữa văn phong (`q_p1`) và độ bám ràng buộc nguồn (**`0.759 → 0.043`**), kèm thiên lệch địa điểm phổ biến (**`77%`**).
- **`CulturalGround`** [@nyandwi2025culturalground] *(EMNLP 2025 Main Oral **`CORE A*`**; HF `neulab/CulturalGround`, `Apache-2.0`)*:
  - Tri thức thực thể văn hóa – di sản xây từ `Wikidata` + `Wikimedia Commons` trên **39 ngôn ngữ (có `vi`)** — rất phù hợp làm danh sách hạt giống địa danh (*seed list*).
- **`Survey of Cultural Awareness in LMs`** [@pawar2025culturalawareness] *(*Computational Linguistics* 2025 **`Q1`**)*:
  - Hệ thống hóa >300 bài về thiên kiến `WEIRD`, dịch thuật thích ứng văn hóa và bản đồ dữ liệu văn hóa toàn cầu.

### 2.5. Tổng hợp 6 Khoảng trống Nghiên cứu Lớn, Hạn chế & Thắc mắc (Phần 2)

- **6 khoảng trống lớn phát hiện từ giao điểm 4 trụ cột (Elicit Pillar C + D + kiểm chứng repo):**
  1. **Thiếu một benchmark chuyên biệt (purpose-built) cho xung đột xuyên ngôn ngữ:** Cần các cặp/bộ ba bản ghi cùng một thực thể/sự kiện trên nhiều ngôn ngữ kèm đoạn bằng chứng, mốc thời gian/phiên bản (`revision`) và nhãn phân biệt *mâu thuẫn / bỏ sót / khác phạm vi / lỗi thời / khác góc nhìn văn hóa*.
  2. **Thiếu cơ chế tách "khác biệt" khỏi "sai sự thật":** Mô hình hiện nay thường ép chọn 1 đáp án hoặc trộn câu trôi chảy, thay vì gán nhãn hiệu chuẩn (`consistent`, `contradictory`, `complementary`, `not comparable`, `unresolved`).
  3. **Căn chỉnh bằng chứng và nguồn gốc cấp mệnh đề (*provenance*) chưa được kiểm thử đủ:** Cần đánh giá hệ thống có chỉ đúng câu mâu thuẫn ở *mỗi* ngôn ngữ, căn chỉnh đúng thực thể/đơn vị/số liệu và giữ nguyên văn bản gốc kèm trích dẫn cả hai phía hay không.
  4. **Chưa tách rời điểm truy xuất và điểm phân xử (adjudication):** Một hệ thống bỏ lọt nguồn ít tài nguyên ở bước retrieval không thể kiểm chứng mâu thuẫn; còn một hệ thống tìm ra nhưng phớt lờ ở bước sinh lại là lỗi adjudication — **bắt buộc báo cáo tách từng tầng và từng cặp ngôn ngữ**.
  5. **Độ phủ thực tế hẹp ở miền du lịch – di sản:** Trong 13 bài CSV, phần lớn **đơn ngữ** (`pl`, `zh`) hoặc **không công bố ngôn ngữ**, dùng **kho dữ liệu đóng tự biên soạn** (226 tài liệu, 559 cặp QA, dữ liệu bảo tàng riêng), không công khai corpus/benchmark chuẩn và **0 bài nào giải quyết phát hiện mâu thuẫn xuyên ngôn ngữ giữa các ấn bản nguồn**.
  6. **Chưa coi mốc thời gian & lịch sử chỉnh sửa (*temporal/editorial provenance*) là dữ liệu hạng nhất:** Các phiên bản ngôn ngữ cập nhật lệch pha (như Wikivoyage `04/2020` vs. Wikipedia `12/2026`); cần đóng băng snapshot để biết rõ thời điểm lệch nhau.
- **Hạn chế của chính đợt khảo sát 4 trụ cột Elicit này:**
  - Phần tóm tắt của nhiều bài trong file CSV **chỉ đọc được từ abstract** (không có đủ kích thước dữ liệu, ngôn ngữ đầu ra hay điểm số chi tiết — ví dụ `UGuideRAG`, `Hakka`, `Nanliao`, `Hemudu`, `OB-RAG`).
  - Có **chênh lệch uy tín hội nghị** giữa nhóm lõi (`Q1` / `CORE A*` / `CORE A`) và nhóm ứng dụng du lịch (nhiều bài là `arXiv`, IEEE/ACM hội nghị chuyên ngành hoặc tạp chí ứng dụng). Khi viết chương *Related Work* chính thức, chỉ nên dùng nhóm `Q1 / A* / A` làm xương sống phân tích kỹ thuật, còn nhóm du lịch dùng để chứng minh khoảng trống miền ứng dụng.
- **Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu:**
  - Cô có đồng ý để em **trích dẫn chọn lọc** nhóm bài du lịch Elicit (ưu tiên `CIKM 2025`, `CVPR 2026`, `SIGIR 2025`, `EMNLP 2025`, cộng `Kotta Cinna` vì cùng dùng `BGE-M3` + `refusal gate` và `CTourLLM` vì có rubric `RRA`) thay vì liệt kê tràn lan 13 bài không đạt `Q1/A*` vào slide/báo cáo chính thức không?
  - Với bài **`CultureBot` (`arXiv:2610.16435`)** và **`Kotta Cinna` (`10.64803/cessmuds.v2.173`)**, Cô có khuyên em tải toàn văn để đọc sâu cách họ thiết kế `refusal gate` và `expert evaluation protocol` (100 truy vấn) không?

---

## Phần 3. Tổng hợp các Mẫu Kiến trúc Hiện có & Định hướng Pipeline Tham khảo

> *(Nguyên tắc: phần này **chỉ tổng hợp và ghép nối các thành phần đã được kiểm chứng từ tài liệu ở Phần 2**, hạn chế tự phát minh mô-đun mới, và đánh dấu rõ là **đề xuất tham khảo chờ Cô duyệt**.)*

### 3.1. Đối chiếu ưu – nhược điểm các thành phần kỹ thuật sẵn có theo từng khâu

- **Khâu Truy xuất & Xếp hạng lại (`Cross-lingual Retrieval`):**
  - *`BGE-M3` (`Dense+Sparse`)* [@chen2024bgem3]: giữ thông tin bản địa, tốt tiếng Việt (`76.9 R@100`), khớp được tên địa danh; *nhược điểm:* `Sparse` yếu khác hệ chữ, reranker mặc định thiên EN/qlang (`14.7–16.5` pts kém Oracle [@wang2026laura]).
  - *`CrossRAG` (dịch top-k sang EN)* [@ranaldi2026crossrag]: giúp LLM tổng hợp QA chính xác hơn (`+2.2` đến `+5.0`); *nhược điểm:* tốn chi phí/độ trễ dịch, có thể làm méo tên riêng/sắc thái văn hóa.
  - *Stage-1 của `LAURA` (lọc cân bằng theo ngôn ngữ)* [@wang2026laura]: không cần huấn luyện lại, giảm thiên vị điểm số tuyệt đối giữa các ngôn ngữ; *nhược điểm:* chưa tối ưu riêng bằng tín hiệu utility như bản full train bằng 4 LLM.
- **Khâu Cắt đoạn & Căn chỉnh Bằng chứng (`Chunking & Alignment`):**
  - *`Heading-aware chunking` (`M4-RAG`)* [@anugraha2026m4rag]: giữ nguyên ngữ cảnh đề mục lịch sử/kiến trúc thay vì cắt độ dài cứng.
  - *`Select–Verify–Narrate` (`Attribute First`)* [@slobodkin2024attributefirst]: chọn span ngắn trước khi sinh, giảm `41–53%` thời gian người đọc kiểm chứng; *nhược điểm:* tăng số bước và dễ lan truyền lỗi nếu bước chọn span sót ý.
  - *Khử `hubness` (`InfoGap X-FACTALIGN`)* [@samir2024infogap]: ghép cặp mệnh đề xuyên ngôn ngữ nhẹ và chuẩn (`0.78–0.90 F1`), cực hợp văn bản du lịch nơi tên địa danh lặp lại ở hầu hết câu; *nhược điểm:* mới kiểm thử trên tiểu sử `en/fr/ru`, cần đánh giá thêm trên `vi`/CJK.
- **Khâu Phát hiện & Xử lý Xung đột (`Conflict Detection & Handling`):**
  - *Quy trình 6 bước thực tế từ Elicit Pillar B:* (1) truy xuất đủ rộng để lộ nguồn cạnh tranh → (2) chuẩn hóa & tách mệnh đề kèm metadata/ngày → (3) chạy **2 phép kiểm bổ trợ** *(answer vs. evidence* và *evidence vs. evidence)* → (4) phân loại xung đột (*thật / cập nhật thời gian / phạm vi / nhầm thực thể*) → (5) phân xử theo chất lượng nguồn (không chỉ đa số) hoặc giữ nguyên bất định → (6) sinh kèm trích dẫn cấp mệnh đề và hậu kiểm lại sau khi viết lại.
  - *Lọc 2 tầng nhẹ (`Provenance` / `RAGHalu` + `mDeBERTa-v3-xnli`)*: tránh kiểm tra mọi cặp văn bản tăng bậc hai $O(n^2)$ bằng cách gom nhóm theo thực thể/mệnh đề trước, tách câu kiểm chứng được khỏi câu dẫn chuyện xã giao, rồi mới dùng NLI phân loại.
  - *Xác minh 4 bước có cấu trúc (`FaithfulRAG Self-Think`)* [@zhang2025faithfulrag]: ổn định hơn hẳn `Naive CoT` (`+17.1` điểm); *nhược điểm:* mới thử *context–memory* tiếng Anh, tốn thêm lượt gọi LLM nếu chạy cho mọi cặp.
  - *`MADAM-RAG` đa tác tử tranh luận* [@wang2025ramdocs]: giữ tốt đáp án thiểu số hợp lệ; *nhược điểm:* tốn **`19–20` lượt gọi LLM/câu** → không phù hợp triển khai trực tiếp cho demo thuyết minh.
  - *Upstream stance clustering (`ConRAG`, Sun et al. 2024)*: gom `Support / Refute / Irrelevant`, gắn cờ `NotEnoughInfo` và **trích dẫn cả 2 phía** khi bất phân thắng bại (tránh LLM tự trộn 2 ý trái ngược thành 1 câu mượt).
- **Khâu Sinh Thuyết minh & Hậu kiểm (`Narration & Faithfulness`):**
  - *Cổng từ chối ngoài phạm vi (`Kotta Cinna` / `NoMIRACL`)*: từ chối lịch sự khi không đủ bằng chứng thay vì bịa chuyện.
  - *Hiển thị minh bạch hai phía + mốc thời gian (`WikiContradict` / `ConRAG`)*: bảo toàn cả nguồn bản địa lẫn quốc tế kèm `[doc_id]` và `lastedit`.
  - *Hậu kiểm cấp câu đa ngữ (`STEMF` / `FineSurE` 9 lỗi)* [@alfano2026stemf] vs. *`Translate-to-EN + MiniCheck`* [@tang2024minicheck]: `MiniCheck` siêu rẻ (`\$0.24`) nhưng gộp mất lớp `Contradiction` và phải dịch sang EN (làm tụt `1.5–5.4%` ở ngôn ngữ mạnh); `STEMF` tránh lỗi dịch nhưng suy luận chậm hơn.

### 3.2. Khung Pipeline tham khảo (3 tầng của Plan ánh xạ sang 4 bước tích hợp MVP vs. Mở rộng)

*(Tổng hợp trực tiếp từ cấu trúc 3 tầng trong Plan kết hợp với các điểm gãy thực tế từ Elicit và full-text PDF; chờ Cô duyệt trước khi chốt Đề cương.)*

```mermaid
flowchart LR
    Q["Câu hỏi / Địa điểm\n(Ngôn ngữ đích Lt)"] --> S1["Bước 1 · Truy xuất & Xếp hạng lại\nBGE-M3 (Dense+Sparse) +\nLọc cân bằng ngôn ngữ (LAURA Stage 1)"]
    S1 --> S2["Bước 2 · Căn chỉnh nguồn–nguồn\nHeading-aware (M4-RAG) + Tách mệnh đề\n& Ghép cặp khử hubness (InfoGap)"]
    S2 --> S3["Bước 3 · Phát hiện xung đột (2 tầng)\nTầng 1: mDeBERTa-v3-xnli + Số/Ngày\nTầng 2: Xác minh 4 bước Self-Think"]
    S3 --> S4["Bước 4 · Sinh thuyết minh & Hậu kiểm\nNgôn ngữ Lt + Refusal gate + [doc_id]\n+ Cảnh báo xung đột/lastedit + FineSurE"]
```

- **Ánh xạ rõ giữa 3 tầng trong Plan và 4 bước triển khai:**
  - *Tầng 1 (Plan)* = **Bước 1 (`Cross-lingual Retrieval`)**: `BGE-M3` (Dense + Sparse) + rerank cân bằng theo ngôn ngữ (*training-free* với `BGE-Reranker-V2-M3`).
  - *Tầng 2 (Plan)* = **Bước 2 (`Evidence Alignment — Vai trò A`)**: căn chỉnh *nguồn với nguồn* (`Source-to-Source Alignment`) bằng tách mệnh đề + khử `hubness`, thu hẹp không gian cặp từ $O(n^2)$ xuống top-2 ứng viên mỗi mệnh đề để nuôi Bước 3.
  - *Tầng 3 (Plan)* = **Bước 3 (`Conflict Detection`)**: chạy **Tầng 1** (`mDeBERTa-v3-xnli` + regex so khớp số liệu/niên đại **sau khi** Bước 2 đã ghép cặp) → **Tầng 2** (chỉ gọi LLM xác minh 4 bước kiểu `Self-Think` cho các cặp nghi xung đột hoặc có số/ngày lệch nhau để phân loại *mâu thuẫn thật / lỗi thời / khác phạm vi*).
  - *Khâu sinh & hậu kiểm* = **Bước 4 (`Evidence Alignment — Vai trò B`)**: sinh thuyết minh theo ngôn ngữ đích $L_t$ kèm `refusal gate` (khi thiếu nguồn), trích dẫn `[doc_id]` cấp câu, cảnh báo minh bạch cả 2 phía + `lastedit` khi có xung đột, rồi hậu kiểm *câu thuyết minh với nguồn* theo rubric `FineSurE` (chỉ kiểm tra các câu chứa sự kiện kiểm chứng được theo mô hình 2 tầng `RAGHalu`).
- **Tách rạch ròi MVP bắt buộc vs. Hướng mở rộng (nếu còn thời gian):**
  - *MVP (trục chính 16 tuần, hoàn toàn training-free):* 4 bước dùng sẵn mô hình mở nhẹ + 1 API LLM có cache.
  - *Mở rộng tùy chọn:* fine-tune 1 reranker nhẹ theo tín hiệu utility (`LAURA`), hoặc tự huấn luyện LoRA 50% tầng giữa cho verifier (`STEMF`), hoặc chạy đối chứng thêm `MADAM-RAG` trên tập con nhỏ `RAMDocs`.

### 3.3. Phân tích hạn chế, cạm bẫy thiết kế & Thắc mắc xin ý kiến Cô (Phần 3)

- **2 nghịch lý & 3 cạm bẫy thiết kế cần nêu rõ khi báo cáo:**
  - *Nghịch lý `CrossRAG` vs. `STEMF`:* Dịch sang tiếng Anh giúp **tổng hợp QA** (`+2.2` đến `+5.0`), nhưng lại làm **hạ chất lượng hậu kiểm trung thực** (`-1.5%` đến `-5.4%` ở `DE/ES/FR`). Do đó **không được mặc định dịch toàn bộ pipeline sang tiếng Anh**; phải giữ `CrossRAG` làm baseline đối chứng trực tiếp.
  - *Cạm bẫy 1 — Dùng trọng số cứng xóa nguồn quốc tế:* Như ca Văn Miếu, nguồn bản địa (`vi.wikipedia`) cũng có thể tự mâu thuẫn (`1946` vs. `1947`), còn nguồn quốc tế có thể lỗi thời (`04/2020`). Cách an toàn hơn là **bảo toàn minh bạch hai phía kèm `lastedit`**.
  - *Cạm bẫy 2 — Bê nguyên `MADAM-RAG`:* `19–20` lượt gọi LLM/câu làm vỡ chi phí API và độ trễ demo.
  - *Cạm bẫy 3 — Tin tuyệt đối vào điểm NLI:* Theo Elicit Pillar B, NLI dễ **mất hiệu chuẩn (miscalibrated)** ngoài miền huấn luyện; bộ lọc sơ bộ cũng có thể bỏ sót mâu thuẫn ẩn (*recall* thấp) hoặc làm lan truyền lỗi từ Bước 2 sang Bước 3–4. Ngoài ra, **nếu mọi nguồn truy xuất đều sai hoặc cũ, câu trả lời trung thực tuyệt đối với nguồn vẫn sai so với thực tế**.
- **Hạn chế của pipeline tham khảo:**
  - `Self-Think` mới chứng minh tốt cho *context–memory* tiếng Anh; chưa có bằng chứng định lượng mạnh khi mở rộng thành *cross-lingual inter-context* trên 6–8 ngôn ngữ.
  - Bước viết lại/hiệu chỉnh câu sau hậu kiểm (nếu có) có thể tự sinh thêm chi tiết không nguồn — cần chạy hậu kiểm lặp lại ít nhất 1 lần theo khuyến cáo của Elicit Pillar B.
- **Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu:**
  - Trong phạm vi KLTN đại học 16 tuần, Cô thấy thiết kế **training-free 4 bước nối các mô hình có sẵn** (chỉ tách nhánh fine-tune 1 mô-đun làm *stretch goal*) đã đủ chiều sâu kỹ thuật chưa, hay Cô kỳ vọng bắt buộc có 1 mô-đun fine-tune?
  - Với các mâu thuẫn chưa phân xử được (ví dụ `1946` vs. `1947`), Cô đồng ý hướng **hiển thị minh bạch cả hai phía kèm mốc `lastedit` và trích dẫn**, hay muốn hệ thống chọn 1 nguồn ưu tiên theo luật cố định?

---

## Phần 4. Khảo sát Dữ liệu, Public Benchmarks & Chiến lược Tập 6–8 Ngôn ngữ

### 4.1. Danh mục đầy đủ Public Benchmarks công khai theo 4 nhóm

- **Nhóm 1 — Truy xuất & Hỏi đáp đa ngôn ngữ (`Cross-lingual Retrieval & QA`):**
  - **`MKQA`** [@longpre2021mkqa]: HF `apple/mkqa` (`CC BY-SA 3.0`) · 10K câu song song, 26 ngôn ngữ (**có `vi`**, thiếu `id`) · *Benchmark chính đo `Recall@k`, `nDCG@k`, `PEER` (ghép `KILT NQ` như `LAURA`)*.
  - **`BordIRLines`** [@li2025bordirlines]: HF `borderlines/bordirlines` (`MIT`) · 720 câu, 7.436 đoạn, 49 ngôn ngữ (**có `vi`: 40 đoạn/3 thực thể; không có `de`**) · *Benchmark chính đo độ bền xuyên ngữ, `nr/cr`, `ΔCS`*.
  - **`MIRACL` [@zhang2023miracl] & `NoMIRACL` [@thakur2024nomiracl]**: HF `miracl/miracl`, `miracl/nomiracl` (`Apache-2.0`) · 18 ngôn ngữ (**không có `vi`**) · *Tham chiếu retrieval đa ngữ và khả năng từ chối (`abstention`)*.
  - **`MLQA` & `XOR-TyDi QA`**: dùng trong `CrossRAG` [@ranaldi2026crossrag] · `MLQA` 7 ngôn ngữ (**có `vi`**); `XOR-TyDi` 7–8 ngôn ngữ · *Đối chiếu trực tiếp `monoRAG` / `tRAG` / `MultiRAG` / `CrossRAG`*.
  - **`XRAG`** [@liu2025xrag]: HF `AmazonScience/XRAG` · 5 ngôn ngữ (`en, ar, zh, de, es`; **không có `vi`**) · *Kiểm thử chống trôi tiếng Anh trên dữ liệu mới 2024*.
- **Nhóm 2 — Căn chỉnh, Gắn nguồn & Độ trung thực (`Attribution & Faithfulness`):**
  - **`ALCE`** [@gao2023alce]: HF `princeton-nlp/ALCE-data` (`MIT`) · `ASQA, QAMPARI, ELI5` (`en`) · *Tái sử dụng định nghĩa `Citation Precision / Recall`*.
  - **`LLM-AGGREFACT`** [@tang2024minicheck]: HF `lytang/LLM-AggreFact` (`MIT`) · 10 bộ, 13K mẫu test (`en`, nhãn nhị phân không tách `Contradiction`) · *Hiệu chuẩn baseline `MiniCheck`*.
  - **`RAGTruth` [@niu2024ragtruth] & `AttrScore` [@yue2023attrscore]**: GH `ParticleMedia/RAGTruth`, HF `osunlp/AttrScore` (`MIT`, chỉ `en`) · *Tham khảo sơ đồ 3 nhãn `Attributable / Extrapolatory / Contradictory`*.
  - **`MEMERAG`** [@cruzblandon2025memerag]: GH `amazon-science/MEMERAG` (Eval-only) · 2.322 câu RAG nhãn người, 5 ngôn ngữ (`en, fr, de, es, hi`; **chưa có `vi`**) · *Benchmark chính kiểm định verifier đa ngữ cấp câu*.
  - **`mFACE` & `FRANK`**: dùng trong `STEMF` [@alfano2026stemf] · `en, ar, de, es, fr, hi, it` (chưa có `vi`) · *Đối chứng bổ trợ faithfulness đa ngữ*.
- **Nhóm 3 — Xung đột Tri thức (`Knowledge Conflicts`):**
  - **`WikiContradict`** [@hou2024wikicontradict]: HF `ibm-research/Wikipedia_contradict_benchmark` (`MIT`) · 253 ca thực (`64% Explicit`, `36% Implicit`) + 1.200 HumanEval (`en`) · *Benchmark chính đo phát hiện xung đột & **`FPR`** trên cặp nhất quán*.
  - **`FaithEval`** [@ming2025faitheval]: HF `Salesforce/FaithEval` (`Apache-2.0`) · ~4.9K mẫu (`unanswerable, inconsistent, counterfactual`, `en`) · *Bổ trợ kiểm thử độ bền*.
  - **`RAMDocs`** [@wang2025ramdocs]: GH `HanNight/RAMDocs` (`MIT`) · 500 truy vấn, TB 5.53 tài liệu (`en`) · *Bổ trợ kiểm thử đa tài liệu vừa mơ hồ + sai lệch + nhiễu*.
  - **`WikiCollide` [@semnani2025claire] & `ConflictBank` [@su2024conflictbank]**: `stanford-oval/inconsistency-detection`, HF `ConflictBank` (chỉ `en`) · *Tham chiếu phụ*.
- **Nhóm 4 — Văn hóa – Du lịch & Kho tri thức mở (`Cultural, Tourism & Open Corpora`):**
  - **`Wikipedia + Wikidata QID`**: HF `wikimedia/wikipedia` (`CC BY-SA 4.0`) + `query.wikidata.org` (`CC0 1.0`) · >300 ngôn ngữ · *Xương sống chính xây kho du lịch đa ngữ tái lập 100%*.
  - **`Wikivoyage`**: `dumps.wikimedia.org` (`CC BY-SA 4.0`) · 28 bản hoạt động · *Lớp bổ trợ tạo xung đột liên nguồn & phong cách hướng dẫn viên*.
  - **`CulturalGround`** [@nyandwi2025culturalground]: HF `neulab/CulturalGround` (`Apache-2.0`) · 39 ngôn ngữ (**có `vi`**) · *Seed list thực thể di sản chuẩn Wikidata*.
  - **`SynthTRIPs`** [@banerjee2025synthtrips]: HF `ashmib/SynthTRIPs` · 200 TP châu Âu (`en`) · *Mẫu trích xuất POI từ Wikivoyage*.
  - **`M4-RAG`** [@anugraha2026m4rag]: HF `davidanugraha/M4-RAG` · >80K VQA, ~530K bài Wiki, 42 ngôn ngữ (**thiếu `vi`, `de`**) · *Học `heading-aware chunking`*.
  - **`Cultour`** *(Wei et al., 2024 · `github.com/mrweiqk/Cultour`)*: chỉ `zh`, *tham khảo rubric đánh giá người `RRA`*.

### 4.2. Kiểm chứng độ phủ Wikimedia (12 ngôn ngữ) & Chiến lược dữ liệu 6–8 ngôn ngữ *(Plan Step 2)*

| Ngôn ngữ | ISO | Hệ chữ | Số bài Wikipedia | Số bài Wikivoyage | Độ phủ trong 5 Benchmarks (`MKQA / MIRACL / NoMIRACL / BordIRLines / MEMERAG`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| English | `en` | Latin | ~7.279K | ~35.050 | **5/5** + toàn bộ bộ `en` |
| German | `de` | Latin | ~3.172K | ~21.040 | 4/5 (`BordIRLines`: chưa có) |
| French | `fr` | Latin | ~2.794K | ~10.270 | **5/5** |
| Spanish | `es` | Latin | ~2.156K | ~3.890 | **5/5** |
| Russian | `ru` | Cyrillic | ~2.134K | ~7.150 | 4/5 (có ở `InfoGap`) |
| Chinese | `zh` | Hanzi | ~1.570K | ~5.590 | 4/5 (có ở `XRAG`) |
| Japanese | `ja` | Kanji/Kana | ~1.532K | **~1.830** *(thưa)* | 4/5 |
| Vietnamese | `vi` | Latin (dấu) | ~1.306K | **~1.590** *(rất thưa)* | 2/5 (`MKQA`, `BordIRLines` 40 đoạn) |
| Indonesian | `id` | Latin | ~700K | **~1.730** *(thưa)* | 3/5 (thiếu `MKQA`) |
| Korean | `ko` | Hangul | ~690K | **0** *(không có)* | 4/5 |
| Arabic | `ar` | Arabic RTL | ~1.343K | **0** *(Incubator)* | 4/5 (có ở `XRAG`) |
| Thai | `th` | Thai (liền từ) | **~170K** | **0** *(không có)* | 4/5 |

- **Chiến lược xây tập kiểm thử du lịch 6–8 ngôn ngữ không tốn hàng tháng gán nhãn tay (theo Plan Step 2):**
  - **Nguồn neo (Anchor Source):** Dùng **Multilingual Wikipedia + Wikidata QID** (ví dụ thuộc tính Di sản UNESCO `P1435=Q9259` + điểm đến phổ biến VN/châu Á/châu Âu) làm xương sống ~150–250 địa danh, kết hợp **`Wikivoyage`** làm nguồn bổ trợ tạo khác biệt liên nguồn.
  - **Đóng băng snapshot & siêu dữ liệu thời gian:** Lưu cố định `revision_id` và `lastedit` theo đúng khuyến nghị của Elicit Pillar C để đảm bảo tái lập và phân biệt *mâu thuẫn thật* với *thông tin cập nhật lệch pha*.
  - **3 lớp dữ liệu đánh giá bổ trợ nhau:**
    - *(i) Xung đột tự nhiên (*organic conflicts*):* Rà soát thủ công trên các cặp `vi ↔ en` và nội tại bài viết (thiếu chi tiết, giờ/giá vé cũ, năm lịch sử lệch nhau — như ca Văn Miếu `1946` vs. `1947`).
    - *(ii) Tiêm xung đột có kiểm soát (*synthetic conflict injection*):* Dùng LLM chỉnh sửa có mục tiêu **4 loại thông tin** *(niên đại, số liệu/giá vé, địa điểm/nhân vật, suy luận ẩn)* vào đoạn đã căn chỉnh để tạo cặp có nhãn **`Entailment / Neutral / Contradiction`** (có kiểm tra lại trên mẫu nhỏ để tránh sinh mẫu nhiễu phi lý).
    - *(iii) Tập đối chứng không xung đột (`conflict-free`):* Giữ các cặp nhất quán hoàn toàn để đo tỷ lệ báo động giả (**`FPR`**) — bắt buộc sau bài học `52–56%` của `WikiContradict`.
- **2 phương án chọn 6–8 ngôn ngữ (để Cô chốt):**
  - **Gợi ý 1 *(Ưu tiên)* — 7 ngôn ngữ:** **`en, vi, zh, ja, ko, fr, de`**
    - *Ưu điểm:* 4 hệ chữ (Latin, Hanzi, Kana/Kanji, Hangul); độ phủ benchmark cao (`7/7 MKQA`, `6/7 MIRACL/NoMIRACL`, `6/7 BordIRLines`, `3/7 MEMERAG`); mọi ngôn ngữ ≥690K bài Wikipedia; khớp trực tiếp các thị trường khách du lịch quốc tế lớn đến Việt Nam.
    - *Đánh đổi:* `ko` chưa có Wikivoyage; chưa có ngôn ngữ tài nguyên rất thấp hay hệ chữ phải-sang-trái.
  - **Gợi ý 2 — 8 ngôn ngữ (Stress-test đa hệ chữ):** **`en, vi, zh, ja, fr, es, ar, th`**
    - *Ưu điểm:* 6 hệ chữ (thêm Arabic RTL và Thai liền từ); phủ `8/8 MKQA`, `8/8 BordIRLines`, `7/8 MIRACL`, `3/8 MEMERAG`, `4/8 XRAG`.
    - *Đánh đổi:* Cả `ar` lẫn `th` đều `0` bài Wikivoyage; Wikipedia `th` chỉ ~170K bài; rất khó tự rà lỗi thủ công.

### 4.3. Danh sách nguồn đã rà soát & loại bỏ khỏi trục chính *(giữ phạm vi sạch)*

- **Nhóm đã loại từ vòng rà soát `v7`:**
  - `ViRanker` & `MMARCO-VI`: reranker đơn ngữ `vi–vi`, lệch thang điểm khi xếp hạng chung 6–8 ngôn ngữ; Springer LNNS.
  - `ViTravelRAG` & `VietnamTravel-VQA`: RAG đa phương thức (ảnh), thuộc Hướng 2 của Cô; LNNS; chưa xác nhận link tải công khai.
  - `EVJVQA`: VQA trên ảnh (VLSP 2022); không có kho RAG, nhãn trích dẫn hay xung đột.
  - `Trust-RAG Compass / TRC Bench` (`arXiv:2409.10102`): preprint chưa bình duyệt; trọng tâm bảo mật/quyền riêng tư tiếng Anh.
  - `BLEnD`, `MultiNativQA`: QA văn hóa đời sống *closed-book*, không có kho bằng chứng hay `vi`.
  - `TP-RAG`: lập lịch trình du lịch đơn ngữ tiếng Trung, không phải thuyết minh xuyên ngôn ngữ.
- **Lưu ý ranh giới với 13 bài CSV Elicit:** Các bộ dữ liệu trong CSV (226 tài liệu triển lãm, 559 QA cắt giấy Nam Kinh, 199K mô tả bảo tàng Seoul, 81K SearchCulture, VQA Hemudu, Nanliao, Hakka...) phần lớn **đơn ngữ hoặc không công khai tải**, nên chỉ ghi nhận để tham khảo quy trình đánh giá/thiết kế (`RRA`, `refusal gate`, `17 metrics QA`), **không đưa vào tập thực nghiệm so sánh chính**.

### 4.4. Phân tích hạn chế dữ liệu & Thắc mắc xin ý kiến Cô (Phần 4)

- **Phân tích hạn chế:**
  - **Không thể xây kho 6–8 ngôn ngữ chỉ bằng Wikivoyage** vì `ko, ar, th` bằng `0` và `vi/ja` rất thưa.
  - **Toàn bộ benchmark xung đột mạnh (`WikiContradict, FaithEval, RAMDocs, ConflictBank, WikiCollide`) đều chỉ có tiếng Anh**; `MEMERAG` thiếu `vi`/CJK và chưa có ngữ cảnh chéo ngôn ngữ.
  - **Rủi ro của synthetic conflict injection (Elicit Pillar B & C):** Xung đột tổng hợp kiểm thử tốt từng dạng lỗi cụ thể nhưng đơn giản hơn thực tế (*domain shift*, khác góc nhìn văn hóa, thay đổi theo thời gian, mâu thuẫn phạm vi); đồng thời nếu dùng cùng một LLM để sinh xung đột lẫn để phát hiện sẽ gây thiên lệch (*circular bias*).
  - Tên riêng/phụ lục tiếng Việt trong `BordIRLines` rất nhỏ (chỉ 40 đoạn / 3 thực thể về lãnh thổ tranh chấp), không đại diện đủ cho miền du lịch.
- **Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu:**
  - Cô chốt giúp em **Gợi ý 1 (7 ngôn ngữ: `en, vi, zh, ja, ko, fr, de`)** hay muốn đổi sang **Gợi ý 2 (8 ngôn ngữ thêm `ar, th`)**?
  - Với phần kiểm thử tích hợp trên Wikipedia + Wikivoyage (~150–250 địa danh), Cô thấy tỷ lệ phối hợp giữa *(i) rà soát xung đột tự nhiên trên `vi/en`* và *(ii) tiêm xung đột có kiểm soát (`Entailment / Neutral / Contradiction`)* kèm *tập đối chứng `conflict-free`* như vậy đã đủ khách quan chưa?

---

## Phần 5. Kế hoạch Đánh giá, Bộ Độ đo, Baselines & Lộ trình 16 Tuần

### 5.1. Hệ thống độ đo đầy đủ theo từng tầng *(bắt buộc tách theo từng cặp ngôn ngữ truy vấn – tài liệu)*

*(Theo khuyến cáo của Elicit Pillar A & C: điểm gộp chung (`pooled score`) sẽ che giấu khoảng cách xuyên ngôn ngữ và khiến lỗi truy xuất lẫn sang lỗi phân xử xung đột.)*

- **Tầng 1 — Truy xuất & Công bằng ngôn ngữ (`Cross-lingual Retrieval`):**
  - `Recall@k` (k = 5, 10, 15, 100), `nDCG@10`, `MRR` (so sánh trực tiếp với `MKQA`, `BordIRLines`).
  - `PEER` (độ công bằng thứ hạng giữa các ngôn ngữ — `LAURA` [@wang2026laura]).
  - `nr` (tỷ lệ tài liệu ngôn ngữ được đưa vào ngữ cảnh) và `cr` (tỷ lệ được trích dẫn — `BordIRLines` [@li2025bordirlines]).
- **Tầng 2 — Căn chỉnh & Phát hiện Xung đột (`Alignment & Conflict Detection`):**
  - `Macro-F1`, **`Precision` và `Recall` báo cáo riêng** trên 3 lớp `Entailment / Neutral / Contradiction` (nhấn mạnh Recall do validator LLM hay bảo thủ — Gokul et al., 2025).
  - Tách riêng kết quả trên **`Explicit` vs. `Implicit` conflicts** (`WikiContradict` [@hou2024wikicontradict]).
  - **`FPR` (*False Positive Rate*)** bắt buộc đo trên tập đối chứng *không có xung đột*.
  - Nếu có thực nghiệm nhất quán xuyên ngôn ngữ: tham khảo `RankC` (Qi et al., 2023).
- **Tầng 3 — Chất lượng Thuyết minh, Gắn nguồn & Độ Trung thực (`Narration & Faithfulness`):**
  - `Citation Precision / Recall / F1` và độ dài đoạn trích dẫn trung bình (`ALCE` [@gao2023alce], `Attribute First` [@slobodkin2024attributefirst]).
  - `Balanced Accuracy` trên `MEMERAG` [@cruzblandon2025memerag] / `LLM-AGGREFACT` [@tang2024minicheck].
  - Tỷ lệ lỗi theo **9 nhóm `FineSurE`** (`STEMF` [@alfano2026stemf]).
  - `Refusal Accuracy` trên câu hỏi thiếu/ngoài phạm vi (`NoMIRACL` [@thakur2024nomiracl], `Kotta Cinna` 2026).
  - Tỷ lệ trả lời đúng ngôn ngữ đích / `English drift` (đo bằng `OpenLID`, `CrossRAG` [@ranaldi2026crossrag]).
  - Đánh giá người trên mẫu nhỏ (nếu kịp): thang **`RRA`** *(Relevance, Readability, Availability — `CTourLLM`)* + độ tin cậy người chấm (*Inter-Rater Reliability — `Kotta Cinna`*).
- **Tầng 4 — Hiệu quả vận hành & Khả thi thực tế (`Efficiency`):**
  - Số lượt gọi LLM trung bình mỗi truy vấn (`#calls/query`), độ trễ (`giây/truy vấn`), lượng token/chi phí API (`\$`) và VRAM đỉnh (`GB`).

### 5.2. Năm Baselines, giao thức chống rò rỉ dữ liệu & kiểm soát tài nguyên

- **5 cấu hình đối chứng & Ablation Study (nhất quán chuẩn thực nghiệm công bằng):**
  - `B1` — **Monolingual RAG (`qlang`)**: đo thiệt hại khi bỏ qua nguồn ngôn ngữ khác.
  - `B2` — **Standard Cross-lingual RAG (`MultiRAG` + rerank mặc định)**: chuẩn `BGE-M3` + `BGE-Reranker-V2-M3` + trích dẫn thông thường.
  - `B3` — **English-Pivot Baseline (`CrossRAG` / `tRAG` + `Translate-to-EN + MiniCheck`)**: đo trực tiếp đánh đổi của chiến lược dịch sang tiếng Anh.
  - `B4` — **Direct LLM Conflict Prompt**: hỏi thẳng LLM *"có mâu thuẫn không?"* để đo tỷ lệ báo động giả (`FPR`) thực tế.
  - `Abl` — **Ablation Study**: tắt lần lượt từng mô-đun (`-LanguageBalance`, `-Hubness`, `-Stage1 NLI Filter`, `-SelfThink`, `-RefusalGate`) để chứng minh đóng góp từng phần.
- **Giao thức tái lập & chống rò rỉ:**
  - Tách rạch ròi `pilot` (10–30 mẫu kiểm tra chất lượng) → `dev` (tinh chỉnh prompt, ngưỡng NLI) → `test` (chỉ chạy chốt kết quả báo cáo).
  - Cố định `random_seed`, lưu cấu hình tại `experiments/configs/`, ghi mã `EXP-xxx` vào `experiments/experiment_log.md`, **cache toàn bộ output JSONL** từ retrieval/generation để tính lại metric và phân tích lỗi không tốn chi phí gọi lại API.
  - Với phần tiêm xung đột tổng hợp: dùng **mô hình sinh khác với mô hình phát hiện/đánh giá** để giảm thiên lệch tự chấm chính mình.
- **Ước tính tài nguyên tính toán & chi phí:**
  - Mô hình local nạp tuần tự: `BGE-M3` (568M), `BGE-Reranker-V2-M3` (568M), `mDeBERTa-v3-xnli` (278M), `MiniCheck-FT5` (770M) ≈ **`2–3 GB VRAM FP16`** — chạy mượt trên laptop GPU 8 GB hoặc Kaggle/Colab (`\$0`).
  - LLM: 1 API LLM chi phí thấp (ước tính ~3.000–4.500 request, **`\$0–\$10`** khi có cache) + 1 mô hình mở 7B–8B (trên Colab/Kaggle) để kiểm tra khả năng khái quát hóa.

### 5.3. Ba Câu hỏi Nghiên cứu (RQs) dự kiến & Lộ trình 16 tuần

- **3 RQs dự kiến:**
  - **RQ1 (Trụ cột 1):** Chiến lược *hybrid `BGE-M3` + language-balanced reranking* cải thiện độ phủ (`Recall@k`, `nDCG@10`) và giảm thiên vị ngôn ngữ (`PEER`, `nr/cr`) ra sao so với `monoRAG`, `tRAG` và reranker mặc định?
  - **RQ2 (Trụ cột 2):** Cơ chế *hubness-corrected alignment + `Select–Verify–Narrate`* cải thiện độ trung thực (`Balanced Accuracy`) và chất lượng gắn nguồn (`Citation P/R/F1`) ra sao so với RAG trích dẫn thông thường và baseline dịch EN (`CrossRAG` / `MiniCheck`)?
  - **RQ3 (Trụ cột 3):** Bộ phát hiện xung đột 2 tầng (*NLI/số liệu hậu căn chỉnh + xác minh 4 bước `Self-Think`*) cải thiện `Macro-F1` (`Explicit` & `Implicit`) và giảm báo động giả (`FPR`) tốt hơn bao nhiêu so với prompting trực tiếp?
- **Lộ trình 16 tuần (có đệm nghỉ Tết Nguyên Đán 2027):**
  - *Tuần 1 (`20–23/12/2026`):* Họp chốt định hướng với Cô, hoàn thiện & nộp **Đề cương chi tiết**.
  - *Tuần 2–5 (`Cuối 12/2026 – 20/01/2027`):* Tải public benchmarks, dựng kho Wikipedia/Wikivoyage tách đề mục (đóng băng snapshot), chạy `B1–B4` trên `pilot/dev`.
  - *Tuần 6–7 (`Cuối 01 – 02/2027`):* **Đệm nghỉ Tết Nguyên Đán 2027** (Mùng 1 rơi vào **`06/02/2027`**) — chỉ rà soát tài liệu/viết nháp lý thuyết, không xếp thực nghiệm nặng.
  - *Tuần 8–11 (`Mid 02 – Mid 03/2027`):* Hoàn thiện 3 trụ cột MVP, chạy tập `test`, Ablation Study & phân tích lỗi (rà tay `vi/en`, dịch ngược mẫu nhỏ `ja/ko/zh`).
  - *Tuần 12–16 (`Mid 03 – 04/2027`):* Dựng Demo web minh bạch nguồn/cảnh báo xung đột/`lastedit`, viết báo cáo LaTeX & luyện bảo vệ.

### 5.4. Phân tích hạn chế của kế hoạch đánh giá & Thắc mắc xin ý kiến Cô (Phần 5)

- **Phân tích hạn chế:**
  - *Khoảng trống đánh giá con người ở ngôn ngữ ngoài `vi/en`:* Làm cá nhân 1 mình không thể rà tay chất lượng tự nhiên/độ trung thực cho tiếng Nhật, Hàn, Trung, Pháp, Đức ở mức người bản ngữ — phải chấp nhận dựa vào verifier đã hiệu chuẩn + dịch ngược kiểm tra chéo mẫu nhỏ + **báo cáo thẳng đây là Limitation của khóa luận**.
  - *Độ trễ thực tế của LLM-as-a-Judge & `Self-Think`:* Khi gộp nhiều bước, kết quả phụ thuộc prompt nhạy cảm và phiên bản API LLM (phải ghi rõ ngày chạy & version).
  - *Chênh lệch giữa chỉ số truy xuất & độ tin cậy thực sự:* Như Elicit Pillar A cảnh báo, `Recall@k` cao không đảm bảo câu trả lời trung thực; đồng thời *corpus factuality* ≠ *world truth* nếu Wikipedia/Wikivoyage lỗi thời.
  - *Kinh nghiệm từ bài `Tourism RAG QA Värmland` (Ahmed et al., 2025):* Điểm số qua LLM-judge dễ bị ảnh hưởng bởi độ dài câu trả lời và tham số `temperature`/`top-p` — cần cố định tham số sinh công bằng giữa mọi baseline.
- **Thắc mắc cần xin ý kiến Cô Nguyễn Thị Hậu:**
  - Về kiểm tra chất lượng đầu ra trên 5 ngôn ngữ ngoài `vi/en`: Cô thấy chiến lược *(i) verifier đã hiệu chuẩn trên `MEMERAG`/`WikiContradict` + (ii) dịch ngược kiểm tra chéo mẫu nhỏ* đã đủ thuyết phục hội đồng chưa, hay Bộ môn có nguồn hỗ trợ chấm chéo sinh viên chuyên ngữ không?
  - Với phần Demo, Cô ưu tiên **chạy trực tiếp bằng API trực tuyến** (nhanh, mượt) kèm chế độ phát lại (*replay* từ cache JSONL để phòng mất mạng khi bảo vệ) đúng không ạ?

---

## Phần 6. Tổng hợp Câu hỏi Xin Ý kiến Cô Nguyễn Thị Hậu & Chuẩn bị Phản biện

### 6.1. Tổng hợp nhanh các quyết định cần chốt với Cô *(Chuyên môn & Hành chính)*

- **Chuyên môn:**
  1. **Ngôn ngữ:** Chốt **7 ngôn ngữ** (`en, vi, zh, ja, ko, fr, de`) hay mở rộng **8 ngôn ngữ** (thêm `ar, th`)?
  2. **Mức độ mô hình hóa:** Trục **MVP 4 bước *training-free*** (tách nhánh fine-tune 1 mô-đun làm mở rộng) đã đủ chiều sâu KLTN chưa?
  3. **Chính sách xử lý xung đột:** Hiển thị minh bạch cả 2 phía kèm `[doc_id]` & `lastedit` (đặc biệt khi mâu thuẫn chưa phân xử được) hay gán luật ưu tiên 1 phía?
  4. **Dữ liệu kiểm thử du lịch:** Tỷ lệ phối hợp giữa xung đột tự nhiên (`vi/en`), tiêm xung đột có kiểm soát và tập `conflict-free` đo `FPR` (~150–250 địa danh Wikipedia + Wikivoyage).
  5. **Đánh giá ngoài `vi/en` & trích dẫn bài du lịch:** Chấp nhận verifier hiệu chuẩn + dịch ngược mẫu nhỏ; lọc chọn lọc bài du lịch Elicit thay vì đưa hết 13 bài chưa đạt `Q1/A*` vào phần Related Work chính.
- **Hành chính:**
  6. Xin Cô xác nhận **mẫu Đề cương chi tiết của Bộ môn/Khoa** và mốc gửi bản nháp nhờ Cô góp ý.
  7. Xin Cô chốt **khung giờ họp cố định hàng tuần** để em chủ động báo cáo tiến độ.
  8. Nếu tiện, xin Cô cho em tham khảo **bản PDF bài `GRACE` (SoICT 2025)** hoặc 1 khóa luận mẫu đạt điểm cao của Bộ môn để em học chuẩn trình bày.

### 6.2. Chuẩn bị trả lời 6 câu hỏi phản biện hóc búa nhất *(Plan Step 4 + Hội đồng)*

1. **"Làm cá nhân trong 3–4 tháng, lấy đâu ra dữ liệu gán nhãn cho 6–8 ngôn ngữ?"**
   - *Trả lời ngắn:* Em **không** tự gán nhãn tay từ đầu cho 6–8 ngôn ngữ. Em kết hợp 2 tầng: *(1)* đánh giá từng mô-đun trên **public benchmarks có nhãn người sẵn** (`MKQA`, `BordIRLines`, `MEMERAG`, `WikiContradict`); *(2)* trên kho du lịch Wikipedia + Wikidata QID + Wikivoyage, em dùng **kiểm chứng tự nhiên mẫu nhỏ (`vi/en`) + tiêm xung đột có kiểm soát (*synthetic perturbation*) + tập đối chứng không mâu thuẫn** (tương tự chiến lược đã được chuẩn hóa ở `FaithEval`, `RAMDocs`).
2. **"Sao không dịch thẳng tài liệu hoặc câu hỏi sang tiếng Anh rồi dùng các công cụ EN mạnh cho đơn giản?"**
   - *Trả lời ngắn:* Dịch câu hỏi (`tRAG`) mất tri thức bản địa và sai tên riêng văn hóa (*Campanita del lugar* → *Tinkerbell* trong `CrossRAG`). Dịch tài liệu (`CrossRAG`) giúp sinh QA (`+2.2` đến `+5.0`), nhưng `STEMF` chứng minh dịch sang tiếng Anh **làm giảm kiểm chứng độ trung thực `1.5–5.4%` ở 8/9 cấu hình `DE/ES/FR`**. Vì vậy em giữ `CrossRAG / MiniCheck` làm baseline `B3` để đo trực tiếp đánh đổi trên dữ liệu du lịch thay vì giả định trước.
3. **"Đề tài có tiếng Việt, sao không dùng `ViRanker` hay `ViTravelRAG` của các nhóm Việt Nam?"**
   - *Trả lời ngắn:* `ViRanker` là cross-encoder đơn ngữ `vi–vi` — không thể chấm trực tiếp cặp truy vấn–tài liệu xuyên ngôn ngữ và gây lệch thang điểm nếu trộn với `BGE-Reranker-V2-M3` trong hệ 6–8 ngôn ngữ; nơi đăng là Springer LNNS (chưa đạt chuẩn Q1/A\*). `ViTravelRAG` là VQA ảnh (thuộc Hướng 2 đa phương thức của Cô), cũng đăng ở Springer LNNS và chưa xác nhận link tải dataset/code công khai.
4. **"Đã biết `InfoGap` nói NLI yếu và Elicit nói NLI không làm trọng tài sự thật được, sao vẫn dùng `mDeBERTa-v3-xnli`?"**
   - *Trả lời ngắn:* Có hai điểm tách bạch: *(i)* `InfoGap` thất bại khi bắt NLI **tự ghép cặp câu** từ 2 bài dài chưa căn chỉnh; em chạy `mDeBERTa-v3-xnli` **sau khi** Bước 2 đã ghép cặp mệnh đề bằng khử `hubness`, kèm quy tắc so khớp số liệu/niên đại. *(ii)* NLI chỉ đóng vai trò **tầng lọc gắn cờ ứng viên** (giảm chi phí gọi LLM), còn phân loại bản chất xung đột (*thật / cũ / khác phạm vi*) giao cho Tầng 2 (`Self-Think`) và hiển thị minh bạch cho du khách chứ không ép NLI làm trọng tài chân lý.
5. **"Tại sao không dùng đa tác tử tranh luận kiểu `MADAM-RAG` cho mạnh hơn?"**
   - *Trả lời ngắn:* `MADAM-RAG` tốn **`19–20` lượt gọi LLM mỗi truy vấn** (với trung bình 5.53 tài liệu, 3 vòng tranh luận) và mới thử trên QA ngắn tiếng Anh (`RAMDocs` EM max `34.4%`). Chi phí/độ trễ đó không thực tế cho Demo thuyết minh du lịch; em chỉ kế thừa tư duy xử lý độc lập từng nguồn và dùng lọc 2 tầng gọn hơn.
6. **"Chẳng có bộ dữ liệu chuẩn nào về thuyết minh du lịch đa ngôn ngữ đủ 3 trụ cột, vậy đề tài so sánh công bằng kiểu gì?"**
   - *Trả lời ngắn:* Đây chính là **khoảng trống nghiên cứu đã chứng minh** qua cả 4 trụ cột Elicit (Pillar A–D). Để đánh giá công bằng, em tách **Tầng A** (so sánh từng trụ cột trên đúng public benchmarks chuẩn cộng đồng đã dùng: `MKQA`, `BordIRLines`, `MEMERAG`, `WikiContradict`) và **Tầng B** (so sánh công bằng cùng kho Wikipedia/Wikivoyage giữa 4 baselines `B1–B4` và Ablation của pipeline đề xuất).

---

## Phụ lục. Bảng Kiểm Minh bạch Uy tín & Đính chính Metadata các Nguồn Mới từ Elicit

*(Các tài liệu đã có sẵn trong [`report/references.bib`](../report/references.bib) gồm 37 mục đã kiểm chứng không liệt kê lặp lại tại đây. Bảng này chỉ kiểm kê **các nguồn mới xuất hiện trong 4 truy vấn Elicit & file CSV** để sinh viên dễ tra cứu khi viết Đề cương.)*

| Tài liệu (Tác giả, Năm) | Trụ cột | Nơi công bố & Tầng uy tín | DOI / URL | Ghi chú sử dụng / Đính chính |
| :--- | :---: | :--- | :--- | :--- |
| Park & Lee (2025) — *Investigating Language Preference* (`DKM-RAG`) | A, C | **Findings of ACL 2025** · **`CORE A*`** (35 cites) | `aclanthology.org` (Findings ACL 2025) | **Nên đưa vào `references.bib`** khi viết Đề cương. |
| Wang, Adel et al. (2025) — *Lost in Multilinguality* | C | **ACL 2025 Main** · **`CORE A*`** (69 cites) | `aclanthology.org` (ACL 2025 Long) | **Nên đưa vào `references.bib`** khi viết Đề cương. |
| Sharma, Murray & Xiao (2025) — *Faux Polyglot* | C | **NAACL 2025** · **`CORE A*`** (19 cites) | `aclanthology.org` (NAACL 2025) | **Đính chính:** Elicit ghi 2024 (preprint); bản chính thức NAACL 2025. |
| Qi, Fernández & Bisazza (2023) — *Cross-Lingual Consistency* (`RankC`) | C | **EMNLP 2023 Main** · **`CORE A*`** (164 cites) | `aclanthology.org` (EMNLP 2023) | High-cite nền tảng cho bất nhất tri thức xuyên ngữ. |
| Sankararaman et al. (2024) — *Provenance* | B | **EMNLP 2024 Industry** · **`CORE A*`** (17 cites) | `arXiv:2411.01022` | NLI cross-encoder gọn nhẹ có xét ngữ cảnh truy vấn. |
| Zimmerman et al. (2024) — *RAGHalu* | B | **EMNLP 2024 Industry** · **`CORE A*`** (7 cites) | `2024.emnlp-industry.2` | Thiết kế 2 tầng *verifiable → supported*. |
| Kucia et al. (2025) — *Artistic Chatbot* | D | **ACM CIKM 2025 Demo** · **`CORE A`** | `10.1145/3746252.3761485` | Có code: `github.com/cinekucia/artistic-chatbot-cikm2025`. |
| Boukhers et al. (2026) — *FAIR Heritage KGs* | C, D | **ACM CIKM 2026** · **`CORE A`** | (Elicit: *Abstract only*) | Cần đọc toàn văn nếu dùng chi tiết. |
| Chirkova et al. (2024) — *RAG in Multilingual Settings* | A | **KnowLLM @ ACL 2024** · `[Workshop]` (67 cites) | `aclanthology.org` (KnowLLM 2024) | High-cite tham khảo thiết lập mRAG 13 ngôn ngữ. |
| Amiraz et al. (2025) — *The Cross-Lingual Cost* | A | **ArabicNLP 2025** · `[Workshop]` (8 cites) | `aclanthology.org` (ArabicNLP 2025) | Minh chứng bias AR–EN trên dữ liệu miền hẹp. |
| Chang et al. (2023) — *XFEVER* | C | **ROCLING 2023** · `[Conf]` (10 cites) | (Full text available) | Fact verification xuyên ngữ (ngoài RAG conflict). |
| Wei et al. (2024) — *CTourLLM / Cultour* | D | *Cluster Computing* · `[Domain Journal]` | `10.1007/s10586-024-05009-x` | Có GitHub `mrweiqk/Cultour`; lấy rubric `RRA`. |
| Jung & Joe (2025) — *DocentGemma / SC-Retriever* | D | *Applied Sciences* (MDPI) · `[Domain Journal]` | `10.3390/app15179398` | Quy mô bảo tàng Seoul thực tế lớn nhất trong CSV. |
| Clarizia et al. (2025) — *OB-RAG* | D | *IJSWIS* · `[Domain Journal]` | `10.4018/ijswis.392507` | Tham khảo ontology-based RAG di sản. |
| Tang et al. (2025) — *UGuideRAG* | D | ACM Conf 2025 · `[Domain Conf]` | `10.1145/3748636.3762712` | Có GitHub `tangjsysu/UGuideRAG` (citywalk). |
| Pratama & Maulidevi (2026) — *Bandung Multi-Agent* | D | IEEE ICAICTA 2026 · `[Domain Conf]` | `10.1109/ICAICTA72237.2026.11811765` | Tham khảo giám sát quy trình deterministic check. |
| Ahmed et al. (2025) — *Tourism RAG QA (Värmland)* | D | IEEE ICSTW 2025 · `[Domain Conf]` | `10.1109/ICSTW64639.2025.10962487` | 17 metric kiểm thử; lưu ý độ nhạy `temperature`. |
| Chang et al. (2024) — *Hakka Heritage Chatbot* | D | IEEE RASSE 2024 · `[Domain Conf]` | `10.1109/RASSE64357.2024.10773731` | Chỉ có abstract/usability, thiếu metric chi tiết. |
| Chao (2024) — *Nanliao Heritage Interpretation* | D | IEEE GCCE 2024 · `[Domain Conf]` | `10.1109/GCCE62371.2024.10760483` | Định tính với `Llama 3`, chưa có metric định lượng. |
| Lu & Wu (2026) — *Nanjing Paper-Cutting ICH QA* | D | ACM Conf 2026 · `[Domain Conf]` | `10.1145/3832928.3833023` | Đơn ngữ `zh`, 559 cặp QA tự xây. |
| Wang (2025) — *Hemudu Heritage Assistant* | D | ICIC 2025 · `[Domain Conf]` | `10.65286/icic.v21i3.52280` | Đa phương thức VQA (ngoài phạm vi văn bản). |
| Eka & Saari (2026) — *Kotta Cinna RAG* | D | CESSMUDS 2026 · `[Domain Conf]` | `10.64803/cessmuds.v2.173` | Sát kiến trúc: `BGE-M3` + `refusal gate` + citation. |
| Gokul, Tenneti et al. (2025) — *Context Validators* | B | **`arXiv:2504.00180` · `[Preprint]`** (12 cites) | `arxiv.org/abs/2504.00180` | Đánh dấu rõ là preprint khi trích dẫn. |
| Balasubramaniyam & Madushanka (2026) | A | **`arXiv` · `[Preprint]`** | (Elicit: full text available) | Case study Sinhala–Tamil (`BGE-M3` vs. dịch). |
| Karampinis et al. (2026) — *CultureBot* | D | **`arXiv:2610.16435` · `[Preprint]`** | `10.48550/arXiv.2610.16435` | 81.852 bản ghi SearchCulture + chuyên gia đánh giá. |
| Sun et al. (2024) — *ConRAG* | B | *J. Adv. Comput. Syst.* · `[Non-Q1 Proposal]` (24 cites) | (Elicit synthesis) | Chỉ lấy ý tưởng kiến trúc upstream, không lấy làm SOTA. |
| Phan et al. (2025) — *`GRACE` (Tiền lệ nhóm Cô Hậu)* | Liên hệ | **SoICT 2025** (Springer) · `[Lab Precedent]` | `10.1007/978-981-92-2587-3_30` | Học phong cách pipeline *training-free* & ablation của Cô. |
