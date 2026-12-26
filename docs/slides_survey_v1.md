# Slide Báo cáo Khảo sát Lần 1 — Nội dung Chi tiết, Speaker Notes & Bộ Câu hỏi Phòng thủ

- **Tệp PowerPoint tương ứng:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien.pptx)
- **Sinh viên:** Đỗ Trung Kiên (`23020085`, K68-IT1, Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN / VNU-UET)
- **GVHD:** Cô Nguyễn Thị Hậu (Bộ môn Các Hệ thống Thông tin, VNU-UET)
- **Ngày nộp / báo cáo:** 20/12/2026 · **Thời lượng trình bày dự kiến:** 10–12 phút (13 slide)

---

## Slide 1 — Trang bìa
- **Tiêu đề chính:** Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration
- **Tiêu đề tiếng Việt (dự kiến):** Hệ thống Truy xuất Tăng cường Sinh xuyên ngôn ngữ đáng tin cậy cho bài toán Thuyết minh Du lịch Đa ngôn ngữ
- **Phụ đề:** Báo cáo Kết quả Khảo sát Tài liệu & Đề xuất Hướng Nghiên cứu (Lần 1)
- **3 trụ cột (badges):** `1. Cross-lingual Retrieval` · `2. Evidence Alignment` · `3. Conflict Detection` · `Phạm vi: 7 ngôn ngữ`
- **Thông tin:** Sinh viên: Đỗ Trung Kiên (23020085 – K68-IT1) · GVHD: Cô Nguyễn Thị Hậu · Khoa CNTT – VNU-UET · 20/12/2026
- **Speaker Notes:**
  > *"Em chào cô ạ. Hôm nay em xin trình bày báo cáo kết quả khảo sát tài liệu lần 1 cho hướng đề tài Cross-lingual Tourism RAG mà em đã đăng ký với cô. Nội dung báo cáo gồm 4 phần: bối cảnh & quy trình khảo sát chuẩn A\*/A giai đoạn 2024–2026, phân tích ưu–nhược điểm theo 4 nhánh tài liệu, danh sách Public Datasets & đề xuất tập 7 ngôn ngữ, và cuối cùng là kiến trúc mô hình cùng kế hoạch thực nghiệm để xin ý kiến góp ý của cô trước khi chốt Đề cương chi tiết."*

---

## Slide 2 — Đặt vấn đề, Động lực & Phát biểu Bài toán
- **3 vấn đề thực tế có bằng chứng định lượng:**
  1. **Bất đối xứng tri thức bản địa (*Local Heroes*):** Trên Wikipedia đa ngữ, trung vị thông tin chung giữa bản Anh và Pháp chỉ đạt **35%**, Anh–Nga chỉ **23%** (`InfoGap`, EMNLP'24) — thông tin sâu về di sản địa phương thường chỉ nằm ở ngôn ngữ bản địa.
  2. **Mâu thuẫn nội tại & liên nguồn:** Ngay trong Wikipedia *đơn ngữ tiếng Anh*, **≥3.3%** sự kiện đã tự mâu thuẫn nhau (`WikiCollide`, EMNLP'25); khi hợp nhất nhiều phiên bản ngôn ngữ và cẩm nang du lịch (*Wikivoyage*), xung đột về niên đại, số liệu, giá vé càng rõ rệt.
  3. **RAG thông thường thiếu độ tin cậy:** LLM dễ *ảo giác*, thiên vị tiếng Anh và nếu hỏi trực tiếp "có mâu thuẫn không?" sẽ **báo động giả >50%** trên ngữ cảnh nhất quán (`WikiContradict`, NeurIPS'24).
- **Phát biểu bài toán:**
  - *Đầu vào:* Yêu cầu thuyết minh về địa điểm du lịch (POI) ở ngôn ngữ đích $L_t \in \mathcal{L}$ ($|\mathcal{L}|=7$) + kho tri thức du lịch đa ngôn ngữ $\mathcal{D}$.
  - *Đầu ra:* Bản thuyết minh bằng $L_t$ đảm bảo: **(1)** truy xuất đủ bằng chứng xuyên ngôn ngữ, **(2)** từng mệnh đề được căn chỉnh & gắn trích dẫn nguồn rõ ràng, **(3)** phát hiện và cảnh báo minh bạch các xung đột thông tin.
- **Speaker Notes:**
  > *"Điểm cốt lõi em rút ra khi tìm hiểu bài toán thuyết minh du lịch đa ngôn ngữ là dữ liệu du lịch không đồng đều giữa các ngôn ngữ: một di tích ở Việt Nam có thể rất chi tiết trên bản tiếng Việt nhưng rất sơ sài trên bản tiếng Nhật hay tiếng Đức. Vì vậy ta bắt buộc phải truy xuất xuyên ngôn ngữ. Nhưng khi gom bằng chứng từ nhiều ngôn ngữ, một vấn đề mới xuất hiện là các nguồn tự mâu thuẫn nhau — như năm xây dựng hay quy mô công trình. Do đó 3 trụ cột Cross-lingual Retrieval, Evidence Alignment và Conflict Detection không thể làm rời rạc mà phải nối thành một chuỗi nhân quả duy nhất."*

---

## Slide 3 — Quy trình Khảo sát 2 Tầng & Kiểm chứng Nguồn
- **Phễu sàng lọc (tuân thủ tiêu chuẩn GVHD):**
  - **Bước 1 — Quét diện rộng (Tầng 1):** **40 bài báo ứng viên** qua 4 nhánh + **16 bộ dữ liệu/corpus công khai** (ACL Anthology, CrossRef, arXiv, HuggingFace, GitHub).
  - **Bước 2 — Lọc cốt lõi (A\*/A, 2024–2026):** Giữ **19 bài cốt lõi** (**100% CORE A\*/A**: ACL, EMNLP, EACL, SIGIR, NeurIPS, CVPR; **18/19 bài từ 2024–2026** + 1 benchmark nền tảng 2023 `ALCE`).
  - **Bước 3 — Đọc sâu toàn văn (Tầng 2):** Tải và trích xuất chi tiết **8 file PDF open-access (191 trang)** để lấy đúng công thức, bảng ablation, hyperparameter và hạn chế gốc.
- **Kiểm chứng học thuật:** **32/32 mục BibTeX** được truy xuất trực tiếp từ ACL Anthology / CrossRef / arXiv API, đồng bộ 1-1 với tài liệu khảo sát.
- **Speaker Notes:**
  > *"Để đảm bảo chất lượng nguồn đúng yêu cầu của cô, em áp dụng quy trình khảo sát 2 tầng trên 4 nhánh nghiên cứu. Từ 40 bài ứng viên, em lọc giữ 19 bài hoàn toàn thuộc hội nghị A\*/A (trong đó 18 bài xuất bản giai đoạn 2024–2026), ưu tiên những bài có công khai mã nguồn và bộ dữ liệu. Từ 19 bài này, em tải toàn văn 8 bài PDF cốt lõi nhất để đọc kỹ công thức và bảng phân tích lỗi, nhờ đó phát hiện được nhiều chi tiết quan trọng không hề xuất hiện trong phần abstract."*

---

## Slide 4 — Nhánh 1: Cross-lingual Retrieval & Multilingual RAG
- **Bảng so sánh Ưu – Nhược điểm (5 bài CORE A\*/A):**
  1. `BGE-M3` (Findings ACL'24, A\*): Hybrid Dense+Sparse+Multi-vec, 100+ ngôn ngữ (có `vi`), 8K token · **Ưu:** Vượt model 7B, giữ đúng tên địa danh riêng · **Nhược:** Sparse yếu khi khác hệ chữ viết; vẫn thiên ngôn ngữ truy vấn.
  2. `LAURA` (ACL'26 Main, A\*): Ước lượng cận trên Oracle + fine-tune listwise reranker theo *generative utility* (`BGE-Reranker-V2-M3`, `Qwen3-Reranker-0.6B`), metric `PEER` · **Ưu:** Chẩn đoán và giảm bias ngôn ngữ rõ rệt · **Nhược:** Xây nhãn utility tốn suy luận đa-LLM; thiếu `vi`.
  3. `XRAG` (Findings EMNLP'25, A\*): Benchmark thời sự 2024 tách lỗi truy xuất & sinh (5 ngôn ngữ `en, ar, zh, de, es`) · **Ưu:** Chống rò rỉ dữ liệu · **Nhược:** Không có `vi`/Đông Nam Á; thiếu alignment/conflict.
  4. `BordIRLines` (Findings ACL'25, A\*): 5 chế độ IR (`no_ir`, `qlang`, `en_only`, `qlang+en`, `rel_langs`) trên 49 ngôn ngữ (có `vi`), đo `CS`, `ΔCS`, `nr/cr` · **Ưu:** Chứng minh truy xuất đa ngữ (`rel_langs`) nhất quán nhất · **Nhược:** Chỉ tranh chấp lãnh thổ & giải thích viết bằng tiếng Anh.
  5. `CrossRAG` (Findings EACL'26, A): So sánh `monoRAG`, `tRAG`, `MultiRAG`, `CrossRAG` (dịch đoạn sang EN pivot) trên MKQA/MLQA/XOR-TyDi · **Ưu:** Định lượng rõ đánh đổi dịch vs. không dịch · **Nhược:** Dịch top-$k$ dễ làm méo danh từ văn hóa–du lịch.
- **Phát hiện đắt giá (Tầng 2):** Reranker mặc định dồn **>70% top-5** vào EN + ngôn ngữ truy vấn, thua Oracle **14.7–16.4 điểm** (`LAURA`, Table 1); `BGE-M3` thiên ngôn ngữ truy vấn **1.64×** còn OpenAI embedding thiên EN **1.72×** (`BordIRLines`, Sec. 6.1).
- **Speaker Notes:**
  > *"Ở nhánh 1, em tìm thấy một nút cổ chai rất rõ: ngay cả khi retriever đã kéo được bằng chứng đúng từ nhiều ngôn ngữ, bước reranker mặc định như BGE-Reranker-V2-M3 lại dồn hơn 70% top-5 về tiếng Anh và ngôn ngữ truy vấn, làm tụt tới 15–16 điểm so với cận trên Oracle theo nghiên cứu ACL 2026 LAURA. Điều này gợi ý trực tiếp cho mô hình đề xuất của em: cần cơ chế xếp hạng lại cân bằng ngôn ngữ (language-balanced reranking) và đo sự công bằng bằng độ đo PEER."*

---

## Slide 5 — Nhánh 2: Evidence Alignment & Citation / Attribution trong RAG
- **Bảng so sánh Ưu – Nhược điểm (5 bài CORE A\*/A):**
  1. `ALCE` (EMNLP'23 Main, A\*): Chuẩn hóa **Citation Recall & Precision** + AutoAIS (`TRUE-11B`) · **Ưu:** Khung đánh giá trích dẫn chuẩn mực · **Nhược:** Chỉ tiếng Anh; verifier 11B nặng; ~50% câu ELI5 vẫn thiếu căn cứ.
  2. `MiniCheck` (EMNLP'24 Main, A\*): Tổng hợp tương phản C2D/D2C + ANLI → verifier gọn 355M–770M ngang GPT-4 (**74.7% vs. 75.3% BAcc**, rẻ hơn >400×) · **Ưu:** Nhanh, nhẹ, có bộ `LLM-AggreFact` · **Nhược:** Chỉ tiếng Anh; **gộp bỏ hoàn toàn lớp `Contradiction`** (Footnote 2).
  3. `Attribute First, then Generate` (ACL'24 Main, A\*): Tách 3 bước *Select spans → Plan → Generate* · **Ưu:** Trích dẫn tinh cấp câu/cụm, giảm ~50% thời gian kiểm chứng của người dùng · **Nhược:** Chỉ tiếng Anh; nhạy với lỗi ở bước chọn span.
  4. `MEMERAG` (ACL'25 Main, A\*): Bộ dữ liệu gán nhãn người bản ngữ cấp câu cho RAG đa ngữ (2.322 câu, `en, fr, de, es, hi`) · **Ưu:** Public benchmark chất lượng cao nối với MIRACL · **Nhược:** Chỉ *within-language* (cùng ngôn ngữ), thiếu `vi`/CJK.
  5. `STEMF` (Findings EACL'26, A): Tự huấn luyện verifier đa ngữ 2B–9B bằng *Indirect Corruption* + LoRA **50% tầng giữa** · **Ưu:** Đạt **78.5% BAcc** vượt `MiniCheck-7B` (76.1%) và gần `Qwen2.5-72B` (80.0%) · **Nhược:** Chưa kiểm thử xuyên ngôn ngữ (nguồn $L_s$ → thuyết minh $L_t$).
- **Phát hiện đắt giá (Tầng 2):** Dịch sang tiếng Anh trước khi kiểm chứng trung thực làm **giảm -1.8% đến -5.4% BAcc** ở ngôn ngữ trung/cao tài nguyên (`STEMF`, Table 4); và `MiniCheck` bỏ qua nhãn mâu thuẫn → **cần tách biệt Alignment (Trụ cột 2) với Conflict Detection (Trụ cột 3)**.
- **Speaker Notes:**
  > *"Ở nhánh 2, một câu hỏi thực tế hay gặp là: sao không dịch hết sang tiếng Anh rồi dùng MiniCheck chấm cho nhanh? Đọc toàn văn bài STEMF (EACL 2026) cho thấy chiến lược dịch sang tiếng Anh thực tế làm tụt từ 1.8 đến 5.4 điểm Balanced Accuracy trên các ngôn ngữ trung và cao tài nguyên do sai lệch dịch thuật. Ngoài ra, MiniCheck chủ động bỏ lớp Contradiction nên không thể thay thế Trụ cột 3. Vì vậy hướng đi hợp lý là thiết kế sinh theo kiểu Attribute First (lọc bằng chứng trước khi sinh) kết hợp verifier đa ngữ trực tiếp."*

---

## Slide 6 — Nhánh 3: Knowledge Conflict Detection & Resolution trong RAG
- **Bảng so sánh Ưu – Nhược điểm (5 bài CORE A\*/A):**
  1. `Knowledge Conflicts Survey` (EMNLP'24 Main, A\*): Chuẩn hóa 3 loại xung đột (*Context-Memory, Inter-Context, Intra-Memory*) · **Ưu:** Hệ thuật ngữ chuẩn · **Nhược:** Chỉ tổng hợp benchmark đơn ngữ tiếng Anh.
  2. `WikiContradict` (NeurIPS'24 D&B, A\*): 253 ca xung đột thực Wikipedia (**64% Explicit, 36% Implicit**) + LLM-judge `WikiContradictEval` (F1 80.4–82.5) · **Ưu:** Sát dữ liệu di sản/lịch sử thực tế · **Nhược:** Đơn ngữ tiếng Anh, QA ngắn.
  3. `FaithfulRAG` (ACL'25 Main, A\*): *Self-Fact Mining → Contextual Alignment → Self-Think* có cấu trúc · **Ưu:** Giảm đồng thời lỗi bám trí nhớ (**-6.8%**) & hiểu sai ngữ cảnh (**-1.6%**), tăng cả khi không xung đột (+1.3–1.4%) · **Nhược:** Chỉ xử lý *context-memory* đơn ngữ tiếng Anh.
  4. `CLAIRE & WikiCollide` (EMNLP'25 Main, A\*): Phát hiện mâu thuẫn quy mô kho Wikipedia (955 mệnh đề) · **Ưu:** Chứng minh **≥3.3%** sự kiện Wikipedia tự mâu thuẫn · **Nhược:** Chỉ tiếng Anh; agent lặp nhiều vòng tốn chi phí; dense retriever hay hụt mâu thuẫn số/ngày.
  5. `InfoGap` (EMNLP'24 Main, A\*): `X-FACTALIGN` (`LaBSE` + đồ thị đoạn MaxSim + **hiệu chỉnh hubness**) + `X-FACTMATCH` trên Wikipedia `en/fr/ru` · **Ưu:** Khắc phục lỗi ghép nhầm thực thể trùng tên, F1 **0.78–0.90** · **Nhược:** Miền tiểu sử, mới dừng ở phát hiện thiếu hụt chưa tích hợp RAG.
- **3 cảnh báo thực nghiệm sống còn (Tầng 2):**
  - Prompt LLM trực tiếp **báo động giả >50%** trên cặp không xung đột (`GPT-4`: chỉ đúng **44%**, `Llama-3-70B`: **48%** — `WikiContradict`, Sec. 4).
  - NLI xuyên ngữ thuần (`nli-roberta-base`) **thua cả Random ở 3/4 chiều** (`0.27–0.52` vs. `0.35–0.62` — `InfoGap`, Table 2).
  - Dùng **Naive CoT** trên ngữ cảnh xung đột làm tụt **-17.1 điểm** (`FaithfulRAG`, Table 3).
- **Speaker Notes:**
  > *"Nhánh 3 mang lại 3 cảnh báo thực nghiệm cực kỳ quan trọng giúp em tránh những cách làm ngây thơ. Thứ nhất, bài WikiContradict chứng minh nếu chỉ prompt thẳng LLM hỏi 'hai đoạn có mâu thuẫn không', GPT-4 tự bịa mâu thuẫn ở hơn 50% cặp hoàn toàn nhất quán! Thứ hai, bài InfoGap cho thấy dùng NLI xuyên ngữ thuần mà không căn chỉnh mệnh đề hiệu chỉnh hubness sẽ thua cả đoán ngẫu nhiên. Thứ ba, FaithfulRAG chứng minh Naive CoT làm tụt tới 17.1 điểm. Do đó mô hình của em phải dùng phát hiện xung đột 2 tầng và bắt buộc đánh giá thêm trên tập đối chứng không xung đột để kiểm soát tỷ lệ báo động giả."*

---

## Slide 7 — Nhánh 4: Tourism & Cultural Heritage RAG
- **Bảng so sánh Ưu – Nhược điểm (4 bài CORE A\* 2025–2026):**
  1. `M4-RAG` (CVPR'26, A\*): >80K VQA văn hóa/địa danh + ~530K bài Wikipedia tách chunk **theo đề mục (heading-aware)** trên 42 ngôn ngữ · **Ưu:** Mở mã nguồn & dữ liệu lớn · **Nhược:** VQA trắc nghiệm ngắn; **không có `vi` và `de`**; thiếu citation & conflict.
  2. `TP-RAG` (EMNLP'25 Main, A\*): 85.575 POI thực (30 thành phố TQ) + `EvoRAG` · **Ưu:** Chứng minh **tài liệu du lịch mâu thuẫn/nhiễu phá hỏng naive RAG** · **Nhược:** Lập lịch trình đơn ngữ; hòa giải ngầm, không cảnh báo nguồn.
  3. `SynthTRIPs` (SIGIR'25, A\*): Kho POI trích từ **Wikivoyage** (200 TP châu Âu) + kiểm chứng KB · **Ưu:** Tiền lệ SIGIR công nhận Wikivoyage; chỉ ra **đánh đổi giữa độ sinh động và độ bám nguồn** · **Nhược:** Chỉ tiếng Anh, sinh truy vấn gợi ý.
  4. `C³` (EMNLP'25 Main, A\*): Kiểm chứng **Completeness + Consistency** (MDP-CoT) cho di sản văn hóa (`CulTi`, `TimeTravel`) · **Ưu:** Vượt prompting trực tiếp +19.5% R@1 · **Nhược:** Tăng cường ảnh–chữ đơn/song ngữ, chưa có thuyết minh xuyên ngữ.
- **4 Khoảng trống đặc thù Miền Du lịch:** (1) Tập trung lập lịch/VQA ngắn, thiếu **thuyết minh dài đa ngữ**; (2) Đứt gãy đơn ngữ EN/ZH & **bằng chứng phi-Anh làm model lớn tụt tới -32.4%** (`M4-RAG`, Sec. 4.4); (3) Chưa có căn chỉnh trích dẫn xuyên ngữ cấp mệnh đề; (4) Chưa có phát hiện & minh bạch hóa xung đột liên nguồn/xuyên ngôn ngữ.
- **Speaker Notes:**
  > *"Cuối cùng ở nhánh miền du lịch và di sản văn hóa, 4 bài báo A\* mới nhất giai đoạn 2025–2026 đều khẳng định tính cấp thiết của đề tài: TP-RAG cho thấy tài liệu du lịch thực có nhiều nhiễu và mâu thuẫn, SynthTRIPs xác nhận Wikivoyage là nguồn mở đáng tin cậy và chỉ ra đánh đổi giữa văn phong sinh động với độ trung thực, còn M4-RAG phát hiện khi đưa ngữ cảnh văn hóa không phải tiếng Anh vào mô hình lớn, hiệu năng có thể sụt tới 32.4%. Tuy nhiên chưa có hệ thống nào giải trọn bài toán thuyết minh du lịch dài đa ngôn ngữ tích hợp cả 3 trụ cột."*

---

## Slide 8 — Tổng hợp Khoảng trống Nghiên cứu & 3 Câu hỏi Nghiên cứu (RQs)
- **4 Research Gaps → 3 Research Questions gắn 1-1 với 3 trụ cột:**
  - **RQ1 (Cross-lingual Retrieval & Language Fairness):** Chiến lược truy xuất lai (`BGE-M3` Dense+Sparse) kết hợp xếp hạng lại cân bằng ngôn ngữ cải thiện độ phủ (`Recall@k`, `nDCG@k`) và giảm thiên lệch ngôn ngữ (`PEER`, `nr/cr`) ra sao so với `qlang`, `tRAG` và reranker mặc định?
  - **RQ2 (Cross-lingual Evidence Alignment & Grounded Narration):** Căn chỉnh mệnh đề xuyên ngôn ngữ (hiệu chỉnh hubness kiểu `X-FACTALIGN`) + sinh theo quy trình *Select-Verify-Narrate* cải thiện `Faithfulness (BAcc)` và `Citation P/R/F1` như thế nào so với RAG trích dẫn thông thường và baseline dịch sang tiếng Anh (`Translate-to-EN + MiniCheck`)?
  - **RQ3 (Cross-lingual Conflict Detection & Trustworthy Disclosure):** Kiến trúc phát hiện xung đột 2 tầng (bộ lọc NLI/căn chỉnh mệnh đề + xác minh cấu trúc kiểu `Self-Think`) phát hiện xung đột `Explicit`/`Implicit` và kiểm soát **False Positive Rate** trên ngữ cảnh nhất quán tốt hơn bao nhiêu so với prompting LLM trực tiếp?
- **Speaker Notes:**
  > *"Từ 4 khoảng trống giao thoa giữa các nhánh, em rút ra đúng 3 câu hỏi nghiên cứu tương ứng 1-1 với 3 trụ cột kỹ thuật. Điểm em đặc biệt chú trọng là mỗi câu hỏi nghiên cứu đều gắn với một bộ độ đo định lượng chuẩn và một bộ dữ liệu công khai để so sánh công bằng, tránh tình trạng đặt câu hỏi quá rộng khó kiểm chứng."*

---

## Slide 9 — Public Datasets So sánh & Kiểm chứng Nguồn Du lịch
- **Tầng A — Public Benchmarks công khai để so sánh đánh giá (đáp ứng yêu cầu GVHD):**
  - *Trụ cột 1:* **`BordIRLines`** (ACL'25, MIT, 49 langs có `vi`) + tập con **`MKQA`** (TACL'21, CC BY-SA 3.0, 26 langs có `vi`).
  - *Trụ cột 2:* **`MEMERAG`** (ACL'25, 2.322 câu gán nhãn người bản ngữ, `en/fr/de/es/hi`).
  - *Trụ cột 3:* **`WikiContradict`** (NeurIPS'24, MIT, 253 ca xung đột thực Wikipedia + cặp *conflict-free*) + tham chiếu **`FaithEval`** (ICLR'25, Apache-2.0).
- **Tầng B — Kiểm chứng thực tế Nguồn Du lịch Mở (Biểu đồ so sánh Wikipedia vs. Wikivoyage):**
  - *Phát hiện quan trọng:* **Không thể chỉ dùng Wikivoyage** vì tiếng Việt (`~1.590` bài) và tiếng Nhật (`~1.830` bài) quá thưa, còn **tiếng Hàn (`ko`) chưa có bản Wikivoyage độc lập (0 bài)**!
  - *Giải pháp xây **`WikiTour-Conflict`** (tái lập 100%):* Dùng **Multilingual Wikipedia (`CC BY-SA 4.0`) + Wikidata QID (`CC0 1.0`, lọc 150–250 di sản UNESCO & POI)** làm xương sống chính, tách chunk **theo đề mục** (`M4-RAG`), chồng thêm **Wikivoyage** (nếu có) để tạo ngữ liệu du lịch giàu phong cách và phát sinh xung đột liên nguồn tự nhiên.
- **Speaker Notes:**
  > *"Để đáp ứng yêu cầu bắt buộc của cô về bộ dữ liệu công khai phục vụ so sánh đánh giá, em thiết kế chiến lược dữ liệu 2 tầng. Ở Tầng A, mỗi trụ cột đều được kiểm định độc lập trên một public benchmark hạng A\* gồm BordIRLines/MKQA, MEMERAG và WikiContradict. Ở Tầng B là tập đánh giá miền du lịch 7 ngôn ngữ. Một phát hiện thực tế rất đáng giá ở bước khảo sát dữ liệu là Wikivoyage không đủ phủ đều đa ngữ — tiếng Việt chỉ có ~1.590 bài còn tiếng Hàn là 0 bài — nên bắt buộc lấy Wikipedia + Wikidata QID làm xương sống và dùng Wikivoyage làm lớp bổ trợ."*

---

## Slide 10 — Đề xuất Phạm vi 7 Ngôn ngữ (Chốt Phương án 1)
- **Tập 7 ngôn ngữ đề xuất:** **`en, vi, zh, ja, ko, fr, de`**
- **Bảng tiêu chí khoa học (trả lời câu hỏi "Tại sao chọn 7 ngôn ngữ này?"):**
  - *Đa dạng ngữ hệ & 4 hệ chữ viết:* Latin (`en, vi, fr, de`), Hanzi (`zh`), Kanji/Kana (`ja`), Hangul (`ko`).
  - *Phân tầng tài nguyên:* High-resource (`en, fr, de, zh, ja`) và Mid-resource (`vi, ko`) để phân tích khoảng cách xuyên ngữ (*cross-lingual gap*).
  - *Gắn trực tiếp bài toán Du lịch Việt Nam & Quốc tế:* Phủ đúng các thị trường khách du lịch quốc tế hàng đầu đến Việt Nam (`ko, zh, ja, en, fr, de`) + tiếng Việt bản địa (`vi`) giúp tự kiểm chứng chất lượng định tính sâu.
  - *Độ phủ dữ liệu & Public Benchmark mạnh:* 7/7 ngôn ngữ có ≥690K bài Wikipedia (`vi`: 1.31M, `ko`: 690K, `ja`: 1.53M, `zh`: 1.57M, `fr`: 2.79M, `de`: 3.17M, `en`: 7.28M); chồng lấp **7/7 MKQA**, **6/7 MIRACL/NoMIRACL**, **3/7 MEMERAG**, **6/7 BordIRLines**.
- **Speaker Notes:**
  > *"Trong phạm vi 6–8 ngôn ngữ cô định hướng, em đề xuất chốt 7 ngôn ngữ gồm Anh, Việt, Trung, Nhật, Hàn, Pháp, Đức. Bộ 7 ngôn ngữ này vừa phản ánh sát thực tế các thị trường du lịch lớn tại Việt Nam, vừa đảm bảo 4 hệ chữ viết khác nhau để kiểm thử thực sự năng lực xuyên ngôn ngữ chứ không chỉ ăn may trùng từ vựng Latin. Về dữ liệu, cả 7 ngôn ngữ đều có từ gần 700 nghìn đến hơn 7 triệu bài Wikipedia và chồng lấp rất cao với các benchmark công khai đã chọn."*

---

## Slide 11 — Hướng Mô hình Đề xuất (Unified 3-Pillar Pipeline)
- **Sơ đồ kiến trúc 4 bước khép kín (mỗi mô-đun vá đúng 1 nhược điểm đã phân tích):**
  1. **Trụ cột 1 — Hybrid Cross-lingual Retrieval & Language-Balanced Reranking:**
     - `BGE-M3` (Dense+Sparse) trên corpus tách theo đề mục → `BGE-Reranker-V2-M3` / `Qwen3-Reranker-0.6B` kèm phân tầng cân bằng ngôn ngữ (lấy cảm hứng Stage-1 `LAURA`, và mở hướng fine-tune listwise nhẹ trên Kaggle/Colab) → *vá bias >70% của reranker mặc định*.
  2. **Bước nối — Atomic Fact Decomposition & Hubness-Corrected Alignment:**
     - Tách mệnh đề nguyên tử cấp đoạn + ghép cặp xuyên ngôn ngữ hiệu chỉnh hubness $D(e_i, f_j) = d(e_i, f_j) - \text{hubness}(f_j)$ (`InfoGap`) → *vá lỗi NLI thuần thua Random & ghép nhầm thực thể trùng tên POI*.
  3. **Trụ cột 3 — Two-Stage Cross-lingual Conflict Detection:**
     - Tầng 1: Bộ lọc ứng viên mâu thuẫn (`mDeBERTa-v3-multilingual-NLI` + bộ kiểm tra số liệu/niên đại) → Tầng 2: Xác minh có cấu trúc kiểu `Self-Think` (`FaithfulRAG`) → *vá lỗi báo động giả >50% (`WikiContradict`) và lỗi Naive CoT tụt -17.1 điểm*.
  4. **Trụ cột 2 — Select-Verify-Narrate & Post-Generation Audit:**
     - Sinh thuyết minh theo kiểu *Attribute First* (`[doc_id]` gắn từ bằng chứng đã lọc + cảnh báo minh bạch các điểm mâu thuẫn) → Hậu kiểm độ trung thực đa ngữ trực tiếp theo rubric `STEMF/FineSurE` (mở hướng QLoRA 50% tầng giữa trên Kaggle/Colab nếu cần).
- **Speaker Notes:**
  > *"Đây là kiến trúc tổng thể mà em đề xuất để nối 3 trụ cột thành một pipeline khép kín. Điểm mạnh của thiết kế này là mọi thành phần đều xuất phát trực tiếp từ nhược điểm của các nghiên cứu trước: dùng Language-Balanced Reranking để xử lý thiên vị 70% của LAURA, dùng hiệu chỉnh hubness của InfoGap để tránh ghép nhầm khi các đoạn đều lặp tên cùng một địa danh, dùng phát hiện xung đột 2 tầng để chặn tỷ lệ báo động giả hơn 50% của WikiContradict, và dùng quy trình Select-Verify-Narrate theo Attribute First để bản thuyết minh luôn gắn nguồn chặt và minh bạch khi có mâu thuẫn."*

---

## Slide 12 — Kế hoạch Thực nghiệm, So sánh Baseline & Định hướng Demo
- **Thiết kế Tập đánh giá `WikiTour-Conflict` (chống rò rỉ dữ liệu):** Tách rõ `pilot` (15 mẫu) / `dev` (60 mẫu) / `test` (280 mẫu = 40 POI × 7 ngôn ngữ), gồm 3 lát cắt: **Xung đột có kiểm soát** (4 loại: Niên đại, Số liệu, Thực thể, Xung đột ẩn — có ground-truth 100%), **Xung đột tự nhiên** (40–60 ca kiểm duyệt tay `vi/en`), và **Đối chứng không xung đột (*Conflict-Free*)** đo False Positive Rate.
- **Ma trận Baselines & Ablation Study:**
  - *Baselines:* `B0` No-RAG · `B1` Monolingual RAG (`qlang`) · `B2` Translate-Test (`tRAG`) · `B3` Standard Cross-lingual RAG (`BGE-M3` + vanilla rerank + inline cite) · `B4` `Translate-to-EN + MiniCheck` · `B5` Direct LLM Conflict Prompting.
  - *Ablations:* Full System lần lượt bỏ (1) Language-Balanced Rerank, (2) Hubness-Corrected Alignment, (3) Tầng lọc Conflict 2 tầng.
  - *Đa backbone (Backbone-agnostic):* Đánh giá trên cả **LLM API** (Gemini / OpenRouter) và **LLM mã nguồn mở 7B–8B** (`Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`) chạy trên **Kaggle / Colab** (kèm nhánh mở fine-tune nhẹ 1 mô-đun reranker/verifier nếu kết quả baseline cho thấy dư địa cải thiện rõ rệt).
- **Độ đo (Metrics):** `Recall@k`, `nDCG@k`, `PEER`, `nr/cr` (RQ1) · `Citation P/R/F1`, `Faithfulness BAcc`, `OpenLID` (RQ2) · `Conflict P/R/Macro-F1`, `False Positive Rate` trên tập *conflict-free*, `Correct/PC/IC` (RQ3).
- **Định hướng Demo (Hạn ~03–04/2027):** Ứng dụng web tối giản trực quan hóa 3 trụ cột: chọn POI & ngôn ngữ đích (7 ngôn ngữ) → hiển thị bản thuyết minh có **highlight dẫn chứng xuyên ngôn ngữ khi hover `[doc]`**, **bảng cảnh báo xung đột giữa các bản ngôn ngữ**, và nút so sánh *Baseline RAG vs. Hệ thống Đề xuất*.
- **Speaker Notes:**
  > *"Về kế hoạch thực nghiệm, em thiết kế đầy đủ 6 baseline đối chứng cộng với nghiên cứu loại trừ Ablation Study để chứng minh đóng góp thực sự của từng trụ cột, chạy đối chứng trên cả API LLM lẫn mô hình mã nguồn mở 7B–8B trên Kaggle/Colab để đảm bảo kết quả không phụ thuộc vào một mô hình duy nhất. Tập đánh giá du lịch cũng bắt buộc có lát cắt không xung đột để đo tỷ lệ báo động giả. Song song, phần Demo dự kiến sau 3–4 tháng sẽ tập trung trực quan hóa rõ nguồn trích dẫn xuyên ngữ và cảnh báo xung đột thay vì làm giao diện rườm rà."*

---

## Slide 13 — Lộ trình Thực hiện (12/2026 – 04/2027) & Câu hỏi Xin ý kiến GVHD
- **Timeline tổng thể (20 giờ/tuần):**
  - *Tuần 1 (20–22/12/2026):* Tiếp thu góp ý Slide lần 1 → Hoàn thiện & nộp **Đề cương chi tiết** (`Scope Freeze`).
  - *Tháng 01/2027 (Tuần 2–5):* Dựng Public Benchmarks (`BordIRLines`, `MEMERAG`, `WikiContradict`), thu thập `WikiTour-Conflict` (7 ngôn ngữ), cài đặt & đo các Baselines (`pilot → dev`).
  - *Tháng 02/2027 (Tuần 6–9):* Phát triển trọn vẹn 3 trụ cột + chạy thực nghiệm chính, Ablation Study & nhánh đối chứng đa backbone / fine-tune nhẹ trên Kaggle/Colab.
  - *Tháng 03–04/2027 (Tuần 10–16):* Error Analysis theo nhóm ngôn ngữ & loại xung đột, hoàn thiện & **nộp Demo**, viết báo cáo LaTeX/Overleaf, rà soát trích dẫn và luyện bảo vệ.
- **5 Câu hỏi Xin ý kiến Cô Nguyễn Thị Hậu:**
  1. Biểu mẫu **Đề cương chi tiết** của Bộ môn/Khoa và thời điểm gửi cô duyệt bản nháp trước hạn nộp (~22/12)?
  2. Bộ **7 ngôn ngữ** (`en, vi, zh, ja, ko, fr, de`) và chiến lược **Public Benchmarks + `WikiTour-Conflict`** đã phù hợp với kỳ vọng của cô chưa?
  3. Với kiến trúc 3 trụ cột, cô thấy nên ưu tiên **hoàn thiện vững pipeline không train + đối chứng đa backbone** trước hay đưa **fine-tune nhẹ 1 mô-đun (reranker/verifier)** thành yêu cầu bắt buộc ngay trong Đề cương?
  4. Mức độ **đánh giá thủ công (Human Evaluation)** trên mẫu tiếng Việt/Anh và tiêu chí chấm sản phẩm **Demo** sau 3–4 tháng cô mong muốn ở mức nào?
  5. Chốt **lịch họp báo cáo tiến độ hàng tuần** cố định với cô.
- **Speaker Notes:**
  > *"Trên đây là lộ trình dự kiến từ giờ tới tháng 4/2027 với quỹ thời gian cam kết 20 giờ/tuần. Cuối cùng, em có 5 câu hỏi ngắn muốn xin ý kiến định hướng của cô, đặc biệt là việc chốt bộ 7 ngôn ngữ, tỷ trọng giữa public benchmark với tập du lịch và mức độ fine-tune mong muốn để em hoàn thiện ngay Đề cương chi tiết trong tuần tới. Em cảm ơn cô đã lắng nghe ạ!"*

---

## Phụ lục: 5 Câu hỏi Phản biện Nhanh Cô Có thể Hỏi (Defense Prep)
1. *"Tại sao em chỉ có 1 bài 2023 (`ALCE`) trong 19 bài cốt lõi?"* → `ALCE` (EMNLP'23 Main A\*) là bài định nghĩa chuẩn bộ đôi metric `Citation Precision / Recall` mà hầu hết các bài 2024–2026 đều kế thừa; 18/19 bài còn lại đều thuộc giai đoạn 2024–2026 và 100% là hội nghị A\*/A.
2. *"Không có bài tạp chí Q1/Q2 nào sao?"* → Trong mảng RAG/LLM phát triển cực nhanh 2024–2026, các đột phá lõi về *Cross-lingual RAG, Attribution, Conflict* đều xuất bản đầu tiên ở hội nghị CORE A\* (ACL, EMNLP, NeurIPS, ICLR, SIGIR, CVPR); các benchmark nền tảng như `MIRACL` (TACL 2023) và `MKQA` (TACL 2021) là tạp chí Q1 hàng đầu ngành NLP, và em có thể bổ sung thêm 1–2 bài tạp chí Q1 mảng du lịch/IR (như *ACM TOIS* / *IPM*) vào Chương Tổng quan nếu cô thấy cần.
3. *"Sao không dịch hết dữ liệu sang tiếng Anh cho đơn giản?"* → Dẫn 2 bằng chứng thực nghiệm trực tiếp: `CrossRAG` (EACL'26) chỉ ra `tRAG` mất tri thức địa phương, còn `STEMF` (EACL'26, Table 4) chứng minh dịch sang tiếng Anh làm giảm `-1.8%` đến `-5.4%` BAcc trên ngôn ngữ trung/cao tài nguyên; hơn nữa em vẫn đưa `tRAG` và `Translate-to-EN + MiniCheck` làm baseline để chứng minh bằng số liệu trên chính tập du lịch.
4. *"Đánh giá bằng LLM-as-a-Judge có sợ thiên vị không?"* → Đúng là có rủi ro bias (như `WikiContradict` Table 4 đã chỉ ra `Llama-3-70B` judge hơi đánh giá cao `Mistral-7B`), nên em không dựa hoàn toàn vào LLM-Judge: (i) dùng chỉ số khách quan ở Trụ cột 1 (`Recall@k`, `nDCG@k`, `PEER`), (ii) hiệu chuẩn verifier trên nhãn người bản ngữ của `MEMERAG` và `WikiContradict`, (iii) dùng tập xung đột có kiểm soát có ground-truth 100%, và (iv) kiểm duyệt định tính thủ công trên mẫu tiếng Việt/Anh.
5. *"Em làm 1 mình có kịp cả 3 trụ cột lẫn Demo trong 3–4 tháng không?"* → Kịp vì 3 trụ cột được thiết kế thành **1 pipeline mô-đun thống nhất** (tái sử dụng chung đầu ra tách mệnh đề và căn chỉnh vector giữa Trụ cột 2 & 3), sử dụng các mô hình mở nhỏ gọn và hạ tầng Kaggle/Colab + API có cache; lịch mốc đóng băng kết quả trước hạn Demo 2–3 tuần để đủ thời gian làm Demo gọn và viết báo cáo.
