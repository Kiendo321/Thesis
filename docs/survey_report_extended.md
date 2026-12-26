# Báo cáo Khảo sát Tài liệu & Dữ liệu — Bản Mở rộng Toàn diện (`0 → 1 → 2 → 3 → 4`)

> **Đề tài Khóa luận Tốt nghiệp:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*  
> **3 trụ cột kỹ thuật:** `1. Cross-lingual Retrieval` · `2. Evidence Alignment` · `3. Conflict Detection`  
> **Sinh viên thực hiện:** Đỗ Trung Kiên (`23020085` · `K68-IT1`, Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN / VNU-UET)  
> **Giảng viên hướng dẫn:** Cô Nguyễn Thị Hậu (Bộ môn Các Hệ thống Thông tin, VNU-UET)  
<!-- > **Bộ tài liệu đồng bộ:**
> - **Bản mở rộng (tài liệu này):** Đầy đủ dẫn chứng, số liệu trích xuất trực tiếp từ 13 bài báo toàn văn, công thức, URL mã nguồn/dữ liệu đã xác minh và các đính chính khoa học để sinh viên nắm chắc 100% nội dung khi viết Đề cương chi tiết & bảo vệ hội đồng.
> - **Bản giản lược (trình bày nhanh):** [`docs/survey_report_concise.md`](survey_report_concise.md) — tóm tắt sắc nét bám sát `Phần 0 → Phần 4` để cầm theo khi báo cáo trực tiếp với Cô.
> - **Bộ slide đồng bộ (`v6`):** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v6.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v6.pptx) & kịch bản [`docs/slides_survey_v6.md`](slides_survey_v6.md) (`24` slide chính + `8` phụ lục `A1–A8`, kèm sơ đồ kiến trúc gốc và 62 liên kết trực tiếp).
> - **Cơ sở trích dẫn:** Mọi khóa `[@citation_key]` khớp 1-1 với [`report/references.bib`](../report/references.bib) (44 mục đã xác minh từ ACL Anthology, CrossRef DOI, arXiv API, OpenReview, HuggingFace & GitHub). -->

---

## Mục lục

- **Phần 0.** Nhu cầu, Động lực (Motivation), Ranh giới Phạm vi & 5 Vấn đề Cốt lõi khi Triển khai
- **Phần 1.** Tổng hợp & Kiểm chứng Chi tiết các Nghiên cứu Liên quan (`Methods`, `Benchmarks`, `Surveys`)
  - `1.1` Cross-lingual Retrieval, Reranking & Multilingual RAG (`BGE-M3`, `LAURA`, `CrossRAG & MultiRAG`, `BordIRLines`, `XRAG`)
  - `1.2` Evidence Alignment, Attribution & Faithfulness Verification (`ALCE`, `Self-RAG`, `FActScore`, `Attribute First`, `MiniCheck`, `MEMERAG`, `RAGTruth`, `STEMF`)
  - `1.3` Knowledge Conflict Detection & Resolution (`InfoGap`, `WikiContradict`, `FaithfulRAG`, `MADAM-RAG & RAMDocs`, `CLAIRE & WikiCollide`)
  - `1.4` Miền Văn hóa – Du lịch & 5 Bài Khảo sát Nền tảng Q1/A\* (`M4-RAG`, `SynthTRIPs`, `CulturalGround` + `Huang TOIS'25`, `Fan KDD'24`, `Schreieder ACL'26`, `Xu EMNLP'24`, `Pawar CL'25`)
- **Phần 2.** Tài nguyên Sẵn có (Public Datasets, Benchmarks & Open Corpora) & Kiểm chứng Thực nghiệm
- **Phần 3.** Phân tích Ưu – Nhược điểm theo Hướng Tiếp cận → Định hướng Mô hình Đề xuất (`MVP` vs. `Mở rộng`)
- **Phần 4.** Tổng kết Phát hiện, Chiến lược Đánh giá, Đề xuất 6–8 Ngôn ngữ, Lộ trình & Câu hỏi Xin Ý kiến GVHD

---

## Phần 0. Nhu cầu, Động lực (Motivation), Ranh giới Phạm vi & 5 Vấn đề Cốt lõi khi Triển khai

### 0.1. Động lực thực tế qua ca kiểm chứng Văn Miếu – Quốc Tử Giám (`Wikidata Q1202019`)

Trong lĩnh vực văn hóa – du lịch, tri thức **không phân bố đồng đều** giữa các ngôn ngữ: thông tin lịch sử, kiến trúc, lễ hội và ngữ cảnh bản địa thường đầy đủ nhất ở ngôn ngữ quốc gia sở tại, trong khi du khách quốc tế lại đặt câu hỏi bằng ngôn ngữ mẹ đẻ khác. Trong `InfoGap` [@samir2024infogap] (EMNLP 2024), hiện tượng này được định lượng thành hiệu ứng **"local heroes"** (bản Wikipedia ngôn ngữ bản địa chứa nhiều sự kiện đặc thù hơn bản tiếng Anh từ **+17% đến +26%**).

Thay vì dùng ví dụ giả định, nhóm thực hiện đã truy xuất trực tiếp dữ liệu thật trên Wikimedia ngày **`20/12/2026`** cho di tích **Văn Miếu – Quốc Tử Giám (`Q1202019`)**:

| Hiện tượng quan sát | Bằng chứng thực tế trong Wikimedia (`20/12/2026`) | Ý nghĩa kỹ thuật đối với bài toán |
| :--- | :--- | :--- |
| **1. Bất đối xứng tri thức xuyên ngôn ngữ** | Bài Wikipedia `vi` dài **58.2 KB** (`37.105` ký tự, `rev 15/12/2026`), gấp ~**2.9×** bản `en` (**20.0 KB**, `12.695` ký tự) và gấp ~**9.3×** về lượng ký tự so với bản `ja` (**16.7 KB**, `3.989` ký tự). | Nếu chỉ dùng `monoRAG` tiếng Nhật cho du khách Nhật, hệ thống mất phần lớn thông tin lịch sử – kiến trúc bản địa. |
| **2. Mâu thuẫn liên nguồn xuyên ngôn ngữ & dữ liệu lỗi thời** | `en.wikivoyage.org/wiki/Hanoi` (`lastedit=2020-04-07`) viết *"somewhat similar to the original Confucian Temple in Qufu"*, trong khi `vi.wikipedia.org` khẳng định *"điểm giống nhau chỉ là tên gọi mà thôi"*. Ngoài ra Wikivoyage còn ghi giờ mở cửa/giá vé **`08:00–18:00 · Adult 30,000 dong`** từ **04/2020**. | RAG xuyên ngôn ngữ phải **căn chỉnh mệnh đề giữa các nguồn** (Trụ cột 2), **phát hiện mâu thuẫn** và **gắn cảnh báo mốc cập nhật (`lastedit`)** thay vì chọn bừa một đoạn văn. |
| **3. Mâu thuẫn nội tại ngay trong cùng 1 bài Wikipedia** | Ngay trong `vi.wikipedia.org` (`rev 15/12/2026`), mục *Khu Thái Học* ghi *"Đầu năm **1947**..."* còn mục *Đền Khải Thánh* ghi *"Năm **1946**..."* (lệch 1 năm cho cùng biến cố phá hủy). | Khớp với phát hiện quy mô lớn của `CLAIRE / WikiCollide` [@semnani2025claire] (EMNLP 2025): ít nhất **3.3%** mệnh đề trên Wikipedia tiếng Anh tự mâu thuẫn nội tại. |

**Giới hạn của 2 cách làm đơn giản nhất:**
- **`monoRAG`** (chỉ tìm tài liệu cùng ngôn ngữ câu hỏi): Bỏ sót tri thức giàu có ở bản địa (`vi`) hoặc ngôn ngữ lớn (`en`). Trong `CrossRAG` [@ranaldi2026crossrag] (Findings EACL 2026), `MultiRAG` vượt `monoRAG` trung bình **+5.4% (GPT-4o) đến +7.1% (Llama-3-8B)** và tới **+8.4%** ở ngôn ngữ ít tài nguyên.
- **`tRAG`** (chỉ dịch câu hỏi sang tiếng Anh rồi tìm trong kho tiếng Anh): Vẫn bỏ sót tri thức bản địa không có ở bản `en` và dễ bị **lỗi dịch thuật ngữ/tên riêng văn hóa** làm hỏng truy xuất (ví dụ Table 15 của `CrossRAG`: dịch nhầm *"Campanita del lugar"* của Mozart thành *"Tinkerbell of the Place"* và truy xuất toàn phim Disney).

### 0.2. Ranh giới Phạm vi Đề tài (Scope Guardrail theo 3 hướng của Cô Nguyễn Thị Hậu)

Cô Hậu gợi ý 3 hướng trong mảng AI hỗ trợ thuyết minh đa ngôn ngữ văn hóa – du lịch. Để tránh *over-scope* trong quỹ thời gian 1 sinh viên / 16 tuần (~20 giờ/tuần), đề tài này **giữ chặt ranh giới Hướng 1**:

| Hướng GVHD gợi ý | Phạm vi cốt lõi | Có nằm trong KLTN này không? | Lý do kiểm soát phạm vi |
| :--- | :--- | :---: | :--- |
| **Hướng 1: Cross-lingual Tourism RAG** *(đã chọn `07/12/2026`)* | RAG **văn bản đa ngôn ngữ (6–8 tiếng)** với 3 trụ cột: *Cross-lingual Retrieval + Evidence Alignment + Conflict Detection* | **CÓ (Trục chính 100%)** | Khớp trực tiếp thế mạnh kỹ thuật hệ thống/đánh giá thực nghiệm và khả thi trong 3–4 tháng. |
| **Hướng 2: Multimodal KG RAG** | Kết hợp ảnh địa danh, OCR-free VLM (`InternVL 14B`), đồ thị tri thức đa phương thức | *Không mở rộng* | Nếu ôm thêm xử lý ảnh VQA (ví dụ hỏi đáp trên ảnh địa danh), sẽ lệch trọng tâm và phình tải thực nghiệm. |
| **Hướng 3: Agentic & Adaptive Narration** | Đa tác tử cá nhân hóa hồ sơ du khách, hội thoại thích ứng nhiều lượt | *Không mở rộng* | Tránh chồng lấn; chỉ tham khảo nguyên lý lọc xung đột của multi-agent (`MADAM-RAG` [@wang2025ramdocs]) làm mốc đối chiếu. |

### 0.3. Năm Vấn đề Kỹ thuật Cốt lõi khi Triển khai Thực tế

1. **Thiên kiến ngôn ngữ ở bước truy xuất và xếp hạng lại (*Language Preference Bias*):** Trong `LAURA` [@wang2026laura] (ACL 2026), `BGE-Reranker-V2-M3` dồn **>70%** vị trí top-5 vào tiếng Anh và ngôn ngữ truy vấn (trung bình trên 13 ngôn ngữ MKQA), khiến hiệu năng kém cận trên lý tưởng (*Oracle*) **14.7–16.5 điểm**. Trong `BordIRLines` [@li2025bordirlines] (Findings ACL 2025), `BGE-M3` ưu tiên tài liệu cùng ngôn ngữ truy vấn gấp **1.64×**, còn `OpenAI text-embedding-3-large` ưu tiên tài liệu tiếng Anh gấp **1.72×** so với `BGE-M3`.
2. **Nút thắt tích hợp bằng chứng ngoài tiếng Anh & trôi ngôn ngữ (*Non-English Context Bottleneck & English Drift*):** Trong `M4-RAG` [@anugraha2026m4rag] (CVPR 2026), đổi ngôn ngữ câu hỏi chỉ giảm nhẹ `1–2%`, nhưng **đổi ngữ cảnh bằng chứng sang ngôn ngữ không phải tiếng Anh làm độ chính xác giảm tới `-32.4%`** (`Qwen2.5-VL 32B`). Đồng thời `CrossRAG` [@ranaldi2026crossrag] chỉ ra khi LLM đọc trộn nhiều ngôn ngữ trong `MultiRAG`, mô hình dễ bỏ sót thông tin hoặc trả lời sai ngôn ngữ đích (đo bằng `OpenLID`).
3. **Xung đột tri thức (*Knowledge Conflicts*) & tỷ lệ báo động giả cao:** Theo phân loại chuẩn trong `Xu et al.` [@xu2024knowledgeconflicts] (EMNLP 2024), RAG du lịch phải đối mặt cả **Context–Memory Conflict** (tài liệu mới/bản địa mâu thuẫn trí nhớ tham số của LLM) lẫn **Cross-lingual Inter-Context Conflict** (hai nguồn ngôn ngữ ghi khác niên đại, số liệu, nhận định). Thử nghiệm của `WikiContradict` [@hou2024wikicontradict] (NeurIPS 2024 D&B) cảnh báo: **hỏi thẳng LLM *"có mâu thuẫn không?"* gây báo động giả >50% trên cặp hoàn toàn nhất quán** (`GPT-4`: 56% lỗi, `Llama-3-70B`: 52% lỗi).
4. **Bất đối xứng văn hóa và góc nhìn địa chính trị (*Cultural & Geopolitical Framing Bias*):** `Pawar et al.` [@pawar2025culturalawareness] (*Computational Linguistics* 2025, Q1) tổng kết trên 300 nghiên cứu cho thấy LLM thiên về góc nhìn phương Tây (WEIRD). `BordIRLines` [@li2025bordirlines] (case study *Quần đảo Trường Sa*, `vi` vs. `zhs`) còn chứng minh ngay cả khi cung cấp **cùng 1 đoạn Wikipedia tiếng Anh trung lập**, GPT-4o vẫn diễn giải lệch theo ngôn ngữ câu hỏi.
5. **Nút thắt kiểm chứng độ trung thực & gắn nguồn đa ngôn ngữ (*Faithfulness & Attribution Bottleneck*):** Các bộ kiểm chứng nổi tiếng (`MiniCheck` [@tang2024minicheck], `ALCE` [@gao2023alce], `RAGTruth` [@niu2024ragtruth], `Attribute First` [@slobodkin2024attributefirst]) chủ yếu chỉ hỗ trợ tiếng Anh. Riêng `MiniCheck` **chủ động gộp lớp `Contradiction` và `Neutral` về nhãn `0` (Footnote 2)**, nên không phân biệt được *"thiếu nguồn"* với *"mâu thuẫn nguồn"*.

---

## Phần 1. Tổng hợp & Kiểm chứng Chi tiết các Nghiên cứu Liên quan

### Quy ước minh bạch về Hạng công bố (Đáp ứng chuẩn GVHD Q1/Q2 & CORE A/A\*)

Để đảm bảo trung thực học thuật tuyệt đối, báo cáo **tách bạch rõ 3 tầng nguồn** thay vì gộp chung như bản nháp NotebookLM:

| Nhãn tầng uy tín | Tiêu chuẩn | Vai trò trong Khóa luận | Ví dụ đại diện |
| :--- | :--- | :--- | :--- |
| **`[Q1 / SJR cao]`** | Tạp chí đầu ngành Q1 (`ACM TOIS`, *Computational Linguistics*, `TACL`) | Xương sống lý thuyết, taxonomy, benchmark truy xuất chuẩn | `Huang et al. (2025)`, `Pawar et al. (2025)`, `MIRACL`, `MKQA` |
| **`[CORE A* / A / COLM]`** | Hội nghị NLP/IR/ML/CV hàng đầu (`ACL`, `EMNLP`, `EACL`, `SIGIR`, `NeurIPS`, `ICLR`, `KDD`, `CVPR`, `COLM`) | **13 bài cốt lõi `A1–A13`** trích xuất sâu toàn văn + các baseline/benchmark chuẩn | `BGE-M3`, `LAURA`, `CrossRAG`, `BordIRLines`, `MiniCheck`, `STEMF`, `WikiContradict`, `InfoGap`, `FaithfulRAG`, `MADAM-RAG`, `M4-RAG`, `SynthTRIPs` |

---

### 1.1. Nhóm 1 — Cross-lingual Retrieval, Reranking & Multilingual RAG

| Mã / Công trình & `[@key]` | Năm · Nơi công bố · Hạng | Chi tiết phương pháp (Method Detail) | Dataset / Ngôn ngữ sử dụng | Code công khai (Đã xác minh) | Public Benchmark so sánh |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`A1` BGE-M3 (`M3-Embedding`)**<br>[@chen2024bgem3] | **2024** · Findings of ACL<br>**`CORE A*`** *(rất nhiều trích dẫn; đính chính từ bản arXiv ở NotebookLM)* | Backbone `XLM-RoBERTa-Large` (568M, tối đa **8.192 token**), tiền huấn luyện `RetroMAE` + 1.2 tỷ cặp văn bản (194 ngôn ngữ). Xuất đồng thời **Dense (`[CLS]`) + Sparse (lexical) + Multi-Vector (ColBERT MaxSim)** trong 1 lượt forward; huấn luyện bằng **Self-Knowledge Distillation (SKD)** lấy điểm ensemble làm nhãn mềm. | MIRACL (18 langs), MKQA (25–26 langs, **có `vi`**), MLDR (13 langs, tài liệu dài). Hỗ trợ **>100 ngôn ngữ (có `vi`)**. | **Có (chính chủ):**<br>`github.com/FlagOpen/FlagEmbedding`<br>Model: `BAAI/bge-m3` | **MKQA**, **MIRACL**, **MLDR** *(đều công khai)* |
| **`A2` LAURA**<br>[@wang2026laura] | **2026** · ACL Main (Long Papers), pp. 7441–7455<br>**`CORE A*`** | Chẩn đoán bias reranker qua **Oracle Evidence Estimation** (phân hoạch top-50 theo từng ngôn ngữ → rerank riêng → lấy cận trên). Đề xuất 2 giai đoạn: **(1) Language-Debiased Subset Selection** (top-5/ngôn ngữ) + **(2) Utility Scoring** bằng 4 LLM (`θ = 0.8`, 17.360 truy vấn train) để fine-tune listwise softmax CE `BGE-Reranker-V2-M3` & `Qwen3-Reranker-0.6B`. Đo fairness bằng **`PEER`** (kiểm định Kruskal–Wallis). | `MKQA ∩ KILT NQ` (2.7K test, 17.3K train), **13 ngôn ngữ** (`ar, de, en, es, fi, fr, it, ja, ko, pt, ru, th, zh`; **không có `vi`**). | **Không ghi link repo riêng trong PDF chính** *(chỉ dẫn link `kilt_wikipedia`, `wikimedia/wikipedia`, `FlagEmbedding`; Stage-1 & `PEER` tái lập gọn từ công thức).* | **MKQA ∩ KILT NQ** |
| **`A3` CrossRAG & MultiRAG**<br>[@ranaldi2026crossrag] | **2026** · Findings of EACL, pp. 697–716 (`arXiv:2504.03616`)<br>**`CORE A`** | Hệ thống hóa 4 chiến lược RAG đa ngữ với `Cohere Embed v3` (song song kiểm chứng `BGE-M3` ở §5.2): `monoRAG`, `tRAG` (dịch câu hỏi sang EN), `MultiRAG` (truy xuất đa ngữ trực tiếp), và **`CrossRAG`** (truy xuất đa ngữ như `MultiRAG`, sau đó **dịch top-5 tài liệu về tiếng Anh** bằng Google Translate hoặc GPT-4o trước khi sinh bằng ngôn ngữ câu hỏi). Cũng thử *Translation-following (TF)* fine-tune. | **MKQA** (12 langs dùng trong bài), **MLQA** (7 langs, **có `vi`**), **XOR-TyDi QA** (8 langs). Mô hình: `GPT-4o`, `Command-R-35B`, `Llama-3-8B-Inst`. | **Không ghi link repo chính thức trong PDF ACL** *(lưu ý: không tự gán repo bên thứ ba chưa kiểm chứng quyền tác giả).* | **MKQA**, **MLQA**, **XOR-TyDi QA** |
| **`A4` BordIRLines**<br>[@li2025bordirlines] | **2025** · Findings of ACL, pp. 4215–4241<br>**`CORE A*`** | Thiết kế **5 chế độ IR** (`no_ir`, `qlang`, `en_only`, `qlang+en`, `rel_langs`, cộng đối chứng `swap_docs`), chạy `BGE-M3` & `text-embedding-3-large` trên 7 LLM với/không thẻ `<docN>`. Đo `KB CS` (factuality), `Consistency CS`, `ΔCS` (geopolitical bias), tỷ lệ đưa vào ngữ cảnh `nr` và tỷ lệ trích dẫn `cr`. | **BordIRLines**: 720 câu hỏi, 251 lãnh thổ, 7.436 đoạn Wikipedia, **49 ngôn ngữ (CÓ `vi`: 40 đoạn / 3 thực thể; không có `de`)**. | **Có (chính chủ):**<br>`github.com/manestay/bordIRlines`<br>HF: `borderlines/bordirlines` | **BordIRLines** *(MIT)* |
| **XRAG**<br>[@liu2025xrag] | **2025** · Findings of EMNLP, pp. 15669–15690<br>**`CORE A*`** | Benchmark thời sự & Wikipedia 2024 đòi hỏi suy luận đa bước, dùng `BGE-M3` + Milvus tách lỗi truy xuất vs. lỗi sinh/trôi tiếng Anh (*English drift*). | **5 ngôn ngữ:** `en, ar, zh, de, es` (**không có `vi`**). | **Có (chính chủ):**<br>`github.com/amazon-science/XRAG`<br>HF: `AmazonScience/XRAG` | **XRAG** |
| **MIRACL** [@zhang2023miracl] · **NoMIRACL** [@thakur2024nomiracl] · **MKQA** [@longpre2021mkqa] | **2023** `TACL` **`Q1`** · **2024** Findings EMNLP **`A*`** · **2021** `TACL` **`Q1`** | Bộ ba benchmark truy xuất & robustness chuẩn mực toàn cầu (`NoMIRACL` đo thêm khả năng từ chối/abstention khi thiếu bằng chứng). | `MIRACL`/`NoMIRACL`: 18 langs (không có `vi`). `MKQA`: 26 langs (**có `vi`**). | **Có:** `project-miracl/miracl`, `project-miracl/nomiracl`, HF `apple/mkqa` | **Có** (`Apache-2.0` / `CC BY-SA 3.0`) |

#### Số liệu trích xuất trực tiếp từ Full-text PDF (Nhánh 1: `A1–A4`)
- **`A1` BGE-M3** (Tables 1–3, 5, pp. 6–9): `MIRACL nDCG@10`: `BM25 31.9`, `OpenAI-3 54.9`, `mE5-large 66.6`, `M3-Dense 69.2`, `M3-Sparse 53.9`, `M3-Dense+Sparse 70.4`, **`M3-All 71.5`**. `MKQA Recall@100`: `M3-Sparse 45.3` (yếu khác hệ chữ), `M3-Dense 75.1`, `M3-Dense+Sparse 75.3`, **`M3-All 75.5` (riêng `vi`: `76.9` vs. `OpenAI-3 71.1`)**. `MLDR nDCG@10`: `mE5-large 34.2`, `M3-Dense+Sparse 64.8`, **`M3-All 65.0`**. Bỏ SKD làm nhánh Sparse giảm **`-17.2` điểm** (`53.9 → 36.7`).
- **`A2` LAURA** (Tables 1–6, pp. 5–8): Trên MKQA 13 ngôn ngữ, reranker mặc định kém Oracle sâu (`Llama-8B`: BGE **48.9**, Qwen3 **47.1** vs. Oracle **63.6**; `Qwen2.5-7B`: BGE **46.7**, Qwen3 **44.9** vs. Oracle **61.3** — khoảng cách **14.7–16.5 điểm**!). Pearson với chất lượng sinh `< 0.20` (`0.188–0.198`). Sau khi áp dụng LAURA: `NDCG@5` tăng `0.4666 → 0.5531`, `PEER` tăng `0.5941 → 0.6627`, `JS divergence` với Oracle giảm hơn một nửa (**`0.203 → 0.090`**), KL `0.186 → 0.041`, 3-gram recall tăng `+1.0` (BGE) / `+1.95` (Qwen3), Pearson tăng `+25%` (BGE) / **`+108%`** (Qwen3), vượt cả Self-Training (`48.9/46.7`) và mMARCO (`48.7/46.3`).
- **`A3` CrossRAG & MultiRAG** (Tables 2–4, 13–14, 20, pp. 6–7, 15–16, 20):
  - **Table 14 (`character 3-gram recall`):** `GPT-4o` `Avg` (`MKQA / MLQA / XoRTy-QA`): `no-RAG 38.3 / 41.2 / 29.8` → `tRAG 50.2 / 50.4 / 38.6` → `monoRAG 49.5 / 50.4 / 39.7` → `MultiRAG 55.7 / 55.9 / 42.1` → **`CrossRAG 58.0 / 58.6 / 44.7`**. `Llama-3-8B` `Avg`: `no-RAG 38.7 / 39.9 / 28.9` → `MultiRAG 53.5 / 52.7 / 44.1` → **`CrossRAG 57.4 / 56.2 / 45.7`**.
  - **Table 2 (`Δ = CrossRAG − MultiRAG`):** `GPT-4o` TB `+3.5` (`HR +2.5`, `LR +3.7`); `Command-R` TB `+2.2` (`HR +3.4`, `LR +5.0`); `Llama-3-8B` TB `+2.9` (`HR +2.7`, `LR +4.1`).
  - **Table 3 (chất lượng bộ dịch):** Dùng `GPT-4o` dịch thay Google Translate đẩy `CrossRAG` tăng mạnh hơn (`MLQA`: `GPT-4o 55.4 → 58.8`, `XoR TDQA 45.8 → 49.3`, `Llama-3-8B 44.5 → 47.3`).
  - **Table 13 (dữ liệu tiếng Việt `vi` trên `MLQA`, `W_ALL`):** Truy xuất `Cohere` lấy `32.2%` EN, `55.4%` VI, `12.4%` ngôn ngữ khác.
  - **Table 20 (bất ngờ ở Appendix U):** Dịch tài liệu sang **tiếng Anh** (`CrossRAG`) vượt xa việc dịch sang ngôn ngữ gần loại hình nhất (`TL`) ở 10/11 ngôn ngữ (`ja`: `44.0 → 49.1` vs. `41.8 TL`; `ko`: `41.3 → 49.6` vs. `42.9 TL`; `th`: `26.3 → 33.4` vs. `30.2 TL`).
- **`A4` BordIRLines** (Sec. 5–6, pp. 6–8, Appendix A Table 2 p. 13): `rel_langs` tăng `Consistency CS` mạnh so với `qlang` (Command-R `+17.2`, giảm `ΔCS` của GPT xuống `2.4–3.6`), ngược lại `swap_docs` đảo dấu `ΔCS` (`-9.0` Llama, `-4.5` GPT-4o). Thiên lệch truy xuất: `BGE-M3` thiên ngôn ngữ hỏi `1.64×`, `OpenAI` thiên EN `1.72×`. Khi hỏi bằng `en` ở `rel_langs`, `nr = 93.9%`, `cr = 94.8%`; ngôn ngữ ít tài nguyên có `cr` dao động cực rộng `0–100%`. Tiếng Việt chỉ có **3 thực thể / 7 bài / 40 đoạn / 58 cặp**; tiếng Đức **`de` xác nhận không có** trong bảng dữ liệu.

---

### 1.2. Nhóm 2 — Evidence Alignment, Attribution & Faithfulness Verification

| Mã / Công trình & `[@key]` | Năm · Nơi công bố · Hạng | Chi tiết phương pháp (Method Detail) | Dataset / Ngôn ngữ sử dụng | Code công khai (Đã xác minh) | Public Benchmark so sánh |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ALCE**<br>[@gao2023alce] | **2023** · EMNLP Main, pp. 6465–6488<br>**`CORE A*`** *(rất nhiều trích dẫn — chuẩn đo trích dẫn)* | Chuẩn hóa sinh văn bản dài kèm trích dẫn `[1][2]` (so sánh *Vanilla, Summarize, Interact, Post-hoc*) và đánh giá tự động bằng **AutoAIS** (`TRUE` T5-11B). Định nghĩa bộ đôi **`Citation Recall`** & **`Citation Precision`**. | **ASQA, QAMPARI, ELI5**. Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/princeton-nlp/ALCE`<br>HF: `princeton-nlp/ALCE-data` | **ALCE** *(MIT)* |
| **Self-RAG**<br>[@asai2024selfrag] | **2024** · ICLR Oral<br>**`CORE A*`** *(>2.000+ trích dẫn — nền tảng RAG tự kiểm chứng)* | Huấn luyện LLM sinh **reflection tokens** (`[Retrieve]`, `[IsRel]`, `[IsSup]`, `[IsUse]`) để tự quyết định khi nào truy xuất, tự phê bình độ liên quan và độ nâng đỡ của bằng chứng (Llama2-7B/13B). | PubHealth, ARC, PopQA, TriviaQA, ASQA, FactScore bio. Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/AkariAsai/self-rag` | PopQA, ASQA *(cần SFT white-box, không dùng trực tiếp với API LLM đa ngữ)* |
| **FActScore** [@min2023factscore] & **Multilingual FActScore** [@kim2024multilingualfactscore] | **2023** EMNLP **`A*`** · **2024** EMNLP **`A*`** | Tách văn bản dài thành **mệnh đề nguyên tử (atomic facts)** rồi kiểm chứng tỷ lệ được nguồn hỗ trợ. Bản 2024 mở rộng phân tích đa ngôn ngữ (**có `vi`**). | Tiểu sử Wikipedia (`en` 2023; đa ngôn ngữ **có `vi`** 2024). | `github.com/shmsw25/FActScore` *(chuẩn tham chiếu)* | Có |
| **`A5` Attribute First, then Generate**<br>[@slobodkin2024attributefirst] | **2024** · ACL Main, pp. 3309–3344<br>**`CORE A*`** | Tách quy trình sinh có nguồn thành 3 bước tuần tự: **(1) Content Selection** (chọn đoạn ngắn nguyên văn *verbatim spans*) → **(2) Sentence Planning** (gom cụm span theo câu) → **(3) Sentence-by-Sentence Generation** ($p(s_{i+1} \mid s_{1:i}, C_{i+1})$). | `ASQA` (LFQA), `Multi-News` (MDS). Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/lovodkin93/attribute-first-then-generate` | `ASQA`, `Multi-News` |
| **`A6` MiniCheck**<br>[@tang2024minicheck] | **2024** · EMNLP Main, pp. 8818–8847<br>**`CORE A*`** | Sinh dữ liệu tương phản tổng hợp **`C2D` (7.076)** + **`D2C` (7.319)** + `21K ANLI` = **35K mẫu** (ít hơn 134× so với 4.7M của AlignScore) để huấn luyện verifier nhị phân nhẹ (`MiniCheck-DBTA 355M`, `MiniCheck-FT5 770M`). **Footnote 2 chủ động gộp `Contradiction` & `Neutral` về `0`.** | **LLM-AGGREFACT** (10 bộ dữ liệu chuẩn, 13K mẫu test). Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/Liyan06/MiniCheck`<br>HF: `lytang/LLM-AggreFact` | **LLM-AGGREFACT** *(MIT)* |
| **MEMERAG** [@cruzblandon2025memerag] · **RAGTruth** [@niu2024ragtruth] | **2025** ACL Main **`A*`** · **2024** ACL Main **`A*`** | `MEMERAG`: 2.322 câu RAG được người bản ngữ gán 3 nhãn (`Supported/Not Supported/Challenging`) trên 5 ngôn ngữ. `RAGTruth`: ~18K phản hồi RAG `en` gán span ảo giác & xung đột nội tại. | `MEMERAG`: `en, fr, de, es, hi` (không có `vi`). `RAGTruth`: `en`. | `github.com/amazon-science/MEMERAG`<br>`github.com/ParticleMedia/RAGTruth` | **MEMERAG**, **RAGTruth** |
| **`A7` STEMF**<br>[@alfano2026stemf] | **2026** · Findings of EACL, pp. 5035–5051<br>**`CORE A`** *(bổ sung link repo còn thiếu ở NotebookLM)* | Khung **tự huấn luyện** (3–5 vòng trên `WikiLingua`): **Indirect Corruption** (làm sai toàn bài rồi tóm tắt) vượt Direct Corruption; chỉ LoRA SFT **50% tầng giữa** để bảo toàn năng lực đa ngữ; prompt JSON chấm **9 loại lỗi FineSurE** (Listing 1, p. 12). | Đánh giá trên **MEMERAG** (`en, fr, de, es, hi`), **mFACE** (`ar`), **FRANK** (`en, it`). **Chưa có `vi`/CJK.** | **Có (chính chủ):**<br>`github.com/amazon-science/multilingual-faithfulness` | **MEMERAG**, **mFACE**, **FRANK** |

#### Số liệu trích xuất trực tiếp từ Full-text PDF (Nhánh 2: `A5–A7`)
- **`A5` Attribute First** (Tables 2–4, pp. 6–7): Trên `LFQA`, `ALCE` đạt `AutoAIS 49.8%` với độ dài trích dẫn **`2.153,3` token** (`26.9%` câu không nguồn) → **`ATTR. FIRST ICL-CoT`** đạt **`AutoAIS 89.3%`**, độ dài **`48.2` token** (~45× ngắn hơn), `0.0%` câu không nguồn. Đánh giá người dùng: thời gian kiểm chứng giảm **`-53%`** trên MDS (`47s → 22s`) và **`-41%`** trên LFQA (`59s → 35s`, đồng thời AIS tăng `87.6% → 94.4%`).
- **`A6` MiniCheck** (Tables 2–5, pp. 7–8): Trên 13K mẫu `LLM-AGGREFACT` (ngưỡng cố định `t = 0.5`): `MiniCheck-FT5 (770M, \$0.24)` đạt **`74.7% BAcc`**, sát `GPT-4 (75.3%, \$107)` — **rẻ hơn >400 lần**, vượt `AlignScore (70.4%)`. Tách mệnh đề nguyên tử không tăng điểm cho `MiniCheck-FT5` (`74.7 → 73.3`, `-1.4%`) nhưng vẫn cần cho định vị lỗi (Footnote 4).
- **`A7` STEMF** (Tables 1–4, pp. 5–8): `gemma-2-9b-it + STEMF` (**`78.5% BAcc`**) và `Qwen2.5-7B-Instruct + STEMF` (**`77.4%`**) vượt `Bespoke-MiniCheck-7B` (`76.1%`) và bám sát `Qwen2.5-72B` (`80.0%`). **Phát hiện then chốt (Table 4, p. 8):** Dịch câu trả lời sang tiếng Anh trước khi chấm làm **GIẢM `1.5–5.4%` BAcc ở 8/9 cấu hình trên `DE/ES/FR`** (chỉ 1 ngoại lệ `+0.3%` ở `DE`: `Qwen2.5-7B` `72.4 → 72.7`; cụ thể `gemma-2-9b`: `-2.6 DE, -5.4 ES, -1.8 FR`; `Qwen2.5-7B`: `-3.0 ES, -3.3 FR`; `Qwen2.5-3B`: `-2.5 DE, -1.5 ES, -5.2 FR`), chỉ có lợi ở Hindi (`+1.4` đến `+4.1`). Huấn luyện chỉ bằng dữ liệu tiếng Anh chuyển giao xuyên ngữ tốt hơn trộn 7 ngôn ngữ (`+7.8%` vs. `+6.2%`).

> [!IMPORTANT]
> **Giải thích khoa học cho sự "đối lập bề ngoài" giữa `CrossRAG` (A3) và `STEMF` (A7):**  
> `CrossRAG` ghi nhận **tăng `+2.2` đến `+5.0`** khi dịch tài liệu truy xuất sang tiếng Anh cho **bài toán sinh QA đa tài liệu** (nơi nút cổ chai là khả năng suy luận xuyên ngữ của LLM). Ngược lại, `STEMF` ghi nhận **giảm `1.5–5.4%`** khi dịch câu trả lời sang tiếng Anh cho **bài toán kiểm chứng độ trung thực** trên ngôn ngữ giàu tài nguyên (`DE/ES/FR`) (nơi dịch máy làm mất sắc thái tinh vi và tạo sai lệch ảo). Hai kết quả **không mâu thuẫn** mà bổ trợ nhau: **sinh/tổng hợp xuyên ngữ** có thể thử cả *native* và *English-pivot* (`CrossRAG` là baseline bắt buộc), còn **hậu kiểm độ trung thực** trên ngôn ngữ mô hình đã mạnh nên chạy trực tiếp đa ngữ!

---

### 1.3. Nhóm 3 — Knowledge Conflict Detection & Resolution

| Mã / Công trình & `[@key]` | Năm · Nơi công bố · Hạng | Chi tiết phương pháp (Method Detail) | Dataset / Ngôn ngữ sử dụng | Code công khai (Đã xác minh) | Public Benchmark so sánh |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`A8` WikiContradict**<br>[@hou2024wikicontradict] | **2024** · NeurIPS D&B Track<br>**`CORE A*`** *(đính chính từ "IBM Research 2024" ở NotebookLM)* | Thu thập các thẻ biên tập mâu thuẫn thực tế trên Wikipedia (`inconsistent`, `contradict-other`) → gán nhãn 253 ca (`64% Explicit`, `36% Implicit`), 4 trục phân loại trong Label Studio. Đánh giá 5 mẫu prompt (Template 1–5) + bộ chấm `WikiContradictEval`. | **WikiContradict**: 253 ca thực + 1.200 mẫu HumanEval. Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`ibm.biz/wikicontradict`<br>HF: `ibm-research/Wikipedia_contradict_benchmark` | **WikiContradict** *(MIT)* |
| **`A9` InfoGap**<br>[@samir2024infogap] | **2024** · EMNLP Main, pp. 6747–6762<br>**`CORE A*`** *(bổ sung link repo còn thiếu ở NotebookLM)* | Hai mô-đun: **`X-FACTALIGN`** (tách mệnh đề cấp đoạn → nhúng `LaBSE` → đồ thị `MaxSim` → **hiệu chỉnh hubness** $D(e_i,f_j)=d(e_i,f_j)-\text{hubness}(f_j)$, lấy top-2) và **`X-FACTMATCH`** (kiểm tra entailment kèm 2 mệnh đề ngữ cảnh, chưng cất sang `flan-t5-large` / `mt5-large`). | 2.700 tiểu sử Wikipedia (`en, fr, ru` — đa hệ chữ Latin–Cyrillic). | **Có (chính chủ):**<br>`github.com/smfsamir/infogap` | LGBTBioCorpus *(mở)* |
| **`A10` FaithfulRAG**<br>[@zhang2025faithfulrag] | **2025** · ACL Main, pp. 21863–21882<br>**`CORE A*`** | Giải quyết *context–memory conflict* mức mệnh đề qua 3 bước: **(1) Self-Fact Mining** → **(2) Contextual Knowledge Alignment** (cosine similarity giữa self-facts và chunks) → **(3) Self-Think (`RSTR`)** 4 bước có cấu trúc `[Fact Analysis] → [Option Matching] → [Context Check] → [Final Verification]`. | `FaithEval`, `RealtimeQA`, `MuSiQue`, `SQuAD`. Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/DeepLearnXMU/Faithful-RAG` | **FaithEval**, `RealtimeQA` |
| **`A11` MADAM-RAG & RAMDocs**<br>[@wang2025ramdocs] | **2025** · **COLM 2025** (`arXiv:2504.13079v2`)<br>**`Top venue (COLM)`** *(bổ sung venue & repo thiếu ở NotebookLM)* | Xây **RAMDocs** (500 truy vấn mô phỏng đồng thời *ambiguity + misinformation + noise* với mật độ hỗ trợ không đều). Đề xuất **MADAM-RAG**: gán mỗi tài liệu cho 1 LLM agent độc lập tránh thiên kiến tần suất/vị trí → tranh luận nhiều vòng (`T=3`, có dừng sớm) → **Aggregator** (trộn ngẫu nhiên thứ tự) tổng hợp đáp án hợp lệ và lọc nhiễu. | `FaithEval` inconsistent (1.000), `AmbigDocs` (1.000), **`RAMDocs` (500)**. Mô hình: `Llama-3.3-70B`, `Qwen2.5-72B`, `GPT-4o-mini`. Chỉ tiếng Anh (`en`). | **Có (chính chủ, Footnote 1):**<br>`github.com/HanNight/RAMDocs` | **RAMDocs** *(MIT)*, `AmbigDocs`, `FaithEval` |
| **CLAIRE & WikiCollide**<br>[@semnani2025claire] | **2025** · EMNLP Main, pp. 34839–34866<br>**`CORE A*`** | Phát hiện mâu thuẫn cấp kho văn bản (*corpus-level*) qua agent truy xuất lặp ReAct (`CLAIRE`) và bộ dữ liệu thực `WikiCollide` (955 mệnh đề, 34.7% mâu thuẫn). | Wikipedia tiếng Anh (`en`). *Tác giả nêu rõ cross-lingual Wikipedia là hướng mở.* | **Có (chính chủ):**<br>`github.com/stanford-oval/inconsistency-detection` | **WikiCollide** |
| **FaithEval** [@ming2025faitheval] · **ConflictBank** [@su2024conflictbank] | **2025** ICLR **`A*`** · **2024** NeurIPS D&B **`A*`** | Bộ dữ liệu xung đột quy mô lớn (`FaithEval` ~4.9K mẫu: *unanswerable, inconsistent, counterfactual*; `ConflictBank` kiểm thử xung đột đa nguồn). | Chỉ tiếng Anh (`en`). | `SalesforceAIResearch/FaithEval` · HF `ConflictBank` | Có (`Apache-2.0` / `CC BY-SA 4.0`) |

#### Số liệu trích xuất trực tiếp từ Full-text PDF (Nhánh 3: `A8–A11`)
- **`A8` WikiContradict** (Tables 2–3, pp. 6–8): Với prompt chuẩn (Template 4), `GPT-4` chỉ đạt **6.3%** Correct và `Llama-3-70B` **10.4%**. Khi thêm chỉ dẫn nhận diện xung đột (Template 5), `Llama-3-70B` vọt lên **`43.8%`** (`60.0%` Explicit nhưng chỉ **`17.6%`** Implicit), còn `GPT-4` chỉ lên `10.4%`. **Cảnh báo báo động giả (Sec. 4, p. 7):** trên cặp *đã sửa hết mâu thuẫn* (Template 5.4), `GPT-4` chỉ xác nhận đúng **44%** (**56% báo động giả**) và `Llama-3-70B` đúng **48%** (**52% báo động giả**). Bộ chấm tự động `WikiContradictEval` đạt `82.5 F1` (GPT-4) và `80.4 F1` (Llama-3-70B).
- **`A9` InfoGap** (Table 2 p. 4, Fig. 3 p. 5): `X-FACTALIGN + X-FACTMATCH` đạt F1 **0.81** (`En→Fr`), **0.90** (`Fr→En`), **0.78** (`En→Ru`), **0.88** (`Ru→En`). Trong khi đó, `cross-encoder/nli-roberta-base` dùng thuần không ghép cặp chỉ đạt **`0.28 / 0.27 / 0.52 / 0.50`** — **thua cả đoán ngẫu nhiên (`Random`: `0.62 / 0.61 / 0.43 / 0.35`) ở 3/4 chiều**. Chưng cất `flan-t5-large` đạt `0.88` ở EN–FR nhưng vỡ ở chữ Cyrillic (`ru`), chuyển sang `mt5-large` đạt `0.86–0.90`.
- **`A10` FaithfulRAG** (Tables 1–3, pp. 6–8): Trên `Llama3.1-8B` đạt `79.8%` FaithEval, `81.4%` RealtimeQA, `79.9%` MuSiQue, `86.3%` SQuAD; giảm đồng thời Case 1 (`-6.8%`) lẫn Case 2 (`-1.6%`), tăng nhẹ trên tập *không xung đột* (`+1.3%` đến `+1.4%`). **Ablation quan trọng (Table 3, p. 8):** Bỏ `Self-Think` giảm **`-22.2`** điểm (`81.9 → 59.8`); thay bằng **`Naive CoT` giảm `-17.1` điểm (`81.9 → 64.8`)**.
- **`A11` MADAM-RAG & RAMDocs** (Table 1 p. 8, Figs. 3–4 pp. 9–10):
  - **Table 1 (Exact Match nghiêm ngặt — đủ mọi đáp án đúng, 0 đáp án sai):**
    - `Llama3.3-70B-Inst`: `Prompt-based` `27.30` (`FaithEval`) / `54.20` (`AmbigDocs`) / `32.60` (`RAMDocs`) → `Astute RAG` `37.10 / 46.80 / 31.80` → **`MADAM-RAG` `43.10 / 58.20 / 34.40`**.
    - `Qwen2.5-72B-Inst`: `Prompt-based` `38.50 / 41.20 / 20.60` → `Astute RAG` `44.60 / 39.80 / 20.80` → **`MADAM-RAG` `57.70 / 52.70 / 26.40`**.
    - `GPT-4o-mini`: `Prompt-based` `21.00 / 51.50 / 25.00` → `Astute RAG` `34.00 / 15.00 / 13.00` → **`MADAM-RAG` `38.50 / 63.00 / 28.00`**.
  - **Figure 3 (Ablation `Aggregator` & số vòng `T=1..3`):** Có Aggregator giúp Precision/Accuracy tăng mạnh ngay vòng 1 (`RAMDocs`: `30.0 → 37.8 Acc`, `59.8 → 68.6 F1`; `FaithEval` vòng 2: `30.7 → 44.5 Acc`). **Lưu ý chi phí:** Với `n = 5.53` tài liệu TB và `T = 3` vòng, cần tối đa `n × T + T = 19–20` lượt gọi LLM/truy vấn!
  - **Figure 4 (Độ bất cân xứng & nhiễu):** Khi số tài liệu ủng hộ lệch nhau (`1 vs. 3`), baseline tụt tới `8%` (bị lấn bởi tần suất); khi tiêm `1–3` tài liệu sai lệch, cả `Concatenated-prompt` lẫn `Astute RAG` đều tụt **`46%`**.

---

### 1.4. Nhóm 4 — Miền Văn hóa – Du lịch & 6 Bài Khảo sát Nền tảng (`Q1 / A*`)

#### (a) Nghiên cứu Miền Văn hóa – Du lịch

| Mã / Công trình & `[@key]` | Năm · Nơi công bố · Hạng | Chi tiết phương pháp (Method Detail) | Dataset / Ngôn ngữ | Code công khai (Đã xác minh) | Ghi chú phản biện |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`A12` M4-RAG**<br>[@anugraha2026m4rag] | **2026** · CVPR (`arXiv:2512.05959`)<br>**`CORE A*`** *(đính chính lỗi trùng PDF `WikiContradict` ở NotebookLM!)* | Xây kho **Wikipedia 04/2025** (~530K bài: 306.794 CVQA + 223.468 WorldCuisines), **tách chunk theo cấu trúc đề mục (`heading-aware`)**. So sánh 4 chế độ (*No-RAG, Oracle, Text-RAG `mE5`, Multimodal RAG `mmE5`/`B3`*) trên 11 mô hình (3B–72B). Đo `Macro Acc`, `Correctness Retention`, `Correction Rate`. | >80K cặp VQA, **42 ngôn ngữ (không có `vi` và `de`)**. | **Có (chính chủ):**<br>`github.com/davidanugraha/M4-RAG`<br>HF: `davidanugraha/M4-RAG` | **2 phát hiện lớn:** (1) *Inverse scaling* (model 3B–4B `+5.7–7.3%`, model 27B–72B giảm `1.5–1.8%` do quá phụ thuộc kiến thức có sẵn); (2) **ngữ cảnh ngoài tiếng Anh giảm tới `-32.4%`**. |
| **`A13` SynthTRIPs**<br>[@banerjee2025synthtrips] | **2025** · SIGIR, pp. 3743–3752<br>**`CORE A*`** | Trích xuất POI từ **`Wikivoyage`** (141 TP + mở rộng 200 TP / 43 quốc gia châu Âu từ 4 nguồn), phân loại zero-shot `bart-large-mnli`, gắn 200 hồ sơ `PersonaHub` sinh **4.604 truy vấn** có căn cứ KB. | **SynthTRIPs** (200 TP châu Âu). Chỉ tiếng Anh (`en`). | **Có (chính chủ):**<br>`github.com/ashmibanerjee/synthTRIPS-code`<br>HF: `ashmib/SynthTRIPs` | Hợp thức hóa **Wikivoyage** ở hội nghị IR A\*; đánh đổi giữa văn phong (`q_p1`) vs. bám nguồn (**`0.759 → 0.043`**), popularity bias **`77%`**. |
| **CulturalGround**<br>[@nyandwi2025culturalground] | **2025** · EMNLP Main Oral<br>**`CORE A*`** | Kho tri thức văn hóa đa ngữ xây từ `Wikidata` + `Wikimedia Commons` giúp grounding MLLM. | **39 ngôn ngữ (CÓ `vi`)**. | **Có:** HF `neulab/CulturalGround` (`Apache-2.0`) | Làm *seed list* thực thể di sản/địa danh chuẩn Wikidata. |

#### (b) Sáu Bài Khảo sát Nền tảng (`Foundational Surveys — Q1 / A* / Preprint`)

| Bài khảo sát & `[@key]` | Năm · Nơi công bố · Hạng | Đóng góp chính cho Khóa luận | Repo / Tài nguyên mở |
| :--- | :--- | :--- | :--- |
| **Hallucination in LLMs: A Survey**<br>[@huang2025hallucinationsurvey] | **2025** · *ACM TOIS*, Vol. 43(2), pp. 1–55<br>**`Q1 SJR cao` (>1.500+ cites)** | Chuẩn hóa phân loại 2 nhóm ảo giác cốt lõi: *Factuality Hallucination* (sai sự thật) vs. *Faithfulness Hallucination* (lệch ngữ cảnh nguồn). | DOI: `10.1145/3703155` |
| **Survey of Cultural Awareness in LMs**<br>[@pawar2025culturalawareness] | **2025** · *Computational Linguistics*, Vol. 51(3), pp. 907–1004<br>**`Q1 SJR cao` (MIT Press)** | Tổng quan >300 bài về thiên kiến văn hóa (WEIRD), dịch thuật thích ứng văn hóa (`TRANSAGENTS`, `CoCoA-MT`) và lập bản đồ các bộ văn hóa (`BLEnD`, `MultiNativQA`, `CVQA`, `EVJVQA`). | ACL: `2025.cl-3.7` |
| **A Survey on RAG Meeting LLMs**<br>[@fan2024ragsurvey] | **2024** · *ACM KDD*, pp. 6491–6501<br>**`CORE A*` (High cites)** | Khung kiến trúc tổng thể về RAG (`pre-retrieval`, `retrieval`, `post-retrieval`, `generation`), định vị rõ khoảng trống đa ngôn ngữ & độ tin cậy. | DOI: `10.1145/3637528.3671470` |
| **Attribution, Citation, and Quotation**<br>[@schreieder2026attributecitequote] | **2026** · *ACL Main*, pp. 30956–31000<br>**`CORE A*`** | Tổng quan hệ thống PRISMA 134 bài báo & 300 metric về sinh văn bản có bằng chứng (*non-parametric vs. parametric attribution*). | `github.com/faerber-lab/AttributeCiteQuote` |
| **Knowledge Conflicts for LLMs**<br>[@xu2024knowledgeconflicts] | **2024** · *EMNLP Main*, pp. 8541–8565<br>**`CORE A*` (High cites)** | Taxonomy chuẩn 3 loại xung đột (*Context–Memory, Inter-Context, Intra-Memory*) và các hiện tượng hành vi (*stubborn sloth vs. chameleon*). | `github.com/pillowsofwind/Knowledge-Conflicts-Survey` |

---

## Phần 2. Tài nguyên Sẵn có Tìm được (Public Datasets, Benchmarks & Open Corpora)

### 2.1. Tập dữ liệu Truy xuất & Hỏi đáp Đa ngôn ngữ (`TC1`)

| Tên | Link & License | Quy mô & Ngôn ngữ (Có `vi`?) | Nhãn & Khả năng dùng |
| :--- | :--- | :--- | :--- |
| **MKQA** [@longpre2021mkqa] | HF: `apple/mkqa` · `CC BY-SA 3.0` | 10K câu song song, 26 ngôn ngữ (**CÓ `vi`**, thiếu `id`). | Dùng trực tiếp đo `Recall@k`, `nDCG@k`, `PEER` (theo giao `KILT NQ` của `LAURA`). |
| **MIRACL** [@zhang2023miracl] & **NoMIRACL** [@thakur2024nomiracl] | HF: `miracl/miracl`, `miracl/nomiracl` · `Apache-2.0` | 18 ngôn ngữ (**KHÔNG có `vi`**). | Tham chiếu retrieval đa ngữ & abstention (`NoMIRACL`) khi thiếu bằng chứng. |
| **MLQA** & **XOR-TyDi QA** | Dùng trong `CrossRAG` [@ranaldi2026crossrag] | `MLQA`: 7 langs (**CÓ `vi`**); `XOR-TyDi`: 7–8 langs. | Đối chiếu trực tiếp với kết quả `MultiRAG` vs. `CrossRAG` trên tiếng Việt. |
| **XRAG** [@liu2025xrag] | HF: `AmazonScience/XRAG` | 5 langs: `en, ar, zh, de, es` (**không có `vi`**). | Kiểm thử chống trôi sang tiếng Anh (`English drift`) trên Wikipedia/tin mới 2024. |
| **BordIRLines** [@li2025bordirlines] | HF: `borderlines/bordirlines` · `MIT` | 720 câu, 7.436 đoạn, **49 langs (CÓ `vi`: 40 đoạn/3 thực thể; không có `de`)**. | **Ưu tiên cao cho TC1** — benchmark duy nhất có `vi` nối cả retrieval, viewpoint và `nr/cr`. |

### 2.2. Tập dữ liệu Căn chỉnh Bằng chứng, Độ trung thực & Xung đột Tri thức (`TC2`, `TC3`)

| Tên | Link & License | Quy mô & Ngôn ngữ (Có `vi`?) | Nhãn & Khả năng dùng |
| :--- | :--- | :--- | :--- |
| **ALCE** [@gao2023alce] | HF: `princeton-nlp/ALCE-data` · `MIT` | ASQA, QAMPARI, ELI5 (`en`). | Tái sử dụng định nghĩa **Citation Precision / Recall** & giao thức đánh giá. |
| **LLM-AGGREFACT (`MiniCheck`)** [@tang2024minicheck] | HF: `lytang/LLM-AggreFact` · `MIT` | 10 bộ, 13K mẫu test (`en`). | Nhãn nhị phân (`Supported/Unsupported`, **không tách `Contradiction`**) — hiệu chuẩn baseline EN. |
| **RAGTruth** [@niu2024ragtruth] & **AttrScore** [@yue2023attrscore] | GH `ParticleMedia/RAGTruth` · HF `osunlp/AttrScore` (`MIT`) | Chỉ tiếng Anh (`en`). | `AttrScore` gợi ý sơ đồ **3 nhãn cực chuẩn**: `Attributable / Extrapolatory / Contradictory`. |
| **MEMERAG** [@cruzblandon2025memerag] | GH: `amazon-science/MEMERAG` (Eval-only) | 2.322 câu RAG người gán nhãn, **5 langs: `en, fr, de, es, hi` (không có `vi`)**. | **Ưu tiên cao cho TC2** — benchmark ACL'25 kiểm định verifier đa ngữ cấp câu. |
| **mFACE / FRANK** | Dùng trong `STEMF` [@alfano2026stemf] | `en, ar, de, es, fr, hi, it` (không có `vi`). | Đối chứng bổ trợ cho faithfulness đa ngữ. |
| **WikiContradict** [@hou2024wikicontradict] | HF: `ibm-research/Wikipedia_contradict_benchmark` · `MIT` | 253 ca thực Wikipedia (`64% Explicit`, `36% Implicit`), 1.200 HumanEval (`en`). | **Ưu tiên cao cho TC3** — dùng cả cặp có xung đột và **cặp đối chứng nhất quán đo `FPR`**. |
| **FaithEval** [@ming2025faitheval] & **RAMDocs** [@wang2025ramdocs] | HF `Salesforce/FaithEval` · GH `HanNight/RAMDocs` (`MIT`) | `FaithEval`: ~4.9K (`en`); `RAMDocs`: 500 truy vấn TB 5.53 tài liệu (`en`). | Benchmark bổ trợ đo `unanswerable/inconsistent` và đa tài liệu vừa nhiễu vừa mâu thuẫn. |
| **WikiCollide** [@semnani2025claire] · **ConflictBank** [@su2024conflictbank] | GH `stanford-oval/inconsistency-detection` · HF `ConflictBank` | `en`. | Nguồn đối chiếu phụ cho kiểm thử khả năng chống nhiễu & độ tin cậy tổng thể. |

### 2.3. Tập dữ liệu Văn hóa – Du lịch & Kiểm chứng Độ phủ Thực tế 12 Ngôn ngữ trên Wikimedia

| Tên tài nguyên | Link & License | Quy mô & Ngôn ngữ (Có `vi`?) | Ghi chú ứng dụng |
| :--- | :--- | :--- | :--- |
| **Multilingual Wikipedia + Wikidata QID** | HF: `wikimedia/wikipedia` (`CC BY-SA 4.0`) + `query.wikidata.org` (`CC0 1.0`) | **>300 ngôn ngữ (12/12 ngôn ngữ ứng viên)** | **Xương sống chính** để tạo kho du lịch đa ngữ tái lập 100%, ghép cùng địa danh qua mã QID (`P1435=Q9259` Di sản UNESCO). |
| **Wikivoyage** | `dumps.wikimedia.org` (`CC BY-SA 4.0`) | 28 bản hoạt động (**`ko, ar, th = 0`**, `vi/ja/id` thưa) | **Lớp bổ trợ tạo xung đột liên nguồn** (*Wikipedia vs. Wikivoyage*) và văn phong hướng dẫn viên. |
| **CulturalGround** [@nyandwi2025culturalground] | HF: `neulab/CulturalGround` (`Apache-2.0`) | **39 ngôn ngữ (CÓ `vi`)** | Hạt giống (*seed list*) thực thể văn hóa/di sản. |
| **SynthTRIPs** [@banerjee2025synthtrips] | HF: `ashmib/SynthTRIPs` | 200 TP châu Âu (`en`) | Mẫu quy trình trích xuất POI từ Wikivoyage. |
| **M4-RAG** [@anugraha2026m4rag] | HF: `davidanugraha/M4-RAG` | >80K VQA, 42 langs (**thiếu `vi` & `de`**) | Học kỹ thuật tách chunk Wikipedia theo đề mục (`heading-aware`). |

**Thống kê độ phủ thực nghiệm trên Wikimedia (12 ngôn ngữ ứng viên):**

| Ngôn ngữ | ISO | Hệ chữ | Số bài Wikipedia | Số bài Wikivoyage | Phủ trong 5 Public Benchmarks (`MKQA / MIRACL / NoMIRACL / BordIRLines / MEMERAG`) |
| :--- | :---: | :--- | :---: | :---: | :--- |
| English | `en` | Latin | ~7.279K | ~35.050 | **5/5** + toàn bộ bộ `en` (`ALCE, WikiContradict, FaithEval, RAMDocs`) |
| German | `de` | Latin | ~3.172K | ~21.040 | 4/5 (`BordIRLines`: xác nhận chưa có) |
| French | `fr` | Latin | ~2.794K | ~10.270 | **5/5** |
| Spanish | `es` | Latin | ~2.156K | ~3.890 | **5/5** |
| Russian | `ru` | Cyrillic | ~2.134K | ~7.150 | 4/5 (có mặt trong `InfoGap`) |
| Chinese | `zh` | Hanzi | ~1.570K | ~5.590 | 4/5 (có mặt trong `XRAG`) |
| Japanese | `ja` | Kanji/Kana | ~1.532K | **~1.830** *(thưa)* | 4/5 |
| Vietnamese | `vi` | Latin (dấu) | ~1.306K | **~1.590** *(rất thưa)* | 2/5 (`MKQA`, `BordIRLines` 40 đoạn; **thiếu ở `MIRACL/NoMIRACL/MEMERAG`**) |
| Indonesian | `id` | Latin | ~700K | **~1.730** *(thưa)* | 3/5 (thiếu `MKQA`) |
| Korean | `ko` | Hangul | ~690K | **0** *(không có)* | 4/5 |
| Arabic | `ar` | Arabic RTL | ~1.343K | **0** *(Incubator)* | 4/5 (có mặt trong `XRAG`) |
| Thai | `th` | Thai (liền từ) | **~170K** | **0** *(không có)* | 4/5 |

### 2.4. Báo cáo Trung thực: 5 Đính chính & Phát hiện Khoảng trống khi Khảo sát Lại

1. **Khắc phục lỗi trùng tệp PDF `M4-RAG` của NotebookLM:** Trong kho tài liệu NotebookLM của sinh viên, tệp `M4-RAG_...pdf` thực chất bị trùng nội dung với `WikiContradict`. Đợt khảo sát lại này đã tải và trích xuất trực tiếp bản **PDF gốc `M4-RAG` (CVPR 2026, `arXiv:2512.05959`, 20 trang)** với đầy đủ số liệu (*Inverse scaling*, *heading-aware chunking*, `-32.4%` khi ngữ cảnh ngoài tiếng Anh).
2. **Bổ sung venue chính thức & liên kết mã nguồn bị thiếu:** Nâng cấp `BGE-M3` từ arXiv lên **Findings ACL 2024**, `WikiContradict` từ "IBM Research 2024" lên **NeurIPS 2024 D&B**, `MADAM-RAG / RAMDocs` lên **COLM 2025** (`github.com/HanNight/RAMDocs`), và bổ sung repo chính chủ cho **`BordIRLines`** (`manestay/bordIRlines`), **`InfoGap`** (`smfsamir/infogap`), **`STEMF`** (`amazon-science/multilingual-faithfulness`). Đồng thời báo cáo trung thực rằng PDF chính thức của **`LAURA`** và **`CrossRAG`** không ghi URL GitHub riêng.
3. **Khoảng trống lớn về tiếng Việt & đa ngữ ở `TC2–TC3`:** Toàn bộ các benchmark xung đột RAG chuẩn (`WikiContradict`, `FaithEval`, `RAMDocs`, `ConflictBank`, `WikiCollide`) đều **chỉ có tiếng Anh**; `MEMERAG` và `STEMF` đã đa ngữ nhưng vẫn thiếu **`vi`**, **CJK**, **SEA** và mới chỉ đánh giá *cùng ngôn ngữ* (chưa phải *cross-lingual context A → narration B*).
4. **Không thể xây kho 6–8 ngôn ngữ chỉ bằng Wikivoyage:** `ko`, `ar`, `th` hoàn toàn chưa có bản Wikivoyage độc lập, còn `vi` (~1.590 bài) và `ja` (~1.830 bài) rất thưa → **Wikipedia + Wikidata QID bắt buộc là xương sống**, Wikivoyage chỉ là lớp bổ trợ.

---

## Phần 3. Phân tích Ưu – Nhược điểm theo Hướng Tiếp cận → Định hướng Mô hình Đề xuất

### 3.1. Bảng Phân tích Ưu – Nhược điểm 6 Hướng Tiếp cận Kỹ thuật

| Hướng tiếp cận | Ưu điểm đã kiểm chứng | Nhược điểm / Rủi ro khi đưa vào Tourism RAG | Quyết định áp dụng |
| :--- | :--- | :--- | :--- |
| **Truy xuất đa ngữ trực tiếp (`MultiRAG` + `BGE-M3`)** | Khai thác tri thức bản địa (*local heroes*); `BGE-M3` hỗ trợ dense+sparse tới 8.192 token, `MKQA vi R@100 = 76.9`. | Reranker mặc định thiên tiếng Anh & ngôn ngữ hỏi (`LAURA` kém Oracle `14.7–16.5` điểm); LLM dễ nhiễu khi đọc trộn nhiều ngôn ngữ (`CrossRAG`). | **Chọn làm nền** kết hợp rerank cân bằng ngôn ngữ nhẹ. |
| **Dịch tài liệu truy xuất về EN (`CrossRAG`)** | Tăng độ chính xác QA đa ngữ `+2.2` đến `+5.0` điểm (`LR` hưởng lợi lớn hơn), ổn định với thứ tự tài liệu (`CrossRAG` §5.3). | Phụ thuộc chất lượng bộ dịch; dịch máy có thể làm biến dạng tên riêng/sắc thái văn hóa và tăng độ trễ. | **Đưa vào làm Baseline bắt buộc** để đo trực tiếp đánh đổi trên miền du lịch. |
| **Reranker khử bias (`LAURA`) vs. Reranker đa ngữ mặc định** | `LAURA` giảm nửa `JS divergence` với Oracle (`0.203 → 0.090`) và tăng độ công bằng thứ hạng (`PEER`). | `LAURA` đầy đủ cần suy luận 4 LLM gán 17.3K truy vấn; bài báo chưa hỗ trợ `vi` và chưa kèm mã nguồn. | **Kế thừa ý tưởng Stage-1 của `LAURA`** (cân bằng theo ngôn ngữ, không cần huấn luyện lại) và đo công bằng bằng `PEER`. |
| **Chọn span trước khi sinh (`Attribute First`) vs. Post-hoc** | Giảm **`41–53%` thời gian kiểm chứng** của người dùng, trích dẫn ngắn gọn hơn ~45× (`48.2` vs `2.153` token). | Tăng số bước gọi mô hình và nguy cơ lan truyền lỗi từ bước chọn span sang bước sinh. | **Áp dụng khung `Select–Verify–Narrate`** rút gọn ở MVP. |
| **Verifier nhẹ EN (`MiniCheck`) vs. Đa ngữ (`STEMF`)** | `MiniCheck-FT5` rẻ hơn GPT-4 >400 lần (`\$0.24` vs `\$107`); `STEMF` (7B–9B) vượt `MiniCheck-7B` đa ngữ và tránh tụt `1.5–5.4%` do dịch máy. | `MiniCheck` **loại bỏ lớp `Contradiction`**; `STEMF` sinh giải thích CoT chậm hơn classifier và chưa kiểm chứng xuyên ngôn ngữ (`vi`/CJK). | Giữ `Translate-to-EN + MiniCheck` làm Baseline; **tách riêng Trụ cột 3** khỏi verifier nhị phân và dùng rubric FineSurE cho hậu kiểm. |
| **Xử lý xung đột: `InfoGap` vs. `FaithfulRAG` vs. `MADAM-RAG`** | `InfoGap` khử *hubness* ghép cặp mệnh đề nhẹ & chính xác (`F1 0.78–0.90`); `FaithfulRAG` giảm cả Case 1 & Case 2 (`-17.1` nếu dùng Naive CoT); `MADAM-RAG` bảo toàn đáp án thiểu số hợp lệ trên `AmbigDocs/RAMDocs`. | `MADAM-RAG` tốn **`O(n × T)` ≈ 19–20 lượt gọi LLM/câu hỏi** (độ trễ và chi phí API quá lớn); `InfoGap` chưa tích hợp vào RAG; `FaithfulRAG` mới xử lý *context–memory* EN. | **Kết nối `InfoGap` (ghép khử hubness) → NLI đa ngữ hậu căn chỉnh → `Self-Think` có cấu trúc.** Giữ `MADAM-RAG` làm mốc tham khảo, không triển khai nguyên bản. |

### 3.2. Ba Cạm bẫy Thiết kế cần Chủ động Tránh (Phản biện Bản nháp NotebookLM)

1. **Không dùng `MADAM-RAG` nguyên bản cho demo thuyết minh thời gian thực:** Chạy 5–6 agent tranh luận 3 vòng tiêu tốn gần 20 lượt gọi API LLM cho mỗi truy vấn du khách — không khả thi cả về độ trễ lẫn chi phí, trong khi bài toán của ta cần **phát hiện & minh bạch hóa xung đột giữa nguồn đã ghép cặp** chứ không chỉ bỏ phiếu chọn 1 đáp án QA ngắn.
2. **Không tự động xóa bỏ nguồn quốc tế bằng trọng số cứng:** Bản nháp NotebookLM đề xuất gắn trọng số ưu tiên nguồn bản địa. Trong thực tế du lịch (xem lại **Văn Miếu** `Q1202019`), cả nguồn bản địa (`vi.wikipedia` tự lệch `1946` vs. `1947`) lẫn nguồn quốc tế (`en.wikivoyage` cũ từ `04/2020`) đều có thể sai hoặc lỗi thời! Giải pháp khoa học và an toàn hơn là **bảo toàn minh bạch cả hai phía kèm trích dẫn `[doc_id]` và mốc thời gian cập nhật (`lastedit`)**.

### 3.3. Định hướng Kiến trúc Pipeline 4 Bước Thống nhất (`1 → 2 → 3 → 4`)

Hệ thống kết nối 3 trụ cột thành **một luồng thuận chiều duy nhất**, phân tách rõ **Core MVP** (chắc chắn hoàn thành trong 16 tuần) và **Phần mở rộng** (nếu còn quỹ thời gian):

```mermaid
flowchart LR
    Q["Câu hỏi / Địa điểm\n(Ngôn ngữ đích Lt)"] --> S1["Bước 1 · Trụ cột 1\nCross-lingual Retrieval\nBGE-M3 (Dense+Sparse) +\nRerank cân bằng ngôn ngữ"]
    S1 --> S2["Bước 2 · Trụ cột 2 (Vai trò A)\nSource-to-Source Alignment\nTách mệnh đề + Ghép cặp\nxuyên ngữ khử hubness (InfoGap)"]
    S2 --> S3["Bước 3 · Trụ cột 3\nConflict Detection (2 tầng)\nTầng 1: mDeBERTa-v3-xnli + Số/Ngày\nTầng 2: Xác minh kiểu Self-Think"]
    S3 --> S4["Bước 4 · Sinh & Trụ cột 2 (Vai trò B)\nGrounded Narration (theo Lt)\nGắn trích dẫn [doc] + Cảnh báo xung đột\n& mốc thời gian + Hậu kiểm trung thực"]
```

- **Làm rõ 2 điểm kỹ thuật dễ bị hội đồng hỏi vặn:**
  1. **Hai vai trò tách biệt của Trụ cột 2 (*Evidence Alignment*):** Ở **Bước 2** là căn chỉnh *nguồn–với–nguồn* (`Source-to-Source Alignment`) để nuôi đúng cặp mệnh đề cho Bước 3; ở **Bước 4** là gắn trích dẫn và hậu kiểm *câu thuyết minh–với–nguồn* (`Claim-to-Source Grounding`).
  2. **Vì sao vẫn dùng NLI đa ngữ ở Bước 3 dù `InfoGap` chỉ ra NLI thuần thất bại?** Khác biệt nằm ở **đầu vào**: `InfoGap` thất bại khi bắt `nli-roberta-base` *tự ghép cặp câu* từ hai văn bản dài chưa căn chỉnh. Ở thiết kế này, Bước 2 đã ghép cặp mệnh đề bằng khử `hubness`, nên Tầng 1 Bước 3 chỉ dùng `mDeBERTa-v3-xnli` để *phân loại quan hệ* (entail/neutral/contradict) **trên từng cặp đã ghép**, kết hợp luật so khớp số liệu/niên đại.

| Thành phần | **Phần MVP (Trục chính 16 tuần)** | **Phần Mở rộng (Nếu kịp tiến độ)** |
| :--- | :--- | :--- |
| **Bước 1 (`TC1`)** | `BGE-M3` (Dense+Sparse) + *language-grouped reranking* (`training-free`, `BGE-Reranker-V2-M3`) | Fine-tune reranker nhẹ theo tín hiệu utility kiểu `LAURA` |
| **Bước 2 (`TC2-A`)** | Heading-aware chunking (`M4-RAG`) + tách mệnh đề + ghép cặp khử `hubness` (`InfoGap`) | Đánh giá thêm biến thể `Multi-vector` hoặc cross-lingual coreference |
| **Bước 3 (`TC3`)** | Tầng 1: `mDeBERTa-v3-xnli` + regex số/ngày tháng; Tầng 2: xác minh có cấu trúc kiểu `Self-Think` | So sánh thêm với `MADAM-RAG` trên tập con nhỏ `RAMDocs` |
| **Bước 4 (`TC2-B`)** | Sinh theo `L_t` kèm `[doc_id]`, cảnh báo xung đột + `lastedit`, hậu kiểm cấp câu (`FineSurE` rubric) | Thử nghiệm tự huấn luyện verifier tầng giữa kiểu `STEMF` trên LoRA |

---

## Phần 4. Tổng kết Phát hiện, Chiến lược Đánh giá, Đề xuất 6–8 Ngôn ngữ & Câu hỏi Xin Ý kiến GVHD

### 4.1. Tóm tắt 5 Phát hiện Cốt lõi của Đợt Khảo sát Lại

1. **Nút thắt đa ngôn ngữ nằm sâu ở khâu reranker và tích hợp bằng chứng, không chỉ ở retriever:** `BGE-M3` đã đạt `76.9` `Recall@100` tiếng Việt trên `MKQA`, nhưng reranker mặc định kém Oracle `14.7–16.5` điểm (`LAURA`) và bằng chứng ngoài tiếng Anh làm model lớn giảm tới `-32.4%` (`M4-RAG`).
2. **Dịch sang tiếng Anh có 2 mặt đối lập tùy tác vụ:** Hỗ trợ tổng hợp QA (`CrossRAG` `+2.2` đến `+5.0`), nhưng làm giảm độ chính xác hậu kiểm trung thực trên ngôn ngữ mạnh (`STEMF` `-1.5%` đến `-5.4%` ở 8/9 cấu hình `DE/ES/FR`) — nên `CrossRAG` cần là baseline trực tiếp trong thực nghiệm.
3. **Ba bẫy phát hiện xung đột phải tránh:** Hỏi thẳng LLM gây báo động giả `52–56%` (`WikiContradict`), NLI thuần tự ghép cặp thua ngẫu nhiên 3/4 chiều (`InfoGap`), và `Naive CoT` làm giảm `-17.1` điểm (`FaithfulRAG`).
4. **Hầu hết nguồn công khai chưa hội tụ đủ 3 trụ cột + tiếng Việt + miền du lịch:** Không có benchmark chuẩn công khai nào kết hợp đồng thời *cross-lingual retrieval + inter-context conflict + tourism narration* có `vi`. Đồng thời **Wikipedia + Wikidata QID** mới đủ độ phủ 6–8 ngôn ngữ (`Wikivoyage` thiếu `ko/ar/th`).
5. **Cần phân tách rõ uy tín nguồn khi viết tổng quan Đề cương:** Các công trình **`Q1` & `CORE A*/A` (`A1–A13` + 5 survey lớn)** làm trục học thuật chính. Các tài liệu không đạt chuẩn Q1/Q2 hoặc CORE A/A\* hoặc lệch hướng đã bị loại khỏi bản v7 (xem mục *Tài liệu đã loại* ở cuối báo cáo).

### 4.2. Chiến lược Đánh giá 2 Tầng & 5 Baselines Dự kiến

- **Tầng A — So sánh chuẩn hóa trên Public Benchmarks (đáp ứng yêu cầu GVHD):**
  - `TC1`: **`MKQA`** (lọc giao kiểu `LAURA`, có `vi`) + **`BordIRLines`** (có `vi`, đo `Recall@k`, `nDCG@k`, `PEER`, `nr/cr`).
  - `TC2`: **`MEMERAG`** (`en, fr, de, es` — nhãn người bản ngữ, đo `Balanced Accuracy`).
  - `TC3`: **`WikiContradict`** (cả ca mâu thuẫn `Explicit/Implicit` và cặp nhất quán đo **`FPR`**) + tùy chọn tập con `FaithEval` / `RAMDocs`.
- **Tầng B — Đề xuất hướng kiểm thử tích hợp trên kho Du lịch đa ngữ (xin ý kiến Cô trước khi triển khai):**
  - Thu thập ~150–250 địa danh di sản/du lịch (`Wikidata QID`, ưu tiên Di sản UNESCO + điểm đến VN/châu Á/châu Âu) từ **Wikipedia + Wikivoyage**, tách đoạn theo đề mục (`heading-aware`).
  - Thiết kế tập đánh giá 3 thành phần: *(i) Xung đột có kiểm soát* (4 loại: niên đại, số liệu/giá vé, nhân vật/nguồn gốc, suy luận ẩn — có nhãn vàng 100%), *(ii) Rà soát xung đột tự nhiên* trên `vi/en`, và *(iii) Tập đối chứng không xung đột (`conflict-free`)* để đo tỷ lệ báo động giả (`FPR`).
  - *(Chưa tự đặt tên đóng băng cho tập dữ liệu trước khi thống nhất với Cô.)*
- **5 Baselines + Nghiên cứu loại trừ (Ablation):**
  1. `B1`: Monolingual RAG (`qlang`)
  2. `B2`: Standard Cross-lingual RAG (`MultiRAG` + rerank mặc định)
  3. `B3`: Translate-to-EN Pivot (`CrossRAG` / `tRAG` + `MiniCheck` cho hậu kiểm EN)
  4. `B4`: Direct LLM Conflict Prompt (kiểm chứng tỷ lệ báo động giả >50%)
  5. `Abl`: Pipeline đề xuất tắt lần lượt từng mô-đun (`-Balance`, `-Hubness`, `-Stage1 Filter`, `-SelfThink`)
- **Kiểm soát tài nguyên:** Các mô hình local (`BGE-M3` 568M, `BGE-Reranker-V2-M3` 568M, `mDeBERTa-v3-xnli` 278M, `MiniCheck-FT5` 770M) chỉ chiếm khoảng **`2–3 GB VRAM FP16`** khi nạp tuần tự — chạy mượt trên GPU phổ thông 8 GB hoặc Kaggle/Colab (`\$0`), kết hợp API LLM chi phí thấp có **cache JSONL toàn bộ output** (ước tính ~3.000–4.500 request, chi phí `\$0–\$10`).

### 4.3. Đề xuất 2 Phương án Chọn 6–8 Ngôn ngữ & 3 Câu hỏi Nghiên cứu (RQs)

| Phương án | Tập ngôn ngữ | Hệ chữ viết | Chồng lấp Public Benchmarks | Ưu / Nhược điểm |
| :--- | :--- | :--- | :--- | :--- |
| **Gợi ý 1 *(Ưu tiên)* — 7 ngôn ngữ** | **`en, vi, zh, ja, ko, fr, de`** | 4 hệ (Latin, Hanzi, Kana/Kanji, Hangul) | `7/7 MKQA`, `6/7 MIRACL/NoMIRACL`, `6/7 BordIRLines`, `3/7 MEMERAG` | Cân bằng tối ưu giữa độ phủ benchmark, ≥690K bài Wikipedia/ngôn ngữ và thị trường khách du lịch Việt Nam. Đánh đổi: `ko` không có Wikivoyage; chưa có ngôn ngữ low-resource cực khó. |
| **Gợi ý 2 — 8 ngôn ngữ (Stress-test đa hệ chữ)** | **`en, vi, zh, ja, fr, es, ar, th`** | 6 hệ (thêm Arabic RTL & Thai không tách từ) | `8/8 MKQA`, `8/8 BordIRLines`, `7/8 MIRACL/NoMIRACL`, `3/8 MEMERAG`, `4/8 XRAG` | Mạnh về đa dạng loại hình ngôn ngữ NLP. Đánh đổi: `ar` và `th` đều 0 bài Wikivoyage, Wikipedia `th` chỉ ~170K bài, khó tự rà lỗi thủ công. |

- **3 Câu hỏi Nghiên cứu (RQs) dự kiến:**
  - **RQ1 (`TC1`):** Chiến lược *hybrid `BGE-M3` + language-balanced reranking* cải thiện độ phủ (`Recall@k`, `nDCG@k`) và giảm thiên lệch ngôn ngữ (`PEER`, `nr/cr`) ra sao so với `monoRAG`, `tRAG` và reranker mặc định?
  - **RQ2 (`TC2`):** Cơ chế *hubness-corrected alignment + `Select–Verify–Narrate`* cải thiện độ trung thực (`Balanced Accuracy`) và chất lượng gắn nguồn (`Citation P/R/F1`) ra sao so với RAG trích dẫn thông thường và baseline dịch EN (`CrossRAG` / `MiniCheck`)?
  - **RQ3 (`TC3`):** Bộ phát hiện xung đột 2 tầng (*NLI/số liệu hậu căn chỉnh + xác minh `Self-Think`*) cải thiện độ chính xác phát hiện xung đột liên nguồn xuyên ngữ (`Explicit` & `Implicit`) và kiểm soát báo động giả (`FPR`) tốt hơn bao nhiêu so với prompting trực tiếp?

### 4.4. Lộ trình 16 Tuần (có Đệm Nghỉ Tết Nguyên Đán 2027) & 4 Rủi ro

- **Tuần 1 (`20–22/12/2026`):** Chốt phạm vi ngôn ngữ, hoàn thiện & nộp **Đề cương chi tiết**.
- **Tuần 2–5 (`23/12/2026 – 20/01/2027`):** Tải public benchmarks, dựng kho Wikipedia/Wikivoyage tách đề mục, chạy 5 baselines trên tập `pilot` & `dev`.
- **Tuần 6–7 (`Cuối 01 – 02/2027`):** **Đệm nghỉ Tết Nguyên Đán 2027** (Mùng 1 rơi vào **`06/02/2027`**) — không xếp thực nghiệm nặng.
- **Tuần 8–11 (`Mid 02 – Mid 03/2027`):** Hoàn thiện 3 trụ cột, chạy đánh giá so sánh, Ablation & phân tích lỗi.
- **Tuần 12–16 (`Mid 03 – 04/2027`):** Dựng Demo tối giản (hiển thị thuyết minh + highlight nguồn xuyên ngữ + cảnh báo xung đột/`lastedit`), hoàn thiện báo cáo LaTeX & luyện bảo vệ.

### 4.5. Câu hỏi Xin Ý kiến Cô Nguyễn Thị Hậu & Ghi chú Phản biện Hội đồng

**3 câu chuyên môn + 2 việc hành chính cần chốt với Cô:**
1. *Phạm vi ngôn ngữ:* Đề xuất **Gợi ý 1 (7 ngôn ngữ: `en, vi, zh, ja, ko, fr, de`)** — xin Cô xác nhận hoặc muốn mở rộng sang `ar, th`?
2. *Đánh giá ngôn ngữ ngoài `vi/en`:* Đề xuất kết hợp (i) chỉ số khách quan cho `TC1`, (ii) verifier đã hiệu chuẩn trên nhãn người (`MEMERAG`/`WikiContradict`) cho toàn bộ 7 ngôn ngữ, và (iii) rà thủ công sâu trên `vi/en` + kiểm tra chéo mẫu nhỏ bằng dịch ngược ở `ja/ko/zh` — Cô thấy phương án này chặt chẽ chưa?
3. *Kiến trúc & hướng dữ liệu Tầng B:* Xin Cô duyệt trục **MVP mô-đun 4 bước** (tách nhánh mở rộng fine-tune nếu kịp), phương án xây kiểm thử tích hợp trên Wikipedia + Wikivoyage, cùng **mẫu Đề cương (`~22/12/2026`)** và **lịch họp cố định hàng tuần**.

**5 câu phản biện hội đồng cần nắm vững (Defense-Readiness):**
1. *Vì sao không dùng `CrossRAG` dịch hết sang tiếng Anh cho đơn giản?* → Nêu rõ 2 bằng chứng đối lập: `CrossRAG` giúp QA đa tài liệu (`+2.2` đến `+5.0`), nhưng `STEMF` chứng minh dịch EN làm tụt hậu kiểm trung thực (`-1.5%` đến `-5.4%`) và làm méo sắc thái/tên riêng du lịch — nên em giữ `CrossRAG` làm **baseline** để kiểm chứng trực tiếp!
2. *Vì sao không dùng `MADAM-RAG`?* → Tốn `19–20` lượt gọi LLM/câu hỏi và thiết kế cho QA ngắn trên tiếng Anh; bài toán thuyết minh du lịch cần ghép cặp mệnh đề + cảnh báo minh bạch gọn nhẹ.
3. *Vì sao lại dùng NLI đa ngữ ở Bước 3 khi `InfoGap` nói NLI thua Random?* → `InfoGap` dùng `nli-roberta-base` để **tự ghép cặp câu** chưa căn chỉnh; em chạy `mDeBERTa-v3-xnli` **sau khi** Bước 2 đã ghép cặp mệnh đề bằng khử `hubness`, kèm kiểm tra số liệu/niên đại.
4. *Chỉ dùng Wikipedia + Wikivoyage thì lấy đâu ra mâu thuẫn thật?* → Chính ca kiểm chứng Văn Miếu (`Q1202019`) đã cho thấy cả **mâu thuẫn liên nguồn xuyên ngữ** (`en.wikivoyage` vs. `vi.wikipedia` về Khúc Phụ) lẫn **mâu thuẫn nội tại** (`1946` vs. `1947` trong `vi.wikipedia`), cộng cảnh báo mốc `lastedit` (`04/2020`).


---

## Tài liệu đã loại khỏi bản v7 (kiểm tra ngày 20/12/2026)

Tiêu chí loại: (1) không phục vụ trực tiếp bài toán *text-based Cross-lingual Tourism RAG* 6–8 ngôn ngữ (Retrieval + Alignment + Conflict); (2) không đạt chuẩn của GVHD (Q1/Q2 hoặc CORE A/A\*, 2024–2026, có tài nguyên công khai).

| Tài liệu | Lý do loại |
| :--- | :--- |
| `ViRanker` + `MMARCO-VI` | Reranker đơn ngữ `vi–vi`, lệch thang điểm khi xếp hạng chung nhiều ngôn ngữ; Springer LNNS. |
| `ViTravelRAG` + `VietnamTravel-VQA` | RAG đa phương thức (ảnh) thuộc Đề tài #2 của Cô; LNNS; chưa xác nhận link tải dataset/code. |
| `EVJVQA` | VQA trên ảnh; workshop VLSP 2022; không có kho bằng chứng, nhãn trích dẫn hay xung đột. |
| `Trust-RAG Compass / TRC Bench` | Preprint arXiv chưa bình duyệt; trọng tâm độ tin cậy tổng quát bằng tiếng Anh (privacy, robustness), không phải alignment/conflict xuyên ngôn ngữ. |
| `BLEnD`, `MultiNativQA` | QA văn hóa đời sống closed-book, không có RAG corpus, không có `vi`, không có nhãn trích dẫn/xung đột. |
| `TP-RAG` | Lập lịch trình du lịch đơn ngữ (tiếng Trung), không phải thuyết minh xuyên ngôn ngữ. |

Giữ lại có điều kiện: `MADAM-RAG / RAMDocs` (xung đột inter-context đa tài liệu, chỉ tiếng Anh; không dùng cơ chế tranh luận nặng), `Pawar et al. 2025` (chỉ ở Phụ lục A1 làm động lực về thiên kiến văn hóa).
