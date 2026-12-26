# Báo cáo Kiểm định Thực chứng Diện rộng: Public Datasets & Open-Weight Baselines (2024–2026)

> **Ngày kiểm định:** `26/12/2026`  
> **Chế độ:** **Overnight Empirical Audit — 0 LLM API Calls (Zero-Paid-API Reproducibility)**  
> **Mục tiêu:** Quét rộng không mỏ neo (*de-anchored*), tải kiểm tra dữ liệu thật, clone kiểm định mã nguồn baseline thật, trích xuất bảng điểm gốc từ Full-Text PDF, và tổng hợp **6 Gói Phương án Đề cương (Candidate Proposal Packages)** để sinh viên tự chọn vào sáng mai trên phần cứng GPU thật (**Laptop RTX 5060 8GB VRAM + Google Colab Pro 200 CCUs L4/A100 + Kaggle 2xT4**).

> [!IMPORTANT]
> **Cam kết trung thực học thuật (Zero Fabrication):** Mọi dung lượng (MB), số lượng mẫu/split, trạng thái `gated`, danh sách model khai báo trong repo và điểm số baseline trong báo cáo này đều được **đo/đọc trực tiếp** trong phiên kiểm định đêm `26/12/2026`. Các paper chưa có repo chính thức, phụ thuộc API đóng (`GPT-4/Claude`), hoặc chỉ báo cáo model `70B` đều được gắn cảnh báo rõ ràng.

---

## 1. Tổng quan 32 Ứng viên Đã Quét (4 Nhánh A / B / C / D)

Toàn bộ metadata có cấu trúc được lưu tại [`experiments/overnight_candidates_full.json`](../experiments/overnight_candidates_full.json).

- **Nhánh A — Cross-lingual & Multilingual Retrieval / Reranking (12 ứng viên):** `MIRACL`, `mteb/WikipediaRerankingMultilingual`, `mteb/VoyageMMarcoReranking`, `mteb/RuBQReranking`, `mteb/AlloprofReranking`, `Querit-Reranker` [@zhong2026querit], `LAURA` [@wang2026laura], `CrossRAG` [@ranaldi2026crossrag], `BordIRLines` [@li2025bordirlines], `XRAG` [@liu2025xrag], `SemEval-2025 Task 7`, `CORAL`.
  - *Kết quả sàng lọc:* Loại/hạ ưu tiên `LAURA` & `CrossRAG` (không có URL repo chính thức), `CORAL` (dùng planner `Qwen3-235B`), `XRAG` (dataset **687.7 MB**, repo **814 MB**, phụ thuộc nặng API `Claude`), và `MIRACL` đầy đủ (>10 GB corpus). **Giữ lại sáng giá:** cụm **`MMTEB Reranking` + `Querit-Reranker`** và **`BordIRLines`**.
- **Nhánh B — Multilingual Hallucination, Span/Sentence Faithfulness & Attribution (10 ứng viên):** `Mu-SHROOM` [@vazquez2025mushroom], `RAGTruth` [@niu2024ragtruth], `MEMERAG` [@cruzblandon2025memerag], `SEAHORSE` [@clark2023seahorse], `STEMF` [@alfano2026stemf], `MiniCheck / LLM-AggreFact` [@tang2024minicheck], `FaithBench` [@bao2025faithbench], `FineSurE`, `HalluVerse-M3`, `HalluMix`.
  - *Kết quả sàng lọc:* Hạ ưu tiên `FineSurE` (script repo phụ thuộc `GPT-3.5/GPT-4/GPT-4o`), `HalluVerse-M3` (preprint, định dạng Excel, HF preview HTTP 501), `HalluMix` (vendor preprint), và lưu ý `LLM-AggreFact` ở chế độ `gated=auto`. **Giữ lại sáng giá:** **`Mu-SHROOM`**, **`RAGTruth`**, **`FaithBench`**, **`MEMERAG`**, **`SEAHORSE`**, **`STEMF`**.
- **Nhánh C — Knowledge Conflict, Context-Faithfulness & Abstention in RAG (8 ứng viên):** `NoMIRACL` [@thakur2024nomiracl], `FaithEval` [@ming2025faitheval], `ConFiQA` [@bi2024contextdpo], `FaithfulRAG` [@zhang2025faithfulrag], `AdaCAD` [@wang2025adacad], `ClashEval` [@wu2024clasheval], `RAMDocs / MADAM-RAG` [@wang2025ramdocs], `WikiContradict` [@hou2024wikicontradict].
  - *Kết quả sàng lọc:* Cực kỳ giàu repo chạy open-weight `7B–8B`! Riêng `RAMDocs` ghi cảnh báo **bảng PDF chỉ báo cáo 70B/72B + GPT-4o-mini**, còn `WikiContradict` hơi nhỏ (253 mẫu). **Giữ lại sáng giá:** **`FaithEval` + `ConFiQA`**, **`NoMIRACL`**, **`ClashEval`**.
- **Nhánh D — Ứng viên Mới nổi 2025–2026 (2 ứng viên):** `VeriGray` (re-annotated FaithBench, 137.2 MB, preprint), `MultiHal` (KG-grounded multilingual hallucination, 505.2 MB).

---

## 2. Hồ sơ Kiểm định Kỹ thuật Trực tiếp: Top 12 Datasets & 14 Repo Baselines

### 2.1. Kiểm định Dataset Thật (Live Data Probe)

Mỗi dataset dưới đây đã được đo trực tiếp qua HuggingFace API / tải file parquet/JSONL thật và lưu **2–3 mẫu thật** trong `experiments/audit_samples/`:

| Dataset | Nhánh | Gated | License | Dung lượng HF/GitHub | Splits & Số mẫu THẬT | Ngôn ngữ | File mẫu thật |
| :--- | :-: | :-: | :--- | :---: | :--- | :--- | :--- |
| **`FaithEval`** (3 splits) | C | `False` | Apache-2.0 | **7.47 MB** | `inconsistent`: **1,500** · `counterfactual`: **1,000** · `unanswerable`: **2,492** | `en` | [`faitheval_samples.json`](../experiments/audit_samples/faitheval_samples.json) |
| **`ConFiQA`** (3 subsets) | C | `False` | MIT | **29.21 MB** | `QA/MR/MC`: mỗi bộ **4,500 train / 1,500 test** (tổng 13,500 / 4,500) | `en` | [`confiqa_samples.json`](../experiments/audit_samples/confiqa_samples.json) |
| **`ClashEval`** | C | `False` | MIT | **25.28 MB** | **10,179 rows** (`clasheval.parquet`) | `en` | [`clasheval_samples.json`](../experiments/audit_samples/clasheval_samples.json) |
| **`RAMDocs`** | C | `False` | MIT | **1.94 MB** | **500 queries** (TB `5.53` docs/query) | `en` | [`ramdocs_samples.json`](../experiments/audit_samples/ramdocs_samples.json) |
| **`WikiContradict`** | C | `False` | MIT | **2.09 MB** | **253 rows** (`161 Explicit` / `92 Implicit`) | `en` | [`wikicontradict_samples.json`](../experiments/audit_samples/wikicontradict_samples.json) |
| **`NoMIRACL`** | C/A | `False` | Apache-2.0 | **175.60 MB** | Đã đo qrels 10/18 ngôn ngữ (vd `en`: 8,350/2,700 dev, 18,241/3,420 test; `th`: 7,573/3,240 dev, 6,493/4,110 test) | **18 langs** (không `vi`) | [`nomiracl_samples.json`](../experiments/audit_samples/nomiracl_samples.json) |
| **`Mu-SHROOM`** (SemEval-25) | B | `False` | CC-BY-4.0 | **17.41 MB** | **499 val / 1,902 test** (parquet) | **14 langs** (`AR,CA,CS,DE,EN,ES,EU,FA,FI,FR,HI,IT,SV,ZH`) | [`mu_shroom_samples.json`](../experiments/audit_samples/mu_shroom_samples.json) |
| **`RAGTruth-processed`** | B | `False` | MIT | **26.17 MB** | **15,090 train / 2,700 test** (QA, D2T, Summ) | `en` | [`ragtruth_samples.json`](../experiments/audit_samples/ragtruth_samples.json) |
| **`MEMERAG`** | B | `False` | Open research | **~6.5 MB** | **2,288 câu nhị phân** (34 `Challenging` lọc bỏ) | **5 langs** (`en,de,es,fr,hi`) | [`memerag_samples.json`](../experiments/audit_samples/memerag_samples.json) |
| **`SEAHORSE`** | B | `False` | CC-BY-4.0 | **161.47 MB** | `val`: **8,209 nhị phân** · `test`: **16,866** · `train`: **56,870** | **6 langs** (`en,de,es,ru,tr,vi`) | [`seahorse_val_samples.json`](../experiments/audit_samples/seahorse_val_samples.json) |
| **`WikipediaRerankingMulti.`** | A | `False` | CC-BY-SA-3.0 | **67.83 MB** | `en` probe: **1,500 q / 13,500 corpus / 13,500 qrels** | **16 langs** (`bg,bn,cs,da,de,en,fa,fi,hi,it,nl,no,pt,ro,sr,sv`) | [`wikipedia_reranking_multilingual_samples.json`](../experiments/audit_samples/wikipedia_reranking_multilingual_samples.json) |
| **`VoyageMMarcoReranking`** | A | `False` | CC-BY-4.0 | **13.47 MB** | **53,375 data / 53,375 corpus** | Multilingual (MMarco) | [`voyage_mmarco_rerank_samples.json`](../experiments/audit_samples/voyage_mmarco_rerank_samples.json) |
| **`BordIRLines`** | A/C | `False` | MIT | **47.70 MB** | `all_docs.json` **16.44 MB**, 51 top keys | **49 langs** (có `vi` rất nhỏ) | [`bordirlines_samples.json`](../experiments/audit_samples/bordirlines_samples.json) |

### 2.2. Kiểm định Mã nguồn 14 Repo Baselines (Clone tại `/tmp/repo_audit/`, đã dọn sạch cuối phiên)

| Repo | Size | Files / `.py` | Open-Weight Models khai báo trong code | Metric có sẵn | Đánh giá Zero-Paid-API |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`DeepLearnXMU/Faithful-RAG`** | 26M | 42 / 18 | `llama3.1-8b-instruct`, `bge-large-en-v1.5` (có demo HF/Ollama!) | `EM, F1, ACC, ROUGE` | **RẤT TỐT** — Chạy thẳng 8B open-weight |
| **`HanNight/AdaCAD`** | 12M | 15 / 5 | `Llama-3-8B`, `flan-t5-xl` (có `bitsandbytes` int4!) | `ROUGE` + AlignScore | **RẤT TỐT** — Nhẹ, chạy vừa RTX 5060 8GB |
| **`byronBBL/Context-DPO`** | 84M | 17 / 9 | `Qwen2-7B-Instruct`, `Llama-2-7b-chat`, `Llama-3-8b`, `Mistral-7B` (**có sẵn LoRA HF!**) | `EM` | **XUẤT SẮC** — Có sẵn 4 adapter HF công khai |
| **`project-miracl/nomiracl`** | 102M | 71 / 26 | `Mistral-7B-Inst-v0.2`, `Llama-3-8B-Inst`, `Aya-101`, `Llama-2-7B/13B`, `flan-t5-xxl` | `ConfusionMetric` (HR/ER) | **RẤT TỐT** — Code sạch, đa ngôn ngữ 18 thứ tiếng |
| **`ParticleMedia/RAGTruth`** | 43M | 12 / 4 | `Llama-2-7b-chat-hf`, `Llama-2-13B`, `Llama-3-8B` | `f1_score` | **RẤT TỐT** — Có sẵn pipeline train/eval |
| **`Liyan06/MiniCheck`** | 3.5M | 19 / 7 | `DeBERTa-v3-Large (355M)`, `Flan-T5-Large (770M)` | `BAcc` | **RẤT TỐT** — Chạy cực nhanh trên RTX 5060 |
| **`manestay/bordIRlines`** | 3.0M | 50 / 30 | `bge-m3`, `Llama-3.2-1B/3B-Instruct`, `Llama-3.1-8B-Instruct` | `nr/cr`, `KB CS` | **TỐT** — Hỗ trợ cả 1B/3B/8B open-weight |
| **`amazon-science/multilingual-faithfulness` (STEMF)** | 404K | 20 / 12 | `Llama-3.1-8B-Instruct` (và Qwen2.5-7B trong paper) | *(dùng BAcc)* | **TỐT** — Script sinh dữ liệu vLLM/Hydra gọn |
| **`vectara/FaithBench`** | 8.4M | 36 / 4 | Chỉ có script load/binarize (không kèm baseline code) | Binarize | Trung bình (phải tự viết wrapper model) |
| **`HanNight/RAMDocs`** | 2.7M | 5 / 1 | `run_madam_rag.py` dùng HF/bitsandbytes | `EM` | **CẢNH BÁO** — Bảng paper chỉ báo cáo 70B/72B |
| **`amazon-science/MEMERAG`** | 18M | 33 / 2 | `llama3-2-11b/90b` (Bedrock) + `gpt4o_mini` | `BAcc` | Khá (dùng prompt chuẩn chạy open-weight 7B–9B) |
| **`DISL-Lab/FineSurE-ACL24`** | 52M | 20 / 5 | `gpt-3.5-turbo`, `gpt-4-1106-preview`, `gpt-4o` | `BAcc` | **CẢNH BÁO API** — Code mặc định gọi OpenAI API |
| **`amazon-science/XRAG`** | 814M | 103 / 31 | Nặng `claude-3-5-sonnet`, `claude-3-haiku` | LLM-as-judge | **CẢNH BÁO API + SIZE** — Repo rất nặng (814M) |
| **`SalesforceAIResearch/FaithEval`** | 6.1M | 17 / 0 | Không có file `.py` (chỉ docs/data links) | — | Chỉ lấy dataset (dùng code từ `FaithfulRAG`) |

*(Lưu ý: `DISL-Lab/DREAM-ICLR-26` và `IBM/Wikipedia_contradict_benchmark` trả lỗi clone trong phiên — dữ liệu `WikiContradict` vẫn tải trực tiếp sạch 100% từ HuggingFace.)*

---

## 3. Bảng Số liệu Gốc Đã Xác minh từ Full-Text PDF (Exact Table & Page)

### 3.1. `FaithfulRAG` [@zhang2025faithfulrag] — ACL 2025 Main (`Table 1, trang 6`, metric: `ACC`)
| Phương pháp | Backbone (Open-Weight 7B–8B) | FaithEval | RealtimeQA | MuSiQue | SQuAD |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Origin w/o context | `llama3.1-8b-instruct` / `qwen2.5-7b-instruct` | 7.6 / 4.2 | 28.3 / 40.7 | 11.2 / 19.6 | 11.2 / 11.1 |
| Origin w/ full context | `llama3.1-8b-instruct` / `qwen2.5-7b-instruct` / `mistral-7b` | 63.3 / 53.1 / 61.9 | 67.3 / 78.7 / 52.2 | 67.8 / 75.2 / 67.6 | 69.5 / 68.3 / 67.2 |
| `CAD` (Decoding) | `llama3.1-8b-instruct` / `qwen2.5-7b-instruct` | 66.2 / 60.5 | 61.9 / 77.0 | 72.6 / 78.6 | 71.2 / 73.4 |
| `COIECD` (Decoding) | `llama3.1-8b-instruct` / `qwen2.5-7b-instruct` | 67.7 / 62.3 | 62.8 / 78.8 | 70.5 / 69.7 | 71.8 / 70.8 |
| **`FaithfulRAG` (SOTA)** | `llama3.1-8b-instruct` / `qwen2.5-7b-instruct` / `mistral-7b` | **79.8 / 71.8 / 81.7** | **81.4 / 84.1 / 77.0** | **79.9 / 78.0 / 78.5** | **86.3 / 78.3 / 85.7** |
- **Limitations tác giả nêu:** Chỉ giới hạn văn bản đơn ngữ tiếng Anh; chưa xét đa phương thức hoặc dữ liệu có cấu trúc. **Dư địa:** Còn ~18–28 điểm trên `FaithEval` (và chưa được mở rộng sang đa ngôn ngữ / kết hợp decoding thích nghi như `AdaCAD`!).

### 3.2. `RAGTruth` [@niu2024ragtruth] — ACL 2024 Main (`Table 5 & 6, trang 7`, metric: `F1`)
| Phương pháp | Response-level F1 (QA / D2T / Summ / **Overall**) | Span-level F1 (QA / D2T / Summ / **Overall**) |
| :--- | :---: | :---: |
| `Prompt gpt-3.5-turbo` | 30.8 / 77.4 / 37.1 / **52.9** | 12.1 / 14.6 / 10.3 / **12.8** |
| `Prompt gpt-4-turbo` | 45.6 / 78.3 / 47.6 / **63.4** | 32.6 / 28.2 / 24.1 / **28.3** |
| `SelfCheckGPT (gpt-3.5)` | 43.7 / 74.8 / 40.1 / **58.8** | — |
| **`Finetuned Llama-2-13B`** | **68.2 / 88.1 / 59.1 / 78.7** | **58.2 / 53.5 / 38.8 / 52.7** |
- **Phát hiện vàng:** Open-weight fine-tuned (`Llama-2-13B`) **đè bẹp GPT-4-turbo tới +15.3 F1 (response) và +24.4 F1 (span)**, trong khi span-level F1 mới đạt **52.7** (cực nhiều dư địa!).

### 3.3. `STEMF` [@alfano2026stemf] — Findings EACL 2026 (`Table 1, trang 5`, metric: `Balanced Accuracy %`)
| Model | EN | FR | DE | HI | ES | AR (mFACE) | IT (FRANK) | EN (FRANK) | **Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Instruct` | 69.6 | 63.5 | 57.9 | 57.5 | 61.6 | 64.2 | 68.4 | 75.0 | **65.1** |
| `+ STEMF` (self-taught) | 77.8 | 71.5 | 69.5 | **81.3** | 77.7 | 72.7 | 82.6 | 86.0 | **77.4** |
| `gemma-2-9b-it` | 76.3 | 72.1 | 67.9 | 69.1 | 73.8 | 72.8 | 81.5 | 85.5 | **75.6** |
| `+ STEMF` | 78.4 | 74.3 | 70.6 | **81.4** | 77.0 | 72.0 | 85.0 | 86.8 | **78.5** |
| `MiniCheck-7B` | 79.1 | 66.1 | 71.5 | 73.0 | 73.2 | 73.4 | 81.6 | 84.6 | **76.1** |
| `Qwen2.5-72B-Instruct` | 79.6 | 75.6 | 76.1 | 76.7 | 81.0 | 76.7 | 85.6 | 87.5 | **80.0** |
- **Limitations:** Chỉ tập trung faithfulness (chưa xét informativeness/fluency/harmfulness); chưa bao phủ tiếng Việt `vi` hay CJK.

### 3.4. `Mu-SHROOM` [@vazquez2025mushroom] — SemEval-2025 Task 3 (`Table 4, trang 6`, metric: `IoU` & `Spearman ρ`)
- Điểm trung bình toàn bộ đội thi dao động thấp: từ **`0.31 IoU` (`ES`)** đến **`0.51 IoU` (`IT`)**; đội hạng nhất từng ngôn ngữ đạt **`0.53` (`ES`, `ρ=0.01`)** đến **`0.78` (`IT`)**, `EN` top = `0.65`, `ZH` top = `0.55`, `AR` top = `0.66`, `DE` top = `0.62`, `FR` top = `0.64`. Dư địa cực lớn cho bài toán **gắn nhãn span ảo giác đa ngôn ngữ (14 ngôn ngữ)**!

### 3.5. `Querit-Reranker` [@zhong2026querit] — EMNLP 2026 Industry (`Table 1 & 5, trang 6–7`, metric: `nDCG@10`)
| Reranker (Open-Weight) | `Allo (FR)` | `RuBQ (RU)` | `Voyage (Multi)` | `Wiki (16 langs)` | **MMTEB Multi Avg** | **MIRACL 18-lang Avg** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-Embedding-0.6B` (1st stage) | — | — | — | — | — | **59.87** |
| `Qwen3-Reranker-0.6B` | — | — | — | — | — | **59.59** |
| `bge-reranker-v2-m3` | — | — | — | — | — | **67.64** |
| `jina-reranker-v3` | 82.34 | 79.01 | 73.52 | 93.08 | **67.84** | **66.83** |
| `Querit-Reranker-A0.4B` | 79.39 | 75.37 | 68.59 | 91.05 | **65.84** | **67.70** |
| `Querit-Reranker-4B` | 83.89 | 79.84 | 70.74 | 91.78 | **71.08** | **71.13** |
- **Limitations:** Không tối ưu rõ ràng mục tiêu *cross-lingual alignment* hay *language-bias mitigation*; Stage I trộn dữ liệu tìm kiếm nội bộ doanh nghiệp (nhưng benchmark MMTEB/MIRACL mở 100%).

### 3.6. `FaithBench` [@bao2025faithbench] — NAACL 2025 Short (`Table 2, trang 5`, metric: `BA%` / `F1-M%`)
- `AlignScore-base`: `51.31 / 44.92` · `AlignScore-large`: `51.96 / 36.77` · `HHEM-2.1-Open`: `51.98 / 33.03` · `MiniCheck-DeBERTa-L`: `55.21 / 55.19` · `o1-mini`: `61.17 / 48.22`. **Gần như bão hòa ở mức rất thấp (~52–61% BA!)**.

### 3.7. `NoMIRACL` [@thakur2024nomiracl] — Findings EMNLP 2024 (`Table 2, trang 8`) & `WikiContradict` [@hou2024wikicontradict] — NeurIPS 2024 (`Table 2 & 4, trang 6 & 8`)
- `NoMIRACL` (`en` subset, Table 2): `Llama-3-8B` và `Mistral-7B-Inst-v0.2` có tỷ lệ lỗi bỏ sót đáp án thật (`error rate`) **>40%** (riêng `Mistral-7B` trả lời sai *"No"* tới **60.8%** ở relevant subset!); `Llama-2-7B/13B` lại hallucinate nặng trên non-relevant subset (**65.6% / 34.8%**).
- `WikiContradict` (Table 2 & 4): `Mistral-7b-inst` chỉ đạt **4.2% Correct** (Prompt 1) và **20.8% Correct** (Prompt 5); `Llama-3-70b-inst` đạt **43.8% Correct** (Prompt 5).

---

## 4. Sáu "Gói Phương án Đề cương Hoàn chỉnh" (Candidate Proposal Packages)

Tất cả 6 gói đều **\$0 API**. Bảng so sánh đối đầu:

| Gói | Nhánh | Cặp 2 Public Datasets | Ngôn ngữ | Metric chính | Backbones (Open-Weight) | Starter + pytest | RTX 5060 8GB / Colab Pro | Mức độ khuyến nghị |
| :-: | :-: | :--- | :---: | :---: | :--- | :---: | :--- | :---: |
| **Gói 1** | **C** | **`FaithEval` + `ConFiQA`** *(+ `ClashEval` test OOD)* | `en` | `ACC / EM / F1 / MR` | `Llama-3.1-8B`, `Qwen2.5-7B`, `Mistral-7B` (`4-bit QLoRA/int4`) | **Sẵn có ✅** | **Rất vừa** (8GB int4 inference, Colab L4 ~10–20p/full run) | **TOP 1 — Tái lập sạch & dễ vượt nhất** |
| **Gói 2** | **B** | **`Mu-SHROOM` + `RAGTruth`** | **14 langs** (`Mu-SHROOM`) + `en` (`RAGTruth`) | `IoU / ρ` & `Resp/Span F1` | `mDeBERTa-v3`, `XLM-R-Large`, `Qwen2.5-7B` (LoRA) | **Sẵn có ✅** | **Cực mượt** (encoder chạy vèo vèo trên RTX 5060 8GB!) | **TOP 2 — Đa ngôn ngữ 14 thứ tiếng + Span-level mới** |
| **Gói 3** | **C/A** | **`NoMIRACL` + `MEMERAG`** | **18 langs** + **5 langs** | `HR (FPR) / ER (FNR) / BAcc` | `Mistral-7B`, `Llama-3-8B`, `Qwen2.5-7B`, `mDeBERTa-v3` | **Sẵn có ✅** | **Vừa** (Colab L4/A100 ~25–40p/subset đa ngôn ngữ) | **TOP 3 — Cân bằng nhất về đa ngôn ngữ & RAG** |
| **Gói 4** | **A** | **`WikipediaRerankingMulti.` + `VoyageMMarcoReranking`** | **16 langs** + Multi | `nDCG@10 / MRR@10` | `bge-reranker-v2-m3 (568M)`, `Qwen3-Reranker-0.6B`, `Querit-A0.4B` | **Sẵn có ✅** | **Siêu nhanh** (100% chạy local trên RTX 5060 8GB!) | **TOP 4 — Nhanh, nhẹ, sát bài toán Retrieval** |
| **Gói 5** | **B** | **`MEMERAG` + `SEAHORSE`** | **8 langs duy nhất (có `vi`!)** | `BAcc` | `Qwen2.5-7B`, `gemma-2-9b`, `mDeBERTa-v3` | Sẵn có (`src/evaluation/`) | **Vừa** (Colab L4 cho LoRA/inference 7B, RTX 5060 cho encoder) | Tốt nếu ưu tiên có **tiếng Việt (`vi`)** |
| **Gói 6** | **C** | **`WikiContradict` + `RAMDocs`** | `en` | `C/PC/IC` & `EM` | `Llama-3.1-8B`, `Qwen2.5-7B` *(caveat: paper gốc dùng 70B!)* | Chưa đóng gói | Nhẹ (chỉ 253 + 500 mẫu) | *Hạn chế so sánh trực tiếp bảng 70B* |

### Phân tích chi tiết từng gói (ưu/nhược, ý tưởng cải tiến & câu hỏi phản biện)

- **Gói 1 — Context-Faithfulness & Knowledge Conflict trong RAG (`FaithEval` + `ConFiQA`, Nhánh C):**
  - *Key Papers:* `FaithfulRAG` [@zhang2025faithfulrag] (ACL 2025), `AdaCAD` [@wang2025adacad] (NAACL 2025), `Context-DPO` [@bi2024contextdpo] (EMNLP 2024), `FaithEval` [@ming2025faitheval] (ICLR 2025).
  - *Điểm mạnh:* Repo tốt nhất toàn bộ cuộc kiểm định (`FaithfulRAG` + `AdaCAD` + 4 LoRA adapters công khai từ `Context-DPO`). Bảng điểm `Table 1 p.6` đo sẵn trên **7B–8B** khớp 1-1 phần cứng sinh viên!
  - *2–3 Ý tưởng cải tiến:* (1) **Kết hợp Fact-Level Alignment (`FaithfulRAG`) + JSD Adaptive Decoding (`AdaCAD`)** *(Rủi ro: Thấp–Trung bình, rất dễ triển khai)*; (2) **Tự động nhận diện `unanswerable` trước khi decoding tương phản** để tránh *over-adjustment* trên `FaithEval-unanswerable`; (3) **Context-DPO LoRA nhẹ trên `ConFiQA train` (13.5K)** rồi kiểm tra OOD trên `FaithEval` & `ClashEval` *(Thách thức: Trung bình, cần Colab L4/A100 ~1–2 giờ)*.
  - *Rủi ro bảo vệ với Cô Hậu:* **Chỉ có tiếng Anh (`en`)** — Cô có thể hỏi *"Tại sao không còn yếu tố đa ngôn ngữ như hướng ban đầu?"* → Có thể bổ sung 1 tập kiểm thử mở rộng song ngữ/du lịch nhỏ ở giai đoạn cuối (Tuần 10–12).

- **Gói 2 — Phát hiện Ảo giác Cấp độ Span & Phản hồi Đa ngôn ngữ (`Mu-SHROOM` + `RAGTruth`, Nhánh B):**
  - *Key Papers:* `Mu-SHROOM` [@vazquez2025mushroom] (SemEval-2025), `RAGTruth` [@niu2024ragtruth] (ACL 2024), `MiniCheck` [@tang2024minicheck] (EMNLP 2024).
  - *Điểm mạnh:* **14 ngôn ngữ** (bao gồm `zh, ar, hi, fa, fr, de, es, it, fi, sv, cs, ca, eu, en`), dataset cực gọn (**17.4 MB + 26.2 MB**), dư địa cực lớn (`RAGTruth` span F1 = `52.7`, `Mu-SHROOM` mean IoU = `0.31–0.51`).
  - *2–3 Ý tưởng cải tiến:* (1) **Boundary-aware Token Classification + Focal/Soft-IoU Loss** trên `mDeBERTa-v3` / `XLM-R-Large` *(Rủi ro: Thấp, chạy thẳng RTX 5060)*; (2) **Uncertainty / Hidden-state Probing + RAG Evidence Signal** (như hướng Top-1 Pháp tại SemEval-2025); (3) **Multi-task Span+Response Joint Head** trên `RAGTruth` chuyển giao sang `Mu-SHROOM`.
  - *Rủi ro bảo vệ với Cô Hậu:* Hai bộ khác định dạng đầu vào (`Mu-SHROOM` không có sẵn context cố định, còn `RAGTruth` có grounding context) → phải trình bày rõ 2 chế độ *Intrinsic vs. Grounded Hallucination*.

- **Gói 3 — Khả năng Chống Ảo giác & Từ chối An toàn trong RAG Đa ngôn ngữ (`NoMIRACL` + `MEMERAG`, Nhánh C/A):**
  - *Key Papers:* `NoMIRACL` [@thakur2024nomiracl] (EMNLP 2024), `MEMERAG` [@cruzblandon2025memerag] (ACL 2025), `STEMF` [@alfano2026stemf] (EACL 2026).
  - *Điểm mạnh:* **18 ngôn ngữ** (`NoMIRACL`, có `th, ja, zh, ko, ar, ru, hi, fr, de, es, ...`), nối trực tiếp giữa *retrieval error* và *LLM faithfulness/abstention*, repo `nomiracl` chuẩn mực chạy open-weight 7B–8B.
  - *2–3 Ý tưởng cải tiến:* (1) **Two-Stage Verifier Gate (Cross-encoder `bge-reranker-v2-m3` / `mDeBERTa-v3` + Calibrated Abstention Threshold)** để đồng thời kéo giảm `HR` (hallucination rate) và `ER` (error rate >40% của Llama-3-8B/Mistral-7B); (2) **Per-language Temperature/Threshold Calibration** giảm chênh lệch đa ngôn ngữ (*cross-lingual gap*).
  - *Rủi ro bảo vệ với Cô Hậu:* Thiếu tiếng Việt (`vi`); hai bộ cùng đo độ tin cậy nhưng `NoMIRACL` là *passage-level abstention*, `MEMERAG` là *sentence-level faithfulness*.

- **Gói 4 — Xếp hạng lại Đa ngôn ngữ Gọn nhẹ & Giảm Thiên vị Ngôn ngữ (`WikipediaRerankingMulti.` + `VoyageMMarcoReranking`, Nhánh A):**
  - *Key Papers:* `Querit-Reranker` [@zhong2026querit] (EMNLP 2026 Industry), `LAURA` [@wang2026laura] (ACL 2026), `BGE-M3` [@chen2024bgem3] (ACL 2024).
  - *Điểm mạnh:* **100% chạy local trên RTX 5060 8GB siêu nhanh** (không cần LLM 7B–8B!), dữ liệu tổng chỉ **~81 MB**, `nDCG@10` rõ ràng, so sánh sòng phẳng với `Qwen3-Reranker-0.6B`, `bge-reranker-v2-m3`, `Querit-Reranker-A0.4B`.
  - *2–3 Ý tưởng cải tiến:* (1) **Language-Balanced Calibration / Score Normalization** giải quyết điểm yếu tác giả `Querit` tự nhận (không tối ưu *cross-lingual alignment*); (2) **Hybrid Dense+Lexical Fusion + Hard-Negative Listwise LoRA** trên `bge-reranker-v2-m3`.
  - *Rủi ro bảo vệ với Cô Hậu:* Cần kiểm tra kỹ hướng đề tài có bị *"chỉ thuần IR"* quá xa khung *Trustworthy RAG* ban đầu hay không.

- **Gói 5 — Kiểm chứng Độ Trung thực Đa ngôn ngữ có Tiếng Việt (`MEMERAG` + `SEAHORSE`, Nhánh B):**
  - *Key Papers:* `MEMERAG` [@cruzblandon2025memerag] (ACL 2025), `STEMF` [@alfano2026stemf] (EACL 2026), `SEAHORSE` [@clark2023seahorse] (EMNLP 2023).
  - *Điểm mạnh:* Duy nhất trong 6 gói có **tiếng Việt (`vi`) quy mô lớn** (`SEAHORSE`: `1,393` mẫu `vi` validation!), cùng 1 metric **`Balanced Accuracy (BAcc)`**, cùng 1 tác vụ kiểm chứng nhị phân.
  - *Rủi ro bảo vệ:* `SEAHORSE` là bài báo năm 2023 (tuy nhiên vẫn được `STEMF` EACL 2026 & `TrueTeacher` dùng làm chuẩn đối chiếu chính).

- **Gói 6 — Xung đột Đa Tài liệu Thực tế (`WikiContradict` + `RAMDocs`, Nhánh C):**
  - *Key Papers:* `WikiContradict` [@hou2024wikicontradict] (NeurIPS 2024), `RAMDocs` [@wang2025ramdocs] (COLM 2025).
  - *Điểm mạnh:* Dữ liệu siêu nhỏ gọn (4 MB tổng), bài toán cực kỳ thực tế & gắn chặt câu chuyện *mâu thuẫn Wikipedia*.
  - *Rủi ro lớn (trung thực):* **Bảng điểm gốc của `RAMDocs` chỉ chạy 70B/72B + GPT-4o-mini**, `WikiContradict` chỉ có **253 mẫu** (biến thiên thống kê cao). Không khuyến nghị làm cặp chính nếu không ghép thêm `FaithEval`.

---

## 5. Khuyến nghị Khách quan để Sinh viên Tự Chốt vào Sáng Mai

Không có "1 gói hoàn hảo tuyệt đối" — lựa chọn tối ưu phụ thuộc **trọng tâm em muốn bảo vệ trước Cô Nguyễn Thị Hậu**:
- Nếu em ưu tiên **tái lập bảng điểm chính thức của paper A/A\* SẠCH NHẤT, code 7B–8B chạy trơn tru nhất và xác suất vượt baseline cao nhất**: Chọn **Gói 1 (`FaithEval` + `ConFiQA`)** *(chấp nhận đánh đổi: chỉ tiếng Anh ở lõi benchmark, sau đó có thể bổ sung 1 tập kiểm chứng nhỏ đa ngôn ngữ ở Tuần 10–12)*.
- Nếu em ưu tiên **giữ vững bản sắc ĐA NGÔN NGỮ + bài toán mới mẻ (span-level)** và chạy **cực nhanh trên RTX 5060 8GB**: Chọn **Gói 2 (`Mu-SHROOM` + `RAGTruth`)**.
- Nếu em ưu tiên **cân bằng nhất giữa RAG đa ngôn ngữ (18 thứ tiếng) + phát hiện ảo giác/từ chối an toàn**: Chọn **Gói 3 (`NoMIRACL` + `MEMERAG`)** *(hoặc **Gói 5 (`MEMERAG` + `SEAHORSE`)** nếu bắt buộc có **tiếng Việt `vi`** trong benchmark chính)*.
- Nếu em muốn **100% chạy nhẹ trên laptop RTX 5060 8GB, tốc độ vòng lặp thực nghiệm cực nhanh**: Chọn **Gói 4 (`MMTEB Multilingual Reranking`)**.

### Trạng thái Kiểm thử Code Khởi động (`src/audit_starters/`)
- Bộ starter loaders + official metrics cho **Top 4 gói** đã được viết tại [`src/audit_starters/starters.py`](../src/audit_starters/starters.py) và kiểm thử pass **10/10** qua `uv run pytest -q` tại [`tests/test_audit_starters.py`](../tests/test_audit_starters.py) (cùng `tests/test_evaluation.py`).
- Sáng mai ngay khi em chốt 1 gói, có thể nạp thẳng dữ liệu và bắt đầu chạy baseline open-weight trên GPU mà **không tốn thời gian viết lại loader/metric**.
