# Thiết kế Kỹ thuật & Hồ sơ Quá trình: `CrossSpan-mmBERT` (27/12/2026)

> **Mục đích tài liệu:** Lưu trữ đầy đủ **nhật ký ra quyết định, bảng so sánh đối đầu, bảng điểm baseline tách bạch độ đo, phân tích lỗi kiến trúc 4 tầng và đặc tả toán học** của phương pháp đơn mô-đun `CrossSpan-mmBERT` cho bài toán *Grounded Multilingual Span-Level Hallucination Detection for RAG*.  
> **Trạng thái:** Hồ sơ kỹ thuật nội bộ (27/12/2026) phục vụ viết [`docs/proposal_draft.md`](proposal_draft.md), đối chứng thực nghiệm (`$0 API`) và luyện phản biện hội đồng.

---

## 1. Biên niên sử Chuyển hướng (25/12 → 27/12/2026)

| Mốc | Sự kiện / Quyết định | Lý do khoa học & Thực tế |
| :--- | :--- | :--- |
| **25/12 (`DEC-003`)** | Cô Nguyễn Thị Hậu phản hồi góp ý: mô hình ghép 4 bước (3 trụ cột cũ) chưa bám sát một chuẩn benchmark duy nhất; yêu cầu **thu hẹp phạm vi, chọn ~2 public datasets + 2–4 key papers (2024–2026)**, tái lập baseline công bằng và đề xuất cải tiến khả thi. | Chuyển sang tư duy *Benchmark-First*, đảm bảo so sánh *apples-to-apples*. |
| **26/12 (Đêm)** | Dừng lượt Cloud Agent gọi API miễn phí (`EXP-001`–`003` trên `MEMERAG + SEAHORSE`) do chạm giới hạn RPD & thiên lệch mỏ neo API. Chuyển sang **Overnight Empirical Audit (`$0 API`)** quét 32 ứng viên, lưu tại [`docs/overnight_dataset_baseline_audit.md`](overnight_dataset_baseline_audit.md). | Loại bỏ phụ thuộc API trả phí; đảm bảo khả năng tái lập 100% bằng open-weight models (`150M–8B`). |
| **27/12 (Chiều)** | Phân tích chéo kết quả **Gemini Deep Research Vòng 1** (so sánh Nhánh A/B/C), phát hiện mảnh ghép **`PsiloQA`** (`s-nlp/PsiloQA`, 14 ngôn ngữ, 63,792 train, có sẵn `wiki_passage` context + span labels) + hệ sinh thái **`LettuceDetect`** (`mmBERT-base 307M`). Cắt bỏ đề xuất ghép 3 mô-đun & tự tạo `ViTour-XFaith` vì trái góp ý 25/12 của GVHD. | Khắc phục hoàn toàn nhược điểm của Gói 2 cũ (`Mu-SHROOM` thiếu `context` & `train`). |
| **27/12 (Tối — `DEC-004`)** | Hoàn tất **Gemini Deep Research Vòng 2** (chuyên sâu đơn mô-đun trên `PsiloQA` + `RAGTruth`), kiểm chứng sống arXiv/ACL các bài neo mới (`rykov2025psiloqa`, `kovacs2025lettucedetect`, `lee2025refind`, `marone2025mmbert`, `su2026rl4hs`, `huang2026rlseek`, `kovacs2026lettucedetectv2`, `yamada2026evialign`, `dong2026sopo`). Chốt **1 mô hình đơn duy nhất: `CrossSpan-mmBERT`** (gộp tinh gọn PA1 + PA2 trên `mmBERT-base`, ~`+3%` tham số). | Sạch nhất, đồng nhất 100% định dạng bài toán, dư địa lớn, chạy mượt trên `RTX 5060 8GB` + `Colab Pro L4` (`$0 API`). |

### So sánh Quyết định: `PsiloQA + RAGTruth` (Chọn) vs `NoMIRACL + MEMERAG` (Gói 3 cũ)

| Tiêu chí | **`PsiloQA` + `RAGTruth` (Nhánh B Tinh gọn — CHỌN)** | **`NoMIRACL` + `MEMERAG` (Gói 3 cũ — Dự phòng)** |
| :--- | :--- | :--- |
| **Tính đồng nhất bài toán** | **100% đồng nhất:** `(Context, Question, Answer) → Hallucinated Spans` | Lệch tác vụ: `NoMIRACL` (*passage abstention*) vs `MEMERAG` (*sentence faithfulness*) |
| **Ngôn ngữ & Quy mô** | `PsiloQA`: **14 langs** (`63,792 / 3,355 / 2,897`) + `RAGTruth`: `en` (`15,090 / 2,700`, **nhãn người gán 100%**) | `NoMIRACL`: `18` langs (thường lọc 8) + `MEMERAG`: `5` langs (`2,288` câu, không có train lớn) |
| **Độ đo chính thức** | `Character-IoU`, `AP`, `Span-F1`, `Example-F1` (tất định 100%, không cần LLM judge) | `HR / ER` (`NoMIRACL`) và `Balanced Accuracy` (`MEMERAG`) |
| **Khả thi trên `RTX 5060 8GB` + `L4`** | **Xuất sắc:** Encoder `307M` (`<4 GB VRAM` pilot local; `~13–15p/epoch` trên L4) | Nặng: yêu cầu inference/fine-tune LLM sinh `7B–8B` trên hàng nghìn mẫu |
| **Dư địa vượt baseline** | **Rộng ở cả 2 bộ:** `PsiloQA` `mmBERT-base` `62.34% IoU` (`AP-IoU = +12.41` đpt); `RAGTruth` `Span-F1` `52.7–58.93%` (Summ Recall chỉ `35.47%`) | Lệch: `NoMIRACL` rộng nhưng `MEMERAG` hẹp nếu so `STEMF` (`75.6%` vs `72B 77.8%`) |
| **Giá trị Demo cuối kỳ** | Tô sáng trực tiếp cụm từ/niên đại/số liệu ảo giác; `mmBERT` phủ >1,800 ngôn ngữ (gồm `vi`) | Chỉ hiển thị từ chối hoặc nhãn đúng/sai cấp câu |

---

## 2. Bảng Điểm Baseline Gốc & Tách Bạch Độ Đo (Zero Metric Mixing)

> [!IMPORTANT]
> Tuyệt đối không trộn lẫn **Character-IoU** (`PsiloQA` / `Mu-SHROOM`, macro trung bình từng mẫu rồi theo ngôn ngữ), **AP** (micro PR-AUC mức ký tự), **Span-F1** (`RAGTruth`, micro ký tự trên toàn bộ 2,700 mẫu test) và **Example/Response-level F1** (nhị phân cả câu trả lời). Dấu `(†)` đánh dấu mô hình huấn luyện mở rộng thêm dữ liệu ngoài benchmark chuẩn (*không apples-to-apples*).

### 2.1. `PsiloQA` — 14 Ngôn ngữ, 2,897 mẫu `test` [@rykov2025psiloqa]

| Mô hình / Hệ thống | Nhóm & Chế độ | EN IoU (%) | Mean 14-lang IoU (%) | EN AP (%) | Mean 14-lang AP (%) | Nguồn |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `MSP (MaxProb)` | UQ (tune ngưỡng `val`) | 45.69 | 34.54 | — | — | [@rykov2025psiloqa] |
| `CCP` | UQ (tune ngưỡng `val`) | 45.69 | 34.74 | 62.52 | — | [@rykov2025psiloqa] |
| `Focus` | UQ (tune ngưỡng `val`) | 45.69 | 36.83 | 63.61 | 52.30 | [@rykov2025psiloqa] |
| `FActScore (GPT-4o)` | LLM Judge (atomic facts) | 25.84 | 23.95 | 62.38 | — | [@rykov2025psiloqa] |
| `Qwen2.5-32B-Instruct` | LLM Judge (3-shot) | 39.98 | 38.33 | — | — | [@rykov2025psiloqa] |
| `lettuce-detect-base` (v1) | Encoder (0-shot từ `RAGTruth` EN) | 43.28 | 37.20 | 54.21 | 41.48 | [@rykov2025psiloqa] |
| `ModernBERT-base` | Encoder (SFT `PsiloQA` 14 langs) | 68.23 | 58.61 | — | — | [@rykov2025psiloqa] |
| **`mmBERT-base`** *(Baseline lõi)* | **Encoder 307M (SFT `PsiloQA`)** | **70.67** | **62.34** | **84.88** | **74.75** | [@rykov2025psiloqa] |
| `LettuceDetect-v2-Qwen-2B` `(†)` | Generative `Qwen3.5-2B` (đa miền v2) | 72.40 | 68.90 | — | — | [@kovacs2026lettucedetectv2] |

*(Ghi chú chất lượng nhãn: thẩm định 100 mẫu EN của `PsiloQA` cho đồng thuận 3 người `76.8% IoU / 80.1% AP`; nhãn tự động GPT-4o khớp đồng thuận người `71.0% IoU / 84.3% AP`. Dấu `(†)` cho biết `LettuceDetect v2` dùng thêm 66,368 mẫu tổng hợp ngoài miền code/tool/markdown.)*

#### Phân rã 14 Ngôn ngữ trên `PsiloQA` (`mmBERT-base` SFT)

| Ngôn ngữ | Hệ chữ | `Focus` IoU | `Qwen2.5-32B` IoU | `ModernBERT-base` IoU | **`mmBERT-base` IoU** | **`mmBERT-base` AP** | **`AP − IoU` (đpt)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ba Tư (`fa`) | Ả Rập–Ba Tư | 29.94 | 19.18 | 68.63 | **76.61** | 75.24 | −1.37 |
| Anh (`en`) | Latin | 45.69 | 39.98 | 68.23 | **70.67** | 84.88 | +14.21 |
| Phần Lan (`fi`) | Latin | 53.13 | 34.69 | 64.68 | **68.16** | 75.85 | +7.69 |
| Catalan (`ca`) | Latin | 28.37 | 51.71 | 65.70 | **67.01** | 77.22 | +10.21 |
| Ý (`it`) | Latin | 32.20 | 37.95 | 62.75 | **66.57** | 73.81 | +7.24 |
| Thụy Điển (`sv`) | Latin | 36.15 | 50.89 | 67.09 | **66.24** | 84.04 | +17.80 |
| Tây Ban Nha (`es`) | Latin | 42.24 | 40.51 | 61.69 | **66.18** | 84.84 | +18.66 |
| Trung Quốc (`zh`) | Hán tự | 27.83 | 42.77 | 56.95 | **61.58** | 73.79 | +12.21 |
| Hindi (`hi`) | Devanagari | 43.45 | 44.56 | 54.15 | **61.19** | 78.33 | +17.14 |
| Ả Rập (`ar`) | Ả Rập | 36.93 | 35.54 | 55.27 | **58.10** | 70.71 | +12.61 |
| Pháp (`fr`) | Latin | 39.26 | 31.92 | 53.90 | **56.38** | 73.52 | +17.14 |
| Đức (`de`) | Latin | 32.05 | 23.57 | 46.27 | **54.97** | 61.40 | +6.43 |
| Basque (`eu`) | Latin | 34.65 | 36.52 | 50.43 | **50.27** | 65.30 | +15.03 |
| Séc (`cs`) | Latin | 33.68 | 46.83 | 44.73 | **48.81** | 67.62 | **+18.81** |
| **TB 14 ngôn ngữ** | — | **36.83** | **38.33** | **58.61** | **62.34** | **74.75** | **+12.41** |

### 2.2. `RAGTruth` — Tiếng Anh, 2,700 mẫu `test` (900 QA / 900 D2T / 900 Summ) [@niu2024ragtruth]

| Mô hình / Hệ thống | Kiến trúc & Quy mô | Dữ liệu huấn luyện | **Example-F1 (%)** *(All / QA / D2T / Summ)* | **Span-F1 (%)** *(All / QA / D2T / Summ)* | Nguồn |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `Prompt GPT-3.5-Turbo` | LLM 0-shot | Không | 52.9 (30.8 / 77.4 / 37.1) | 12.8 (12.1 / 14.6 / 10.3) | [@niu2024ragtruth] |
| `Prompt GPT-4-Turbo` | LLM 0-shot | Không | 63.4 (45.6 / 78.3 / 47.6) | 28.3 (32.6 / 28.2 / 24.3) | [@niu2024ragtruth] |
| `Finetuned Llama-2-13B` | Generative 13B | `RAGTruth` train | 78.7 (68.2 / 88.1 / 59.1) | 52.7 (58.2 / 53.5 / 38.6) | [@niu2024ragtruth] |
| `LettuceDetect-base-v1` | `ModernBERT-base` (150M) | `RAGTruth` train | 76.07 (65.52 / 87.89 / 50.52) | 55.44 (61.50 / 57.39 / 36.71) | [@kovacs2025lettucedetect] |
| **`LettuceDetect-large-v1`** | **`ModernBERT-large` (396M)** | `RAGTruth` train | **79.22** (70.18 / 88.54 / 59.69) | **58.93** (64.41 / 60.04 / 44.63) | [@kovacs2025lettucedetect] |
| `LettuceDetect-v2-mmBERT` `(†)` | `mmBERT-base` (307M) | Đa miền v2 (+66K) | — | 52.8 *(lát cắt RAGTruth)* | [@kovacs2026lettucedetectv2] |
| `LettuceDetect-v2-Qwen-2B` `(†)` | `Qwen3.5-2B` Gen | Đa miền v2 (+66K) | 81.8 (All) | 57.4 (P 60.1 / R 54.8) | [@kovacs2026lettucedetectv2] |
| `MVA` (7B/8B) | Frozen Attn + Enc-CRF | `RAGTruth` train | — | 50.7 *(Token-F1; Summ 41.5)* | [@ogasa2025mva] |
| `RL4HS / CAPO-7B` | `Qwen2.5-7B` CoT+RL | `RAGTruth` train | — | 55.9 *(macro)* / 56.9 (56.4 / 60.4 / 50.9) | [@su2026rl4hs] |
| `RL4HS / CAPO-14B` | `Qwen2.5-14B` CoT+RL | `RAGTruth` train | — | 58.3 (54.8 / 62.6 / 57.6) | [@su2026rl4hs] |
| `RLSeek` (7B / 14B) | `Qwen2.5` Quote-RL | `RAGTruth` train | +2.4 / +2.0 đpt vs CAPO | +2.5 / +3.1 đpt vs CAPO | [@huang2026rlseek] |
| `SOPO-4B` `(†)` | `Qwen3-4B` Socratic RL | `RAGTruth` + Teacher | 84.8 *(D2T 92.0)* | **63.3** (63.9 / 66.0 / 55.7) | [@dong2026sopo] |

---

## 3. Phân tích Lỗi Kiến trúc 4 Tầng (First-Principles Error Analysis)

1. **Mất cân bằng lớp 10× & phân mảnh ranh giới subword:**
   - Tỷ lệ token dương chỉ `~3.0–5.6%` trên `RAGTruth` (Summ thấp nhất `3.0%`) nhưng lên tới `~53%` trên `PsiloQA_en`. Với `BCE` chuẩn, tại điểm khởi tạo $p = 0.5$ trên `RAGTruth`, **96%** độ lớn gradient thuộc về lớp nền âm → kéo tụt Recall của `LettuceDetect-large-v1` trên `Summarization` xuống **`35.47%`** (Precision `60.17%`).
   - Dự đoán độc lập từng token dễ cắt đứt giữa hư từ/mạo từ hoặc lệch 1–2 token biên (gây tụt IoU mạnh trên `50,000` đoạn ngắn `< 5` từ của `PsiloQA`), tạo khoảng cách trung bình **`+12.41` đpt `AP − IoU`** (`+18.81` trên `cs`, `+18.66` trên `es`). Ngoài ra, tác giả `mmBERT` [@marone2025mmbert] ghi nhận tokenizer Gemma-2 (`256K`) **chưa thêm khoảng trắng tiền tố (*prefix space*)** trong tiền huấn luyện, làm mờ ranh giới từ trên tác vụ gán nhãn chuỗi.
2. **Điểm mù cửa sổ trượt `128` token trong `mmBERT` / `ModernBERT`:**
   - Dù hỗ trợ cửa sổ `8,192` tokens, **2/3 số tầng (15/22 tầng ở bản `base`)** chỉ dùng *local sliding window = 128*; chú ý toàn cục chỉ có ở mỗi tầng thứ 3 (7–8 tầng). Trên `RAGTruth Summarization` (`723–2,063` tokens) và `Data2txt` (`788–1,499` tokens), token ở Answer nằm xa Context `>128` token nên bị khóa hoàn toàn khỏi Context ở 15/22 tầng.
3. **Biên độ đa ngôn ngữ & phi-Latin (`27.80` đpt):**
   - `mmBERT-base` trải dài từ `fa` (`76.61%`) và `en` (`70.67%`) xuống `cs` (`48.81%`), `eu` (`50.27%`), `de` (`54.97%`), `fr` (`56.38%`), `ar` (`58.10%`). Phân bố dữ liệu lệch (`en` ~23K vs `de` ~1.5K) cộng hình thái chắp dính/biến hình làm tăng phân mảnh subword.
   - *(Lưu ý chọn backbone: `EuroBERT` bỏ sót 6/14 ngôn ngữ `PsiloQA` gồm `ca, cs, eu, fa, fi, sv`; `mDeBERTa-v3-base` kẹt ngữ cảnh 512 và disentangled attention không tương thích FlashAttention-2/SDPA tối ưu trên chuỗi 2K.)*
4. **Bẫy tương đồng trên lỗi `Conflict` vs. bẫy trôi chảy trên `Subtle Baseless`:**
   - Công trình `Input-Side EviAlign` [@yamada2026evialign] chứng minh căn chỉnh tương đồng cosine hoạt động khá trên `Baseless` (`1.96–2.21/3`) nhưng sụp đổ trên `Conflict` (`0.39/3`, vì *"1987"* vs *"1989"* hoặc *"tăng"* vs *"giảm"* có cosine rất cao trong cùng khung cú pháp). Hơn nữa, `Subtle Conflict` cực hiếm (chỉ 16/1,533 đoạn test `RAGTruth`).

---

## 4. Khảo sát Cải tiến Đơn Mô-đun (2025–2026) & Khoảng Trống Nghiên Cứu

- **Nhánh RL sinh CoT tiếng Anh (`RL4HS` [@su2026rl4hs], `RLSeek` [@huang2026rlseek], `SOPO` [@dong2026sopo]):** Nâng mạnh `Span-F1` (`55.9% → 63.3%`) nhưng đòi hỏi LLM `4B–14B`, online RL rollout nặng (vượt quá 1 GPU 8–24GB `$0 API`), suy luận CoT chậm và chưa đánh giá trên 14 ngôn ngữ `PsiloQA`.
- **Nhánh đặc trưng nội tại / alignment (`MVA` [@ogasa2025mva], `REFIND` [@lee2025refind], `Input-Side EviAlign` [@yamada2026evialign]):** `MVA` đòi trích ma trận attention toàn phần của LLM 7B–8B; `REFIND` không giám sát (chưa học ranh giới); `EviAlign` phụ thuộc SRL tiếng Anh và kém trên `Conflict`.
- **Cảnh báo từ thực nghiệm âm tính:**
  - `BERT-CRF` / `BiLSTM-CRF` trên nhãn BIO cực mất cân bằng dễ sụp đổ Recall tại `B-HALL` (`0.07–0.18`).
  - `HalluciNauts` [@vo2026hallucinauts] cho thấy chồng quá nhiều trọng số loss phụ (`boundary + record`) có thể làm tụt điểm trên tập test thật so với hàm mục tiêu tinh gọn.

**White space mục tiêu:** Chưa có công trình nào nâng cấp trực tiếp kiến trúc **Encoder đa ngôn ngữ 1 lượt truyền xuôi (`mmBERT-base 307M`)** để giải quyết đồng thời *(i)* điểm mù cửa sổ 128 token & bẫy cosine trên `Conflict`, *(ii)* phân mảnh subword/Gemma-2 & ranh giới đoạn ngắn, và *(iii)* mất cân bằng lớp 10×.

---

## 5. Đặc tả Toán học Mô hình Đề xuất: `CrossSpan-mmBERT`

Gộp tinh gọn **Phương án 1 (`Bi-Span-mmBERT`)** + **Phương án 2 (`CrossVerify-mmBERT`)** thành **một encoder duy nhất** trên `jhu-clsp/mmBERT-base` (`306.94M` gốc + `7.72M = +2.52%` tham số gồm `+4.73M` Cross-Verification và `+2.99M` Word-Aware Adapter + Bounded Biaffine + Response Gate, 1 lượt forward pass, thực đo `6.28–6.40 GB VRAM` trên RTX 5060 8GB ở `max_length=1536, bs=2, BF16 + gradient checkpointing`).

*(Ghi chú lưu trữ: **Phương án 3 `HybridBidir-CSR-Qwen3-1.7B`** — mở 7/28 tầng trên bán-hai chiều của Qwen3-1.7B kết hợp Internal Log-CSR — được giữ lại trong mục Future Work vì tốn compute gấp ~10× (`~2.7h/epoch` L4, `~9.2h/epoch` RTX 5060 QLoRA) và tiềm ẩn rủi ro `silent causal-mask fallback`.)*

### 5.1. Đầu vào & Segment Role Embeddings
Định dạng: `[CLS] Context [SEP] Question [SEP] Answer [SEP]` (bảo toàn 100% Answer, chỉ cắt Context nếu vượt `max_length`), cộng vector nhúng vai trò học được $r_{\text{ctx}}, r_{\text{q}}, r_{\text{ans}} \in \mathbb{R}^{d}$ ($d=768$) vào token embedding.

### 5.2. Thành phần 1 — Khối Đối chiếu Chéo Bất đối xứng (`Answer → Context Cross-Verification`)
Sau tầng 22 của `mmBERT-base`, tách $H_C \in \mathbb{R}^{T_C \times d}$ (Context + Question) và $H_A \in \mathbb{R}^{T_A \times d}$ (Answer). Một tầng Full Multi-Head Cross-Attention bắt buộc 100% token Answer quét toàn bộ ngữ cảnh dài $T_C$:
$$A^{(h)} = \operatorname{softmax}\!\left(\frac{(H_A W_Q^{(h)})(H_C W_K^{(h)})^\top}{\sqrt{d_k}}\right) \in \mathbb{R}^{T_A \times T_C}, \quad E_A = \operatorname{Concat}_h(A^{(h)} H_C W_V^{(h)}) W_O$$
Rút trích hai tín hiệu căn cứ khả vi từ trung bình attention $\bar{A} = \frac{1}{H}\sum_h A^{(h)}$: đỉnh căn chỉnh $a_t^{\max} = \max_j \bar{A}_{t,j}$ và entropy phân tán ngữ cảnh chuẩn hóa $H_t^{\text{ctx}} = -\frac{1}{\log T_C}\sum_j \bar{A}_{t,j}\log(\bar{A}_{t,j}+\epsilon)$. Ghép vector so sánh dữ kiện bất đối xứng qua LayerScale ($\gamma = 0.01$ ban đầu chống sốc gradient):
$$z_t = \big[h_t;\; e_t;\; |h_t - e_t|;\; h_t \odot e_t;\; a_t^{\max};\; H_t^{\text{ctx}}\big] \in \mathbb{R}^{4d+2}$$
$$h_t^{\text{cv}} = h_t + \gamma \odot \operatorname{GELU}(\operatorname{LayerNorm}(W_{\text{cv}} z_t))$$
*Phân tách trực quan:* Faithful ($a_t^{\max}$ cao, $|h_t - e_t|$ nhỏ) · **Conflict** ($a_t^{\max}$ cao, $|h_t - e_t|$ lớn) · **Baseless** ($a_t^{\max}$ thấp, $H_t^{\text{ctx}}$ cao).

### 5.3. Thành phần 2 — Bộ thích ứng Mức Từ & Đầu Đọc Biaffine Hữu hạn (`Word-Aware + Bounded Biaffine`)
- **Word-Aware Subword Residual Adapter:** Gom các subword thuộc cùng 1 từ $W(t)$ theo ranh giới khoảng trắng/Unicode từ `offset_mapping` (fallback 1 token cho CJK/không khoảng trắng):
  $$\alpha_k = \frac{\exp(w_a^\top \tanh(W_a h_k^{\text{cv}}))}{\sum_{r \in W(t)} \exp(w_a^\top \tanh(W_a h_r^{\text{cv}}))}, \quad u_{W(t)} = \sum_{k \in W(t)} \alpha_k h_k^{\text{cv}}, \quad \tilde{h}_t = \operatorname{LN}\big(h_t^{\text{cv}} + g_t \odot W_p [h_t^{\text{cv}}; u_{W(t)}]\big)$$
- **Bounded-Width Biaffine Span-Token Head ($L_{\max} = 32, d_s = 192$):** Chấm điểm trực tiếp mọi cặp ranh giới $(i,j)$ thỏa $0 \le j - i < L_{\max}$:
  $$S(i, j) = (q_i^{(s)})^\top U q_j^{(e)} + v_s^\top q_i^{(s)} + v_e^\top q_j^{(e)} + b_{\text{len}}(j - i)$$
  Khởi tạo bias tại $-\log((1-\pi)/\pi) \approx -5.0$ để tránh sụp đổ gradient do tỷ lệ ô dương cực thấp. Hợp nhất trơn với nhánh token khi suy luận:
  $$\hat{p}_t = \lambda\, p_t^{\text{tok}} + (1-\lambda)\max_{i \le t \le j,\, j-i < L_{\max}} \sigma(S(i, j))$$

### 5.4. Thành phần 3 — Hàm Mất mát Khớp Độ đo (`Calibrated BCE + Batch-Micro Soft-IoU + Response Gate`)
$$\mathcal{L}_{\text{MicroSoftIoU}}(p, y) = 1 - \frac{\sum_{b,t} p_{b,t} y_{b,t} + \epsilon}{\sum_{b,t} (p_{b,t} + y_{b,t} - p_{b,t} y_{b,t}) + \epsilon} \quad (\text{trả } 0 \text{ nếu toàn batch sạch})$$
$$\mathcal{L} = \mathcal{L}_{\text{BCE}}^{\text{tok}} + \beta_1 \mathcal{L}_{\text{MicroSoftIoU}}^{\text{tok}} + \beta_2(e) \mathcal{L}_{\text{Focal}}^{\text{biaffine}} + \beta_3 \mathcal{L}_{\text{BCE}}^{\text{resp}}(p_{\text{resp}}, y_{\text{resp}})$$
trong đó $\beta_2(e)$ tăng tuyến tính trong 0.5 epoch đầu (warmup) và $p_{\text{resp}} = \sigma\big(\operatorname{LogSumExp}_{t=1}^{T_A}(\tau z_t^{\text{tok}})/\tau + w_r^\top \bar{h}_A\big)$ là cổng lọc mức phản hồi. *(Lưu ý: biến thể `v1` dùng `Focal BCE` + `Per-Sample Clean-IoU` đã bị loại bỏ sau kiểm chứng pilot vì làm sụp đổ calibration trên `RAGTruth Summary` — xem chi tiết trong [`docs/proposal_validation_report.md`](proposal_validation_report.md).)* Nhánh điều chuẩn phản thực đổi ngữ cảnh trong batch ($\mathcal{L}_{\text{CF}}$, biên $m = 0.4$) được giữ như biến thể ablation mở rộng tùy chọn.

### 5.5. Thang Ablation Study (`A0` → `A4`)
| Mã | Cấu hình | Mục tiêu kiểm chứng |
| :-: | :--- | :--- |
| `A0` | `mmBERT-base` + Linear Token Head + BCE | Tái lập baseline công bằng (`apples-to-apples`) |
| `A1` | `A0` + `Batch-Micro Soft-IoU` (`0.25`) | Tối ưu độ chồng lấn span mà không làm méo calibration |
| `A2` | `A1` + `Cross-Verification` (Role Emb + Cross-Attn + Fact-Comp) | Phá điểm mù 128 token & lỗi `Conflict` trên ngữ cảnh dài |
| `A3` | `A2` + `Word-Aware Adapter` + `Bounded Biaffine (L_max=32)` | Đóng khoảng cách `AP − IoU` & lỗi ranh giới subword |
| `A4` | `A3` + `Response Gate` (`CrossSpan-mmBERT Full`) | Tăng đồng thời `Example-F1` và độ sạch trên mẫu không lỗi |
