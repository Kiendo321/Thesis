# ĐỀ CƯƠNG CHI TIẾT KHÓA LUẬN TỐT NGHIỆP

## 1. Thông tin chung & Đặt vấn đề (Motivation)

| Hạng mục | Nội dung |
| :--- | :--- |
| **Tên đề tài (Tiếng Anh)** | *CrossSpan-mmBERT: Unified Cross-Verification and Boundary-Aware Span-Level Hallucination Detection for Multilingual RAG* |
| **Tên đề tài (Tiếng Việt)** | *Phát hiện Ảo giác Mức Đoạn có Căn cứ cho Hệ thống RAG Đa ngôn ngữ bằng Đối chiếu Chéo Bất đối xứng và Định vị Ranh giới* |
| **Sinh viên thực hiện** | Đỗ Trung Kiên — MSSV: `23020085` — Lớp: `K68-IT1` |
| **Giảng viên hướng dẫn** | Cô Nguyễn Thị Hậu — Bộ môn Các Hệ thống Thông tin, Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN (VNU-UET) |
| **Thời gian thực hiện** | 12/2026 – 04/2027 (14 tuần thực thi chính, cam kết 20 giờ/tuần; Hạn Demo: ~03–04/2027) |
| **Tài nguyên tính toán** | Laptop `NVIDIA GeForce RTX 5060 Laptop GPU` (8 GB VRAM) + `Google Colab Pro` (L4 24 GB / A100 40 GB), **100% mô hình mã nguồn mở (`$0 API`)** |

### Tính cấp thiết và cầu nối với bài toán *Thuyết minh Du lịch Đa ngôn ngữ Tin cậy*

Trong các hệ thống **Truy xuất Tăng cường Sinh xuyên ngôn ngữ** (*Cross-lingual Retrieval-Augmented Generation* — RAG) phục vụ thuyết minh văn hóa và du lịch đa ngôn ngữ, người dùng đòi hỏi câu trả lời vừa tự nhiên, vừa trung thực tuyệt đối với tư liệu gốc (niên đại, địa danh, con số, nhân vật lịch sử). Tuy nhiên, các nghiên cứu thực nghiệm gần đây chỉ ra rằng ngay cả khi hệ thống truy xuất cung cấp đúng tài liệu nguồn, mô hình ngôn ngữ lớn (LLM) vẫn thường xuyên phát sinh **ảo giác không trung thực với ngữ cảnh** (*faithfulness hallucination*) — gồm cả việc bịa đặt chi tiết không có trong nguồn (*baseless info*) lẫn bóp méo trực tiếp số liệu/dữ kiện trong nguồn (*factual conflict*) [@huang2025hallucinationsurvey; @niu2024ragtruth].

Xuất phát từ định hướng nghiên cứu rộng *Trustworthy Cross-lingual RAG for Multilingual Tourism Narration* và tiếp thu góp ý trực tiếp của GVHD ngày 25/12/2026 (*ưu tiên thu hẹp phạm vi về một bài toán chuẩn có bộ dữ liệu công khai và phép so sánh công bằng thay vì ghép nối nhiều mô-đun rời rạc*), khóa luận này tập trung giải quyết sâu **nút thắt lõi quyết định độ tin cậy**: **Phát hiện ảo giác mức đoạn đa ngôn ngữ có căn cứ** (*Grounded Multilingual Span-Level Hallucination Detection*). Thay vì chỉ trả về một nhãn nhị phân mơ hồ (*Có/Không*) cho cả đoạn thuyết minh hoặc tốn chi phí lớn gọi LLM đóng làm trọng tài (*LLM-as-a-judge*), mô hình đề xuất xác định chính xác từng cụm từ/đoạn ký tự không được hỗ trợ bởi ngữ cảnh trong **một lượt truyền xuôi duy nhất** (*single forward pass*), sau đó được tích hợp vào bản Demo kiểm chứng thuyết minh du lịch Việt–Anh–Pháp ở giai đoạn cuối kỳ.

---

## 2. Tổng quan Bài báo Lõi (2024–2026) & Ba Khoảng trống Kỹ thuật

### 2.1. Các công trình nền tảng (Key Papers)

Khóa luận neo trực tiếp vào nhóm công trình hội nghị A/A\* giai đoạn 2024–2026 có dữ liệu và mã nguồn mở tái lập được:

1. **`RAGTruth` [@niu2024ragtruth] (ACL 2024 Main):** Bộ ngữ liệu chuẩn vàng gồm 17,790 phản hồi tự nhiên (15,090 `train` / 2,700 `test`, **gán nhãn thủ công bởi con người**) trên 3 tác vụ RAG (*QA*, *Data-to-Text*, *Summarization*), định nghĩa 4 loại ảo giác (*Evident/Subtle Conflict* và *Evident/Subtle Baseless Info*). Nghiên cứu chỉ ra mô hình mã nguồn mở tinh chỉnh (`Llama-2-13B`: `52.7%` Span-F1) vượt xa prompt `GPT-4-Turbo` (`28.3%` Span-F1), nhưng độ chính xác ở mức đoạn vẫn còn rất thấp trên *Summarization* (`38.6%`).
2. **`PsiloQA` [@rykov2025psiloqa] (Findings of EMNLP 2025):** Bộ dữ liệu phát hiện ảo giác mức đoạn đa ngôn ngữ quy mô lớn đầu tiên phủ **14 ngôn ngữ** (`ar, ca, cs, de, en, es, eu, fa, fi, fr, hi, it, sv, zh`) với 63,792 mẫu `train`, 3,355 `val` và 2,897 `test`, kèm đầy đủ ngữ cảnh tham chiếu (`wiki_passage`), câu hỏi, câu trả lời LLM và nhãn ký tự. Nghiên cứu khẳng định các bộ mã hóa tinh chỉnh (*encoder SFT*), nổi bật là `mmBERT-base` [@marone2025mmbert], đạt `62.34%` Character-IoU trung bình — vượt xa `Qwen2.5-32B` 3-shot (`38.33%`) và các phương pháp bất định (`Focus`: `36.83%`).
3. **`LettuceDetect` [@kovacs2025lettucedetect] (2025; mở rộng v2 [@kovacs2026lettucedetectv2]):** Đóng khung phát hiện ảo giác RAG thành bài toán phân loại chuỗi cấp token trên encoder cửa sổ dài (`ModernBERT` / `mmBERT`, 8,192 tokens). Bản `LettuceDetect-large-v1` (`396M`) đạt `58.93%` Span-F1 (`79.22%` Example-F1) trên `RAGTruth` trong khi nhanh hơn nhiều lần LLM judge. Tuy nhiên, kiến trúc vẫn giữ đầu phân loại `Linear + BCE` độc lập từng token.
4. **`Mu-SHROOM` [@vazquez2025mushroom] & `REFIND` [@lee2025refind] (SemEval @ ACL 2025):** Chuẩn hóa bài toán định vị span đa ngôn ngữ trên 14 thứ tiếng (không kèm sẵn `context`) và minh họa hướng không giám sát dựa trên *Context Sensitivity Ratio* (`CSR`) của LLM đóng băng.
5. **Nhóm suy luận & học tăng cường gần đây (`MVA` [@ogasa2025mva], `RL4HS` [@su2026rl4hs] ICLR 2026, `RLSeek` [@huang2026rlseek] ACL 2026, `SOPO` [@dong2026sopo]):** Đẩy mạnh `Span-F1` trên `RAGTruth` tiếng Anh thông qua tối ưu chính sách (GRPO/Socratic RL) với chuỗi suy luận (*Chain-of-Thought*) trên LLM `4B–14B` (`55.9% → 63.3%` Span-F1). Hạn chế cốt lõi là yêu cầu tài nguyên tính toán lớn, suy luận tự hồi quy chậm và chưa giải quyết quy mô 14 ngôn ngữ.
6. **Phân tích căn chỉnh bằng chứng (`Input-Side EviAlign` [@yamada2026evialign]):** Chỉ ra thất bại nghiêm trọng của phương pháp căn chỉnh tương đồng *cosine* khi đối mặt ảo giác mâu thuẫn dữ kiện (*Conflict*: `0.39/3` điểm so với `1.96–2.21/3` trên *Baseless*).

### 2.2. Bảng điểm Baseline Gốc đã Công bố (Tách bạch hoàn toàn từng độ đo)

> *Lưu ý phương pháp luận:* Khóa luận tách bạch nghiêm ngặt **Character-IoU** (macro theo mẫu và ngôn ngữ trên `PsiloQA`), **AP** (micro PR-AUC mức ký tự), **Span-F1** (micro mức ký tự trên `RAGTruth`), và **Example-F1** (nhị phân cả phản hồi). Ký hiệu `(†)` đánh dấu mô hình huấn luyện mở rộng thêm dữ liệu ngoài benchmark chuẩn (*không so sánh ngang bằng*).

**Bảng 1 — Baseline trên `PsiloQA` (14 ngôn ngữ, 2,897 mẫu `test`):**

| Mô hình / Hệ thống | Nhóm & Chế độ | EN IoU (%) | Mean 14-lang IoU (%) | EN AP (%) | Mean 14-lang AP (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Focus` [@rykov2025psiloqa] | UQ (tune ngưỡng `val`) | 45.69 | 36.83 | 63.61 | 52.30 |
| `FActScore (GPT-4o)` [@rykov2025psiloqa] | LLM Judge | 25.84 | 23.95 | 62.38 | — |
| `Qwen2.5-32B-Instruct` [@rykov2025psiloqa] | LLM Judge (3-shot) | 39.98 | 38.33 | — | — |
| `lettuce-detect-base` (v1) [@rykov2025psiloqa] | Encoder (0-shot `RAGTruth`) | 43.28 | 37.20 | 54.21 | 41.48 |
| `ModernBERT-base` [@rykov2025psiloqa] | Encoder (SFT `PsiloQA`) | 68.23 | 58.61 | — | — |
| **`mmBERT-base`** *(Baseline chính)* [@rykov2025psiloqa] | **Encoder 307M (SFT `PsiloQA`)** | **70.67** | **62.34** | **84.88** | **74.75** |
| `LettuceDetect-v2-Qwen-2B` `(†)` [@kovacs2026lettucedetectv2] | Generative `2B` (đa miền v2) | 72.40 | 68.90 | — | — |

**Bảng 2 — Baseline trên `RAGTruth` (Tiếng Anh, 2,700 mẫu `test`: 900 QA / 900 D2T / 900 Summ):**

| Mô hình / Hệ thống | Kiến trúc & Quy mô | Example-F1 (%) *(All / QA / D2T / Summ)* | Span-F1 (%) *(All / QA / D2T / Summ)* |
| :--- | :--- | :---: | :---: |
| `Prompt GPT-4-Turbo` [@niu2024ragtruth] | LLM 0-shot | 63.4 (45.6 / 78.3 / 47.6) | 28.3 (32.6 / 28.2 / 24.3) |
| `Finetuned Llama-2-13B` [@niu2024ragtruth] | Generative `13B` | 78.7 (68.2 / 88.1 / 59.1) | 52.7 (58.2 / 53.5 / 38.6) |
| `LettuceDetect-base-v1` [@kovacs2025lettucedetect] | `ModernBERT-base` (`150M`) | 76.07 (65.52 / 87.89 / 50.52) | 55.44 (61.50 / 57.39 / 36.71) |
| **`LettuceDetect-large-v1`** [@kovacs2025lettucedetect] | **`ModernBERT-large` (`396M`)** | **79.22** (70.18 / 88.54 / 59.69) | **58.93** (64.41 / 60.04 / 44.63) |
| `RL4HS / CAPO-7B` [@su2026rl4hs] | `Qwen2.5-7B` CoT+RL | — | 56.9 (56.4 / 60.4 / 50.9) |
| `RL4HS / CAPO-14B` [@su2026rl4hs] | `Qwen2.5-14B` CoT+RL | — | 58.3 (54.8 / 62.6 / 57.6) |
| `SOPO-4B` `(†)` [@dong2026sopo] | `Qwen3-4B` Socratic RL | 84.8 *(D2T 92.0)* | 63.3 (63.9 / 66.0 / 55.7) |

### 2.3. Ba khoảng trống kỹ thuật & giả thuyết nghiên cứu cốt lõi

Tổng hợp phân tích lỗi từ các công trình trên cho thấy nhánh encoder đa ngôn ngữ hiệu năng cao (`mmBERT-base 307M`) vẫn đang chịu 3 điểm nghẽn kiến trúc chưa được giải quyết triệt để:

1. **Mất cân bằng lớp 10× và khoảng cách `AP − IoU` lớn (`+12.41` đpt):** Tỷ lệ token dương chỉ `~3.0–5.6%` trên `RAGTruth` nhưng lên tới `~53%` trên `PsiloQA_en`. Hàm `BCE` độc lập từng token dồn ~96% gradient khởi tạo vào lớp nền âm (kéo Recall của `LettuceDetect-large-v1` trên *Summarization* xuống chỉ còn **`35.47%`**) và gây phân mảnh ranh giới trên các đoạn ngắn dưới 5 từ — càng trầm trọng hơn khi bộ tách từ Gemma-2 của `mmBERT` chưa bổ sung *prefix space* trong tiền huấn luyện [@marone2025mmbert]. Trên `PsiloQA`, điều này tạo chênh lệch `AP − IoU` lên tới `+18.81` đpt ở tiếng Séc (`cs`) và `+18.66` đpt ở tiếng Tây Ban Nha (`es`).
2. **Điểm mù cửa sổ trượt cục bộ `128` token trên ngữ cảnh dài:** Trong `mmBERT-base` và `ModernBERT`, 2/3 số tầng chú ý (15/22 tầng bản `base`) bị giới hạn ở cửa sổ cục bộ 128 token; chỉ mỗi tầng thứ 3 mới có chú ý toàn cục. Trên tài liệu dài `700–2,000` tokens (`RAGTruth Summarization`, `Data-to-Text`), token thuộc câu trả lời mất khả năng đối chiếu trực tiếp với ngữ cảnh nguồn ở đa số tầng.
3. **Bẫy tương đồng trên lỗi `Conflict` vs. bẫy trôi chảy trên `Baseless`:** Các cặp mâu thuẫn số liệu/niên đại (*"1987"* vs *"1989"*) có độ tương đồng ngữ nghĩa bề mặt rất cao trong cùng khung cú pháp, khiến cơ chế self-attention thuần túy khó phân biệt nếu thiếu phép so sánh vector bất đối xứng và tín hiệu tập trung chú ý [@yamada2026evialign].

---

## 3. Phát biểu Bài toán, Câu hỏi Nghiên cứu & Phạm vi

### 3.1. Phát biểu Bài toán (Problem Formulation)

Cho bộ ba đầu vào gồm **ngữ cảnh bằng chứng** $C$, **câu hỏi/yêu cầu** $Q$ và **câu trả lời ứng viên** $A$ (gồm $M$ ký tự và $T_A$ subword tokens) thuộc ngôn ngữ $l \in \mathcal{L}$. Mục tiêu là học **một mô hình mã hóa đơn lẻ** $f_\theta(C, Q, A)$ dự đoán đồng thời:
1. Xác suất ảo giác mức token/ký tự $p(y_t = 1 \mid C, Q, A)$ để trích xuất tập đoạn ảo giác $S = \{(s_k, e_k)\}$.
2. Xác suất ảo giác mức phản hồi $p(y_{\text{resp}} = 1 \mid C, Q, A) \in [0, 1]$ dùng làm cổng lọc báo động giả cho các câu trả lời sạch.

### 3.2. Các Câu hỏi Nghiên cứu (Research Questions)

- **RQ1 (Khắc phục mất cân bằng & ranh giới span):** Việc kết hợp hàm mất mát khớp độ đo (`Calibrated BCE + Batch-Micro Soft-IoU`), bộ thích ứng mức từ (*Word-Aware Subword Residual Adapter*) và đầu đọc *Bounded-Width Biaffine* giúp thu hẹp khoảng cách `AP − IoU` trên `PsiloQA` và cải thiện Recall trên `RAGTruth` như thế nào so với `Linear + BCE` chuẩn?
- **RQ2 (Đối chiếu chéo trên ngữ cảnh dài & lỗi mâu thuẫn):** Khối đối chiếu chéo bất đối xứng (*Answer → Context Full Cross-Attention*) kèm vector tương tác NLI ($|h - e|, h \odot e$) và thống kê entropy chú ý ($a^{\max}, H^{\text{ctx}}$) cải thiện hiệu năng ra sao trên nhóm ngữ cảnh dài (*Summarization/Data-to-Text*) và tách biệt nhóm lỗi `Conflict` vs. `Baseless`?
- **RQ3 (Khái quát hóa đa ngôn ngữ & chuyển giao):** Mô hình đề xuất `CrossSpan-mmBERT` (`307M + ~3%` tham số) có cải thiện đồng đều trên nhóm ngôn ngữ khó/phi-Latin (`cs, eu, de, fr, ar, hi, zh`) của `PsiloQA`, chuyển giao zero-shot tốt sang `MEMERAG` / `Mu-SHROOM`, và duy trì độ trễ suy luận thực tế trên 1 GPU phổ thông không?

### 3.3. Phạm vi (In-Scope & Out-of-Scope)

- **Trong phạm vi (In-Scope):** Phát hiện ảo giác mức đoạn có căn cứ trên 2 public benchmarks chính (`PsiloQA`, `RAGTruth`); so sánh *apples-to-apples* bằng 100% mô hình mã nguồn mở (`$0 API`); đánh giá chuyển giao zero-shot gọn nhẹ (`MEMERAG`, `Mu-SHROOM`) và minh họa ứng dụng trên Demo kiểm chứng bản thuyết minh du lịch Việt–Anh–Pháp ở giai đoạn cuối.
- **Ngoài phạm vi (Out-of-Scope):** Không huấn luyện lại LLM lớn hoặc chạy online RL (`4B–14B`) tốn kém; không xây thêm các mô-đun ghép nối rời rạc như bộ gán trích dẫn tự động (*Citation Attribution*) hay mô-đun sửa văn bản/từ chối (*Repair/Abstention Gate*) trong lõi nghiên cứu chính; không thuê người gán nhãn hay mua API tạo dataset quy mô lớn mới. *(Nhánh Small-LLM bán-hai chiều `Qwen3-1.7B` chỉ được ghi nhận làm hướng phát triển mở rộng — Future Work.)*

---

## 4. Hai Bộ Dữ liệu Công khai & Giao thức So sánh Công bằng

| Bộ dữ liệu | Vai trò | Ngôn ngữ | Splits chính thức | Đặc điểm nhãn | Độ đo báo cáo chính |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`s-nlp/PsiloQA`** [@rykov2025psiloqa] | Benchmark **In-Domain #1** (đa ngôn ngữ) | **14 ngôn ngữ** | `63,792` train / `3,355` val / `2,897` test | Tự động GPT-4o có lọc + context Wikipedia | Macro `Character-IoU` & `AP` |
| **`ParticleMedia/RAGTruth`** [@niu2024ragtruth] | Benchmark **In-Domain #2** (RAG chuẩn vàng) | Tiếng Anh (`en`) | `15,090` train* / `2,700` test | **100% người gán nhãn** + 4 loại ảo giác | Micro `Span-F1` & `Example-F1` |
| **`MEMERAG`** [@cruzblandon2025memerag] | Mở rộng **Zero-Shot** *(cấp câu)* | 5 ngôn ngữ | Đánh giá không train lại | Nhãn câu nhị phân + context MIRACL | `Balanced Accuracy` |
| **`Mu-SHROOM`** [@vazquez2025mushroom] | Mở rộng **Zero-Shot** *(zero-context)* | 14 ngôn ngữ | `499` val / `1,902` test | Nhãn người chấm cộng đồng (không sẵn context) | `IoU` & `Spearman ρ` |

*\*Giao thức chống rò rỉ dữ liệu:* Với `RAGTruth`, do không có tập `validation` riêng, khóa luận tách nội bộ `15,090` mẫu `train` **theo hàm băm nguồn tài liệu (`source_hash`)** — phân tầng theo tác vụ (*QA*, *Data-to-Text*, *Summarization*) — thành `13,584` train và `1,506` dev (`251` nguồn độc lập không trùng lặp ở `dev`), **khóa cứng hoàn toàn `2,700` mẫu `test` chính thức** chỉ để báo cáo kết quả cuối cùng.

---

## 5. Phương pháp Đề xuất Đơn Mô-đun: `CrossSpan-mmBERT`

Toàn bộ cải tiến được tích hợp trong **một encoder duy nhất** nền `jhu-clsp/mmBERT-base` (`307M` tham số, 22 tầng, cửa sổ `8,192` tokens, phủ `>1,800` ngôn ngữ gồm cả 14 ngôn ngữ `PsiloQA` và tiếng Việt), chỉ bổ sung **~7.72M tham số (`≈ +2.52%`)** và chạy trong **1 lượt truyền xuôi**.

```mermaid
flowchart TD
    IN["Input: [CLS] Context [SEP] Question [SEP] Answer [SEP] + Role Embeddings"] --> ENC["mmBERT-base Backbone (22 layers, 307M, SDPA)"]
    ENC --> HC["H_C: Context + Question tokens"]
    ENC --> HA["H_A: Answer tokens"]
    HC --> CV["1. Cross-Verification Block: Full Cross-Attn (A -> C) + Asymmetric Fact-Comp [h; e; |h-e|; h*e; a_max; H_ctx]"]
    HA --> CV
    CV --> WA["2a. Word-Aware Subword Residual Adapter (offset_mapping)"]
    WA --> TOK["Token Head: p_tok = sigmoid(z_tok)"]
    WA --> BIA["2b. Bounded-Width Biaffine Head (L_max = 32)"]
    WA --> GATE["3. Response Gate: p_resp (LogSumExp + Mean Pool)"]
    TOK --> FUSE["Fused Span Output + Metric-Aligned Loss (Calibrated BCE + Batch-Micro Soft-IoU + Biaffine Focal + Resp BCE)"]
    BIA --> FUSE
    GATE --> FUSE
```

### 5.1. Ba thành phần cải tiến cốt lõi

1. **Khối Đối chiếu Chéo Bất đối xứng (*Answer → Context Cross-Verification*, `+4.73M`):** Bổ sung vector nhúng vai trò đoạn (`ctx / q / ans`) và **1 tầng Full Multi-Head Cross-Attention** sau tầng 22 của `mmBERT-base`, bắt buộc 100% token trong `Answer` đối chiếu trực tiếp toàn bộ `Context + Question` (xóa điểm mù cửa sổ cục bộ 128 token ở 15/22 tầng). Từ trọng số chú ý $\bar{A}_{t,j}$, trích hai đặc trưng căn cứ khả vi $a_t^{\max} = \max_j \bar{A}_{t,j}$ và entropy phân tán $H_t^{\text{ctx}}$ rồi ghép vector tương tác bất đối xứng qua cơ chế `LayerScale` ($\gamma = 0.01$):
   $$z_t = \big[h_t;\; e_t;\; |h_t - e_t|;\; h_t \odot e_t;\; a_t^{\max};\; H_t^{\text{ctx}}\big]$$
   Thiết kế này giúp phân tách trực tiếp *Conflict* ($a_t^{\max}$ cao nhưng $|h_t - e_t|$ lớn) khỏi *Baseless* ($a_t^{\max}$ thấp và $H_t^{\text{ctx}}$ phân tán cao).
2. **Bộ thích ứng Mức Từ & Đầu Đọc Biaffine Hữu hạn (*Word-Aware + Bounded Biaffine + Response Gate*, `+2.99M`):** Gom các subword trong cùng một từ $W(t)$ theo `offset_mapping` để tự chú ý nội từ và trộn thặng dư (vá khuyết điểm thiếu *prefix space* của tokenizer Gemma-2 và phân mảnh hình thái trên `cs, eu, de, ar, hi`; fallback 1 token cho chữ Hán không dấu cách). Song song đó, thay vì CRF trên nhãn BIO vốn dễ sụp đổ Recall tại nhãn `B-HALL`, đầu đọc Biaffine giới hạn độ dài ($L_{\max} = 32$) chấm điểm trực tiếp từng cặp ranh giới $(i, j)$ và hợp nhất trơn với xác suất token:
   $$\hat{p}_t = \lambda\, p_t^{\text{tok}} + (1 - \lambda)\max_{i \le t \le j,\, j-i < L_{\max}} \sigma(S(i, j))$$
3. **Hàm Mất mát Khớp Độ đo (*Calibrated BCE + Batch-Micro Differentiable Soft-IoU + Response Gate*):** Giữ hàm mục tiêu gọn nhẹ (tránh chồng nhiều trọng số loss phụ theo bài học thực nghiệm từ `HalluciNauts` [@vo2026hallucinauts]):
   $$\mathcal{L} = \mathcal{L}_{\text{BCE}}^{\text{tok}} + \beta_1 \mathcal{L}_{\text{MicroSoftIoU}}^{\text{tok}} + \beta_2(e)\mathcal{L}_{\text{Focal}}^{\text{biaffine}} + \beta_3 \mathcal{L}_{\text{BCE}}^{\text{resp}}$$
   Trong đó `Batch-Micro Soft-IoU` tối ưu trực tiếp độ chồng lấn trên toàn mini-batch (giữ hiệu chuẩn xác suất của `BCE` trên các mẫu sạch và tránh phạt quá mạnh ở các tác vụ cực thưa như *Summarization*), còn $\beta_2(e)$ tăng tuyến tính (*warmup*) trong 0.5 epoch đầu để ổn định hội tụ.

### 5.2. Thiết kế Ablation Study & Phân tích Lỗi

Thực nghiệm được thiết kế theo thang cô lập rõ ràng (**tối thiểu 3 `random seeds`**, báo cáo trung bình ± độ lệch chuẩn và kiểm định *paired bootstrap* trên tập `test`):

| Mã | Cấu hình thí nghiệm | Đóng góp được cô lập |
| :-: | :--- | :--- |
| **`A0`** | `mmBERT-base` + Linear Token Head + BCE chuẩn | Mốc baseline đối chiếu công bằng (*apples-to-apples*) |
| **`A1`** | `A0` + `Batch-Micro Soft-IoU` (`0.25`) | Hiệu quả khớp độ đo chồng lấn & giữ hiệu chuẩn trên *Summarization* |
| **`A2`** | `A1` + `Cross-Verification Block` | Đóng góp phá điểm mù 128 token & nhận diện lỗi `Conflict` |
| **`A3`** | `A2` + `Word-Aware Adapter` + `Bounded Biaffine` | Đóng góp thu hẹp khoảng cách `AP − IoU` & lỗi ranh giới subword |
| **`A4`** | `A3` + `Response Gate` (`CrossSpan-mmBERT Full`) | Cải thiện đồng thời `Example-F1` và lọc mẫu sạch *(kèm biến thể tùy chọn `L_CF`)* |

**4 lát cắt chẩn đoán định lượng sau huấn luyện:** *(a)* `AP − IoU` trên 4 ngôn ngữ yếu nhất (`cs, eu, de, fr`), *(b)* `Span-F1` theo 4 phân vị độ dài ngữ cảnh `RAGTruth`, *(c)* tỷ lệ đoạn bị đứt gãy trên các span ngắn `< 5` từ, và *(d)* `Recall` tách riêng cho `Conflict` vs. `Baseless`.

---

## 6. Lộ trình 14 Tuần, Khả thi Phần cứng & Quản trị Rủi ro

| Giai đoạn | Thời gian | Nội dung chính & Sản phẩm |
| :--- | :--- | :--- |
| **Tuần 1–2** | `29/12 – 11/01/2027` | Dựng pipeline tái lập chuẩn, hoàn tất Baseline `A0` trên toàn bộ `PsiloQA` (`63,792` train) & `RAGTruth` (`13,584` train / `1,506` dev) trên Colab Pro L4. |
| **Tuần 3–6** | `12/01 – 08/02/2027` | Triển khai & chạy thang Ablation `A1–A4` (kèm nhánh tùy chọn điều chuẩn phản thực $\mathcal{L}_{\text{CF}}$), chốt cấu hình trên `dev`, đánh giá **3 seeds** trên `test` khóa cứng. |
| **Tuần 7–8** | `09/02 – 22/02/2027` | Đánh giá chuyển giao *zero-shot* (`MEMERAG`, `Mu-SHROOM`) và hoàn thiện phân tích lỗi 4 lát cắt định lượng. |
| **Tuần 9–11** | `23/02 – 15/03/2027` | Xây dựng **Demo Thuyết minh Du lịch Việt–Anh–Pháp** tích hợp `CrossSpan-mmBERT` tô sáng cụm từ ảo giác trực tiếp trên tư liệu nguồn; đóng băng mã nguồn. |
| **Tuần 12–14** | `16/03 – 04/2027` | Viết báo cáo toàn văn bằng LaTeX/Overleaf, rà soát trích dẫn (`report/references.bib`), chuẩn bị slide & bảo vệ khóa luận. |

### Tính khả thi tài nguyên & quản trị rủi ro
- **Chi phí:** `$0 API` (100% mô hình mã nguồn mở `mmBERT-base 307M`).
- **Phần cứng:** Laptop `RTX 5060 8GB` phục vụ viết mã, kiểm thử, pilot/ablation nhanh (`BF16 + gradient checkpointing`, `< 6.5 GB VRAM`); `Google Colab Pro L4 (24 GB)` chạy full 5 epochs (`< 8 GB VRAM`, ước tính ~1.1–1.5 giờ cho mỗi lượt full `PsiloQA` và ~30–40 phút cho `RAGTruth`).
- **Rủi ro chính & phương án dự phòng:**
  1. *Quá khớp ranh giới / nổ gradient ở nhánh Biaffine do ô dương cực thưa:* Khởi tạo bias âm (`-5.0`) và áp dụng *warmup* 0.5 epoch cho $\beta_2$; theo dõi riêng Recall span ngắn.
  2. *Sốc gradient khi gắn Cross-Attention ngẫu nhiên lên đỉnh backbone:* Dùng `LayerScale` khởi tạo nhỏ ($\gamma = 0.01$) và tách tốc độ học (`lr` đầu mới gấp 5× backbone).
  3. *Nhiễu nhãn tự động trên `PsiloQA` (nhất là ngôn ngữ thấp tài nguyên):* Đánh giá song song trên `RAGTruth` (**nhãn người gán 100%**) và kiểm thử chuyển giao trên `Mu-SHROOM` / `MEMERAG` để bảo chứng tính tổng quát.

---

## Tài liệu Tham khảo Cốt lõi
Danh mục BibTeX đầy đủ đã được xác minh tại [`report/references.bib`](../report/references.bib), trọng tâm gồm: [@rykov2025psiloqa], [@niu2024ragtruth], [@kovacs2025lettucedetect], [@marone2025mmbert], [@vazquez2025mushroom], [@lee2025refind], [@ogasa2025mva], [@su2026rl4hs], [@huang2026rlseek], [@yamada2026evialign], [@kovacs2026lettucedetectv2], [@dong2026sopo], [@vo2026hallucinauts], [@cruzblandon2025memerag], [@huang2025hallucinationsurvey].
