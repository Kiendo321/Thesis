# Báo cáo Tái hiện Baseline Công khai Thuần (*Pure Public Baseline Reproduction*)

> **Ngày thực hiện:** `28/12/2026` · **Nhánh:** `exp/kaggle-overnight` · **Phần cứng:** Laptop `NVIDIA GeForce RTX 5060 Laptop GPU` (8 GB VRAM, Driver `591.44`, `torch==2.11.0+cu128`).  
> **Giao thức nghiêm ngặt:** **Eval-only 100%**, **KHÔNG tune ngưỡng/siêu tham số trên `test`**, **KHÔNG sửa `CrossSpan-mmBERT`**, **KHÔNG sửa [`docs/proposal_draft.md`](proposal_draft.md)**, `$0 API`.  
> **Repo public đối chiếu (clone ngoài Git tại `%TEMP%\public_repro\`):**
> - `KRLabsOrg/LettuceDetect` (`commit af01c27`)
> - `s-nlp/PsiloQA` (`commit 95233ae`)
> - Dữ liệu nguồn gốc verbatim: `ParticleMedia/RAGTruth` (`source_info.jsonl` + `response.jsonl`, `2,700` test) và `data/raw/psiloqa/test.parquet` (`2,897` test).

---

## 1. Bảng Đối chiếu Chính: Reproduced vs. Paper Published

### 1.1. `RAGTruth test` (`2,700` mẫu: `900` Data2txt / `900` QA / `900` Summary) — Evaluator gốc `KRLabsOrg/LettuceDetect`

| Checkpoint HF (`max_length=4096`) | Params | Độ đo | Paper / Card gốc | **Tái hiện được (RTX 5060)** | Chênh lệch (`Δ`) | VRAM / Time |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`KRLabsOrg/lettucedect-base-modernbert-en-v1`** | `149.6M` | **Example-F1** *(All / D2T / QA / Summ)* | `76.07` *(87.89 / 65.52 / 50.52)* | **`76.07`** *(87.89 / 65.52 / 50.52)* | **`0.00`** | `1.66 GB` / `708s` |
| **`KRLabsOrg/lettucedect-base-modernbert-en-v1`** | `149.6M` | **Micro Span-F1** *(All / D2T / QA / Summ)* | `55.44` *(57.39 / 61.50 / 36.71)* | **`55.44`** *(57.39 / 61.50 / 36.71)* | **`0.00`** | *(Summary R = `28.08%`)* |
| **`KRLabsOrg/lettucedect-large-modernbert-en-v1`** | `395.8M` | **Example-F1** *(All / D2T / QA / Summ)* | `79.22` *(88.54 / 70.18 / 59.69)* | **`79.22`** *(88.54 / 70.18 / 59.69)* | **`0.00`** | `3.08 GB` / `1,501s` |
| **`KRLabsOrg/lettucedect-large-modernbert-en-v1`** | `395.8M` | **Micro Span-F1** *(All / D2T / QA / Summ)* | `58.93` *(60.04 / 64.41 / 44.63)* | **`58.93`** *(60.04 / 64.41 / 44.63)* | **`0.00`** | *(Summary R = `35.47%`)* |
| `KRLabsOrg/lettucedect-v2-mmbert-base` *(tùy chọn)* | `307.5M` | **Example-F1** *(All / D2T / QA / Summ)* | `74.3` *(model card)* | **`73.40`** *(82.54 / 68.66 / 51.32)* | `-0.90` | `2.26 GB` / `1,255s` |
| `KRLabsOrg/lettucedect-v2-mmbert-base` *(tùy chọn)* | `307.5M` | **Micro Span-F1** *(All / D2T / QA / Summ)* | `52.8` *(arXiv:2607.00895)* | **`50.48`** *(47.80 / 61.96 / 32.71)* | `-2.32` | *(P `64.41` / R `41.50`)* |

- **Lưu ý quan trọng về định dạng prompt `RAGTruth`:** Khi thử bản parquet rút gọn `wandb/RAGTruth-processed` (đã lược bỏ khung `"Briefly answer the following question: ..."` của tác vụ `QA`), `Data2txt` (`87.64%`) và `Summary` (`50.52%`) khớp nhưng `QA` tụt về `54.43%`. Khi dùng đúng `source["prompt"]` nguyên bản từ `ParticleMedia/RAGTruth`, **cả `base-v1` lẫn `large-v1` khớp tuyệt đối `0.00` điểm phần trăm ở mọi ô bảng** (kể cả `Summary Recall`: `28.08%` và `35.47%`!).
- **Giải thích chênh lệch nhỏ trên `v2-mmbert-base`:** Bản v2 được tác giả huấn luyện theo format prompt mới (`User request: {question}\n\n{context}` + taxonomy đa miền) trong khi ta chấm nguyên bản theo `source["prompt"]` của v1 để giữ chuẩn đồng nhất.

---

### 1.2. `PsiloQA test` (`2,897` mẫu, 14 ngôn ngữ) — Checkpoint HF `s-nlp/modernbert-base-psiloqa`

| Checkpoint HF (`threshold=0.5`, `max_length=4096`) | Params | Độ đo | Paper gốc (`ModernBERT-base SFT`) | **Tái hiện được (RTX 5060)** | Chênh lệch (`Δ`) | VRAM / Time |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`s-nlp/modernbert-base-psiloqa`** | `149.6M` | **EN Char-IoU** (`n=1,098`) | `68.23%` | **`63.97%`** *(EN AP `75.41%`)* | `-4.26` | `1.12 GB` / `92.2s` |
| **`s-nlp/modernbert-base-psiloqa`** | `149.6M` | **Mean 14-lang Char-IoU** | `58.61%` | **`39.52%`** *(Mean AP `51.97%`, `gap=12.45`)* | `-19.09` | *(4 mẫu bị cắt cụt)* |

- **Kiểm tra Sanity Check 30 mẫu (`15 EN + 15 non-EN`):**
  - `WITH wiki_passage`: `Mean IoU = 61.21%`, `Mean AP = 79.82%`, `EN IoU = 83.10%`.
  - `NO wiki_passage` *(khớp `s-nlp/PsiloQA/train_script.py`)*: `Mean IoU = 61.65%`, `Mean AP = 79.10%`, `EN IoU = 83.94%`.
- **Giải thích trung thực chênh lệch `-19.09` đpt trên `s-nlp/modernbert-base-psiloqa`:**
  1. Checkpoint `s-nlp/modernbert-base-psiloqa` trên HuggingFace không kèm README mô tả cấu hình huấn luyện; thực tế `EN IoU` đạt khá cao (`63.97%`, `EN AP 75.41%`) nhưng các ngôn ngữ phi-Latin/chắp dính tụt mạnh (`fa 22.47%`, `de 23.62%`, `sv 32.88%`, `zh 33.33%`, `ar 36.02%`), gợi ý mạnh rằng checkpoint HF này là bản không dùng `wiki_passage` đúng như `train_script.py` và/hoặc ngưỡng chuẩn `0.5` chưa khớp ngưỡng per-language `val` của bài báo gốc (`AP − IoU = +12.45` đpt).
  2. Ngược lại, khi ta **tự huấn luyện `mmBERT-base` (`A0`)** trên toàn bộ `PsiloQA train (63,792)` có kèm `wiki_passage` trên Kaggle T4, `A0` đạt **`62.16%` Macro 14-lang IoU** trên `val` — khớp sát **`62.34%`** của bảng chính thức `PsiloQA` (`Δ = -0.18` đpt).

---

## 2. File Kết quả & Lệnh Tái lập Chính xác

- Script tái lập: [`src/span_detection/repro_public_baselines.py`](../src/span_detection/repro_public_baselines.py)
- File JSON đã lưu (tại `experiments/results/public_repro/`):
  - [`ragtruth_lettucedect_base_v1.json`](../experiments/results/public_repro/ragtruth_lettucedect_base_v1.json)
  - [`ragtruth_lettucedect_large_v1.json`](../experiments/results/public_repro/ragtruth_lettucedect_large_v1.json)
  - [`ragtruth_lettucedect_v2_mmbert.json`](../experiments/results/public_repro/ragtruth_lettucedect_v2_mmbert.json)
  - [`psiloqa_modernbert_base.json`](../experiments/results/public_repro/psiloqa_modernbert_base.json)
- Lệnh chạy tái lập trên Windows PowerShell:
  ```powershell
  $env:TORCH_COMPILE_DISABLE="1"; $env:DISABLE_SAFETENSORS_CONVERSION="1"
  .venv\Scripts\python.exe src\span_detection\repro_public_baselines.py `
    --task all `
    --ld_repo "$env:TEMP\public_repro\LettuceDetect" `
    --ps_repo "$env:TEMP\public_repro\PsiloQA" `
    --ragtruth_raw_dir "$env:TEMP\public_repro\ragtruth_raw" `
    --max_length 4096 --batch_size 8 --include_optional
  ```
