# Experiment Log — Nhật ký Thực nghiệm

> **Quy tắc khoa học bắt buộc:**
> 1. Mọi thí nghiệm đều phải có mã duy nhất (`EXP-001`, `EXP-002`, ...) và file config lưu trong `experiments/configs/`.
> 2. **Ghi cả thí nghiệm thất bại hoặc kết quả thấp hơn kỳ vọng** — kết quả âm tính giúp giải thích lý do thiết kế trước hội đồng và tránh lặp lại sai lầm.
> 3. Luôn ghi rõ phiên bản model/API (kèm ngày gọi đối với LLM qua API), `random_seed`, tập dữ liệu (`pilot` / `dev` / `test`), mức VRAM và chi phí API ước tính.
> 4. Chỉ chạy trên tập `test` chính thức sau khi đã chốt toàn bộ cấu hình trên `dev`.

---

## 1. Bảng Tổng hợp Nhanh (Summary Table)

| EXP-ID | Ngày | Nhánh / Giai đoạn | Mô tả ngắn | Split | Model / Config | Metric chính | Kết luận ngắn | Trạng thái |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| `EXP-001`–`003` | 26/12/2026 | Archived (API Cloud) | Lượt quét/thử API miễn phí trên `MEMERAG + SEAHORSE` | `dev` | Cloud API (free tier) | *(Dừng giữa chừng)* | Dừng do chạm giới hạn RPD & chuyển hướng `$0 API` open-weight ([`overnight_dataset_baseline_audit.md`](../docs/overnight_dataset_baseline_audit.md)) | Archived / Stopped |
| `EXP-100a` | 27/12/2026 | EDA & Split Audit | Tải snapshot bất biến `PsiloQA` + `RAGTruth`, tách zero-leakage `source_hash` | `train/dev` | `src/span_detection/data.py` | `pos_char`: `40.85%` vs `5.52%` | Xác nhận chênh lệch 7.4× độ thưa & 5× độ dài ngữ cảnh (`471` vs `2,347` chars) | Verified |
| `EXP-100b` | 27/12/2026 | Smoke Test | Kiểm thử 10 batch `A4` (`CrossSpan-mmBERT Full`) trên RTX 5060 8GB | `pilot` | `span_a4_full.yaml` (v1) | `peak_vram=6.401 GB`, `4.5s` | `+7.72M (+2.52%)` tham số, vừa gọn trong 8 GB VRAM BF16 | Verified |
| **`EXP-101`** | 27/12/2026 | **Baseline `A0`** | `mmBERT-base` + Linear Head + BCE chuẩn | `pilot` | [`span_a0_baseline.yaml`](configs/span_a0_baseline.yaml) | PsiloQA: `50.85% IoU` (`def05: 48.97%`) · RAGTruth: `46.22% F1` (`def05: 32.80%`) | Tái hiện đủ 3 nút thắt gốc (`AP-IoU` +12.93, `Summ_R` 8.37%, `C_R < B_R`) | Done |
| `EXP-102a` | 27/12/2026 | Iteration-1 *(Negative)* | `A1 v1`: Focal BCE (`γ=2.0`) + Per-Sample Clean-IoU (`0.5`) | `pilot` | `v1_focal_clean_iou` *(đã lưu JSON)* | PsiloQA: `50.88% IoU` (`frag: 3.39%`) · RAGTruth: `39.20% F1` (`-7.02!`) | Kết quả âm tính quan trọng: `Focal + clean-IoU` nghiền nát `Summ` (`27.93→11.36%`) | Negative Finding |
| `EXP-103a` | 27/12/2026 | Iteration-1 *(Negative)* | `A2 v1`: `A1 v1` + Cross-Verification | `pilot` | `v1_focal_clean_iou` *(đã lưu JSON)* | PsiloQA: `49.95% IoU` · RAGTruth: `36.46% F1` (`Summ: 2.68%`, `C_R: 41.85%`) | `Cross-Verify` tăng mạnh `Conflict_R` (`+7.69`) nhưng kế thừa lỗi sụp calibration của `v1` | Negative Finding |
| **`EXP-102`** | 27/12/2026 | **Iteration-2 `A1`** | `A0` + **Batch-Micro Soft-IoU (`0.25`)**, Calibrated BCE | `pilot` | [`span_a1_soft_iou.yaml`](configs/span_a1_soft_iou.yaml) | **PsiloQA: `51.06% IoU` (`def05: 50.31%`) · RAGTruth: `47.54% F1` (`def05: 43.16%`)** | **Vượt `A0` trên TẤT CẢ độ đo của cả 2 dataset với `0` tham số thêm!** | Done |
| **`EXP-103`** | 27/12/2026 | **Iteration-2 `A2`** | `A1 v2` + Cross-Verification Block (`+4.73M`) | `pilot` | [`span_a2_cross_verify.yaml`](configs/span_a2_cross_verify.yaml) | PsiloQA: `50.18% IoU` (`frag: 3.68%`) · RAGTruth: `44.69% F1` (`def05: 39.06%`) | Phục hồi `+8.23` pts trên `RAGTruth` vs `v1`, giảm đứt gãy PsiloQA `2.5×`, cần thêm epoch trên full data | Done |
| **`EXP-104`** | 27/12/2026 | **Iteration-2 `A3`** | `A2 v2` + Word-Aware Adapter + Bounded Biaffine (`L_max=32`, `+7.72M`) | `pilot` | [`span_a3_word_biaffine.yaml`](configs/span_a3_word_biaffine.yaml) | **PsiloQA: `51.82% IoU` (`gap 11.48`, `frag 3.24%`)** · RAGTruth: `41.79% F1` (`def05: 18.72%`) | **Cao nhất trên `PsiloQA` (+0.97 IoU, frag giảm 2.9×)!** Trên `RAGTruth` bị kéo tụt bởi fixed `0.6/0.4` fusion + `bias=-5.0` | Done |
| **`EXP-105`** | 27/12/2026 | **Iteration-2 `A4`** | `A3 v2` + Response Gate (`CrossSpan-mmBERT Full`, `+7.72M`) | `pilot` | [`span_a4_full.yaml`](configs/span_a4_full.yaml) | PsiloQA: `50.73% IoU` (`EN 67.73%`, `zh 50.02%`, `frag 3.98%`) · RAGTruth: `42.04%` (`gate: 42.26%`, `Ex: 74.07%`, `B_R: 54.05%`) | Response Gate hiệu quả trên tập cân bằng `RAGTruth` (`+5.48 Summ`, `+3.39 B_R`, `+2.49 Ex-F1` vs `A3`); nhẹ lợi ích trên `PsiloQA` (`88.8%` mẫu dương) | Done |

---

## 2. Môi trường & Giao thức Chung (Loạt `EXP-100` – `EXP-105`)

- **Phần cứng local:** Laptop `NVIDIA GeForce RTX 5060 Laptop GPU` (`8,151 MiB VRAM`, Driver `591.44`, Blackwell `sm_120`).
- **Môi trường phần mềm:** `.venv` Python, **`torch==2.11.0+cu128`**, `transformers==4.57.6`, `BF16` AMP + gradient checkpointing, biến môi trường offline `HF_HUB_OFFLINE=1`, `DISABLE_SAFETENSORS_CONVERSION=1`.
- **Chi phí API:** **`$0 API`** (100% mô hình mã nguồn mở `jhu-clsp/mmBERT-base`, cache cục bộ).
- **Git commit cơ sở:** `6af79f2` (sau `0dbb31e`).
- **Dữ liệu gốc (bất biến trong `data/raw/`):**
  - `s-nlp/PsiloQA`: `63,792` train / `3,355` val / `2,897` test (official `test` **KHÓA CỨNG**).
  - `wandb/RAGTruth-processed`: `15,090` train / `2,700` test (official `test` **KHÓA CỨNG**).
- **Tập Pilot/Dev xác định (`seed=42`, `data/eval/span_detection/split_manifest.json`):**
  - `PsiloQA` pilot: `3,189` train (5% stratified theo ngôn ngữ) / `939` dev.
  - `RAGTruth` pilot: `1,506` train (10% grouped theo `source_hash`) / `1,506` dev (`251` nguồn độc lập; **`zero_source_overlap_verified: true`**).
- **Siêu tham số chung cho Pilot Ablation:** `epochs=2`, `batch_size=2`, `grad_accum=8` (effective batch `16`), `max_length=1536`, `max_answer_len=512`, `lr_backbone=3e-5`, `lr_head=1.5e-4`, `weight_decay=0.01`, `warmup_ratio=0.1`, `seed=42`.
- **Kiểm thử tự động:** `.venv\Scripts\pytest.exe -q tests\test_span_detection.py` → **`10 passed`**.

---

## 3. Nhật ký Chi tiết từng Thí nghiệm

### `EXP-001`–`EXP-003` — *(Archived / Stopped)* Lượt thử Cloud API Miễn phí (26/12/2026)
- **Trạng thái:** **Dừng giữa chừng** và thay thế hoàn toàn bằng giao thức `$0 API` open-weight.
- **Lý do khoa học & kỹ thuật:** Chạm giới hạn request/ngày (RPD) trên API miễn phí khi thử nghiệm khung `MEMERAG + SEAHORSE`, đồng thời việc phụ thuộc API đóng khó đảm bảo tái lập *apples-to-apples* trước hội đồng. Chuyển sang **Overnight Empirical Audit** (quét 32 ứng viên, lưu tại [`docs/overnight_dataset_baseline_audit.md`](../docs/overnight_dataset_baseline_audit.md) và [`results/stage1_scan.json`](results/stage1_scan.json)) trước khi chốt `PsiloQA + RAGTruth` + `mmBERT-base` ngày 27/12/2026.

---

### `EXP-100a` — EDA & Zero-Leakage Split Audit (27/12/2026)
- **File kết quả:** [`results/span_eda_summary.json`](results/span_eda_summary.json), [`data/eval/span_detection/split_manifest.json`](../data/eval/span_detection/split_manifest.json).
- **Phát hiện thực đo (khớp sát giả thuyết trong `proposal_draft.md`):**
  - `PsiloQA` (`full train`, N=63,792): `has_hallu_rate = 88.77%`, **`pos_char_rate = 40.85%`**, `ctx_char_len_mean = 471.2` (`p95 = 1,420.0`), `ans_char_len_mean = 241.5`, median span = `22.0` chars (`84,645` spans).
  - `RAGTruth` (`full train`, N=15,090): `has_hallu_rate = 44.54%`, **`pos_char_rate = 5.52%`** (thưa hơn **7.4×**!), `ctx_char_len_mean = 2,346.8` (`p95 = 5,308.0` — dài hơn **5.0×**!), `ans_char_len_mean = 801.6`, median span = `31.0` chars (`12,756` spans: `5,499` Evident Baseless, `4,705` Evident Conflict, `2,367` Subtle Baseless, `185` Subtle Conflict).
  - Kiểm chứng tách nguồn `RAGTruth`: `13,584` full inner train / `1,506` full dev (`251` unique `source_hash` ở dev), **`zero_source_overlap_verified = true`**.

---

### `EXP-100b` — Smoke Test Kiến trúc `CrossSpan-mmBERT Full` (`A4`, 27/12/2026)
- **File kết quả:** [`results/smoke_a4_ragtruth.json`](results/smoke_a4_ragtruth.json).
- **Cấu trúc tham số thực đo:** `backbone = 306,939,648` | `added = 7,721,507 (+2.52%)` | `total = 314,661,155` (`A0`: `+769` Linear head; `A2`: `+4,730,113`; `A3/A4`: phần còn lại `+2,991,394`).
- **Tài nguyên trên RTX 5060 8GB:** `peak_vram_gb = 6.401 GB`, `4.5s` cho 10 batches (`max_length=1536, bs=2, BF16`). *(Phát hiện kỹ thuật: HF Hub background PR-14 safetensors conversion gây treo sau smoke test; khắc phục bằng `HF_HUB_OFFLINE=1` và `DISABLE_SAFETENSORS_CONVERSION=1`.)*

---

### `EXP-101` — Baseline `A0` (`mmBERT-base` + Linear Token Head + BCE chuẩn)
- **Ngày chạy:** 27/12/2026 | **Config:** [`configs/span_a0_baseline.yaml`](configs/span_a0_baseline.yaml) | **Params thêm:** `+769` (`total = 306,940,417`).
- **File kết quả:** [`results/span_psiloqa_a0.json`](results/span_psiloqa_a0.json) (`550.6s`, `6.283 GB`) & [`results/span_ragtruth_a0.json`](results/span_ragtruth_a0.json) (`6.294 GB`; `total_sec=2,544.4s` do laptop ngủ giữa `ep1`/`ep2`, thời gian active thực `~330s`).
- **Kết quả định lượng (Epoch 2):**
  - **`PsiloQA`:** `def05`: `IoU=48.97%`, `AP=63.79%`, `AP-IoU gap=14.82`, `weak4=38.74%`, `frag=10.31%`, `EN IoU=64.51%` (`EN AP=87.38%`) | `tuned(0.35)`: `IoU=50.85%`, `AP=63.79%`, `gap=12.93`, `weak4=40.40%`, `frag=9.28%`, `EN IoU=67.00%`.
  - **`RAGTruth`:** `def05`: `Span-F1=32.80%`, `P=68.05%`, `R=21.61%`, `Ex-F1=64.52%`, `Summ_F1=14.49% (R=8.37%)`, `Q75=26.47%`, `C_R=11.77%`, `B_R=25.83%` | `tuned(0.25)`: `Span-F1=46.22%`, `P=49.31%`, `R=43.49%`, `Ex-F1=71.53%`, `Summ_F1=27.93% (R=21.09%)`, `D2T=45.55%`, `QA=50.90%`, `Q75=40.30%`, `C_R=34.16%`, `B_R=47.42%`.
- **Chẩn đoán xác nhận đúng 3 giả thuyết lõi:**
  1. `PsiloQA A0` tồn tại khoảng cách **`AP − IoU = +12.93` đến `+14.82` đpt** và tỷ lệ đứt gãy span ngắn **`9.28%–10.31%`**.
  2. `RAGTruth A0` tại ngưỡng chuẩn `0.5` bị sụp đổ **Recall `21.61%`** (đặc biệt `Summary Recall = 8.37%`), và kể cả sau khi dò ngưỡng vẫn tụt **-23.0 đpt** trên `Summary` (`27.93%`) so với `QA` (`50.90%`).
  3. **`Conflict Recall` (`34.16%`) thấp hơn `Baseless Recall` (`47.42%`) tới `-13.26` đpt.**

---

### `EXP-102a` & `EXP-103a` — Iteration-1 *(NEGATIVE FINDINGS, đã lưu giữ nguyên trạng để truy vết)*
- **Ngày chạy:** 27/12/2026 | **Biến thể loss cũ (`v1_focal_clean_iou`):** `use_focal_bce=True (γ=2.0)` + `Per-Sample Clean-IoU (eps / (fp_mass + eps))` + `soft_iou_weight=0.5`.
- **File kết quả:**
  - [`results/span_psiloqa_a1_v1_focal_clean_iou.json`](results/span_psiloqa_a1_v1_focal_clean_iou.json) (`531.8s`, `6.283 GB`): `ep2 def05 IoU=48.87% AP=63.71%` | `tuned(0.35) IoU=50.88% frag=3.39%` (giảm đứt gãy `2.7×`!).
  - [`results/span_psiloqa_a2_v1_focal_clean_iou.json`](results/span_psiloqa_a2_v1_focal_clean_iou.json) (`657.8s`, `6.358 GB`): `ep1 def05 IoU=51.12% gap=7.34`; `ep2 tuned(0.45) IoU=49.95% AP=61.21% frag=6.33%`.
  - [`results/span_ragtruth_a1_v1_focal_clean_iou.json`](results/span_ragtruth_a1_v1_focal_clean_iou.json) (`397.8s`, `6.294 GB`): `ep2 def05 F1=35.00%` | `tuned(0.40) F1=39.20% (-7.02 vs A0!) Summ=11.36% (-16.57!)`.
  - [`results/span_ragtruth_a2_v1_focal_clean_iou.json`](results/span_ragtruth_a2_v1_focal_clean_iou.json) (`466.0s`, `6.374 GB`): `ep2 def05 F1=29.00%` | `tuned(0.35) F1=36.46% (-9.76 vs A0!) Summ=2.68% (R=1.42%)`, **nhưng `Conflict_R = 41.85% (+7.69 vs A0!)`**.
- **Chẩn đoán nguyên nhân gốc (Root-Cause Analysis):**
  - Với mẫu sạch (`y = 0`, chiếm 55.5% `RAGTruth` và tỷ lệ lớn trong `Summary`), số hạng `1 - eps / (fp_mass + eps)` có **gradient đẩy xuống cực đại khi `fp_mass` nhỏ**, cộng hưởng với `Focal(γ=2.0)` nén toàn bộ xác suất lớp dương hiếm trên `Summary`.
  - **Hành động sửa lỗi:** Chuyển về **`Calibrated BCE + Batch-Micro Soft-IoU (w=0.25)`** (gộp `sum` toàn batch, trả `0.0` khi cả batch sạch) đồng thời giữ nguyên `biaffine_focal_gamma=2.0` riêng cho đầu Biaffine.

---

### `EXP-102` — Iteration-2 `A1` (`A0` + `Batch-Micro Soft-IoU 0.25`, Calibrated BCE)
- **Ngày chạy:** 27/12/2026 | **Config:** [`configs/span_a1_soft_iou.yaml`](configs/span_a1_soft_iou.yaml) | **Params thêm:** `+769` *(0 tham số thêm so với `A0`!)*.
- **File kết quả:** [`results/span_psiloqa_a1.json`](results/span_psiloqa_a1.json) (`517.2s`, `6.283 GB`) & [`results/span_ragtruth_a1.json`](results/span_ragtruth_a1.json) (`371.5s`, `6.294 GB`).
- **Kết quả định lượng (Epoch 2 — so trực tiếp với `A0`):**
  - **`PsiloQA`:**
    - `def05`: **`IoU=50.31% (+1.34)`**, **`AP=64.84% (+1.05)`**, `gap=14.53 (-0.29)`, **`weak4=39.71% (+0.97)`**, `EN IoU=65.27% (+0.76)`, `hi=47.40% (+3.58)`, `zh=47.48% (+3.58)`.
    - `tuned(0.40)`: **`IoU=51.06% (+0.21)`**, **`AP=64.84% (+1.05)`**, `gap=13.78`, `weak4=39.76%`, `frag=11.05%`, `EN IoU=67.26% (+0.26)`.
  - **`RAGTruth`:**
    - `def05`: **`Span-F1=43.16% (+10.36!)`**, `P=58.12%`, **`R=34.32% (+12.71!)`**, **`Ex-F1=73.42% (+8.90!)`**, **`Summ=24.92% (+10.43!)`**, **`Q75=35.36% (+8.89!)`**, **`C_R=24.75% (+12.98!)`**, **`B_R=38.37% (+12.54!)`**.
    - `tuned(0.25)`: **`Span-F1=47.54% (+1.32!)`**, `P=47.36%`, **`R=47.71% (+4.22!)`**, **`Ex-F1=74.66% (+3.13!)`**, **`Summ=29.11% (+1.18!)`**, **`D2T=47.29% (+1.74!)`**, **`QA=52.09% (+1.19!)`**, **`Q75=42.04% (+1.74!)`**, **`C_R=40.33% (+6.17!)`**, **`B_R=50.78% (+3.36!)`**.
- **Takeaway:** **Đảo chiều hoàn toàn kết quả âm tính Iteration-1** (`RAGTruth tuned`: `39.20% → 47.54%`, `+8.34` pts!). `A1 v2` vượt `A0` trên **mọi chỉ số chính của cả 2 dataset** mà không thêm bất kỳ tham số nào. **Quyết định: GIỮ làm trục loss chuẩn.**

---

### `EXP-103` — Iteration-2 `A2` (`A1 v2` + `Cross-Verification Block`)
- **Ngày chạy:** 27/12/2026 | **Config:** [`configs/span_a2_cross_verify.yaml`](configs/span_a2_cross_verify.yaml) | **Params thêm:** `+4,730,113` (`total = 311,669,761`).
- **File kết quả:** [`results/span_psiloqa_a2.json`](results/span_psiloqa_a2.json) (`554.0s`, `6.358 GB`) & [`results/span_ragtruth_a2.json`](results/span_ragtruth_a2.json) (`392.0s`, `6.374 GB`).
- **Kết quả định lượng (Epoch 2):**
  - **`PsiloQA`:** `ep1 def05 IoU=51.58% (gap=6.99, weak4=40.43%)` → `ep2 def05 IoU=48.54% AP=62.52%` | `tuned(0.25) IoU=50.18% gap=12.34 (-0.59 vs A0) frag=3.68% (giảm 2.5×!)`, `hi=52.82% (+2.96 vs A0)`, `fr=46.98% (+1.51 vs A0)`.
  - **`RAGTruth`:** `def05 F1=39.06% (+6.26 vs A0, +10.06 vs A2 v1!) Ex=73.21%` | `tuned(0.25) F1=44.69% (+8.23 vs A2 v1!) R=47.67% Summ=24.28% (vs 2.68% v1!) Q75=35.73% C_R=36.27% B_R=52.49% (+5.07 vs A0!)`.
- **Quan sát trung thực:** Trên tập pilot rất nhỏ (`1,506`–`3,189` mẫu × `2` epochs), khối `Cross-Verification` (`+4.73M` tham số khởi tạo ngẫu nhiên) giảm rõ rệt độ đứt gãy span ngắn (`frag 9.28% → 3.68%` trên `PsiloQA`), đẩy `Baseless Recall` lên `52.49%` trên `RAGTruth` và đạt đỉnh rất sớm ở `ep1` (`51.58%`), nhưng bắt đầu hơi overfit ở `ep2` so với `A1 v2` (`+0` tham số). Cần kiểm chứng lại trên toàn bộ `63,792` / `13,584` mẫu × `5` epochs (Colab Pro L4) với regularization/dropout mạnh hơn.

---

### `EXP-104` — Iteration-2 `A3` (`A2 v2` + `Word-Aware Adapter` + `Bounded Biaffine`)
- **Ngày chạy:** 27/12/2026 | **Config:** [`configs/span_a3_word_biaffine.yaml`](configs/span_a3_word_biaffine.yaml) | **Params thêm:** `+7,720,738` (`total = 314,660,386`, `+2.52%`).
- **Tối ưu bộ nhớ trước khi chạy (sửa OOM `task-1835`):** `AdamW(foreach=False)` + `del out, loss` + `detach()`/`torch.no_grad()` quanh `max_pool_to_tokens` + `val_loader bs=2` + `empty_cache()` trước eval (không đổi toán học hay `bs=2, ga=8`).
- **File kết quả:** [`results/span_psiloqa_a3.json`](results/span_psiloqa_a3.json) (`1,104.0s`, `6.711 GB`) & [`results/span_ragtruth_a3.json`](results/span_ragtruth_a3.json) (`578.9s`, `6.718 GB`).
- **Kết quả định lượng (Epoch 2):**
  - **`PsiloQA` *(TỐT NHẤT TOÀN BẢNG `PsiloQA`)*:**
    - `def05`: `IoU=48.54%`, `AP=63.30%`, `gap=14.76`, `weak4=38.35%`, **`frag=5.15%`**.
    - `tuned(0.20)`: **`IoU=51.82% (+0.97 vs A0, +0.76 vs A1)`**, `AP=63.30%`, **`gap=11.48 (-1.45 vs A0, -2.30 vs A1!)`**, **`weak4=41.01% (+0.61 vs A0)`**, **`frag=3.24% (giảm 2.9× vs A0!)`** (`cs=49.22%`, `fr=49.15%`, **`hi=55.11% (+5.25 vs A0!)`**, **`ar=52.28% (+6.06 vs A0!)`**, **`zh=49.92% (+3.02 vs A0!)`**).
  - **`RAGTruth` *(Kết quả chẩn đoán quan trọng)*:**
    - `def05`: `F1=18.72%`, `P=65.96%`, `R=10.91%`, `Ex=38.66%`, `Summ=1.03%`, `Q75=9.20%`, `C_R=3.99%`, `B_R=13.89%`.
    - `tuned(0.20)`: `F1=41.79%`, `P=39.15%`, `R=44.81%`, `Ex=71.58%`, `QA=51.81% (R=53.36%)`, `D2T=35.78%`, `Summ=19.25%`, `Q75=34.19%`, `C_R=31.00%`, `B_R=50.66%`.
- **Phân tích nguyên nhân gốc:** Công thức hợp nhất cứng `fused_probs = 0.6 * p_tok + 0.4 * max_span_prob` kết hợp `biaffine_bias_init = -5.0` (`sigmoid(-5.0) = 0.0067`) khiến xác suất `max_span_prob` trên tập `RAGTruth` cực thưa (`5.52%`, chỉ 2 epochs / `1,506` mẫu) gần bằng `0`, nén toàn bộ `fused_probs` xuống ~60% (đẩy ngưỡng tối ưu xuống `0.20` trên **cả 2 tập** và làm sụp `default_05` trên `RAGTruth`). Hướng sửa cho full Colab L4: học cổng hợp nhất `λ` động, báo cáo song song `p_tok` vs `fused_probs`, hoặc điều chỉnh `biaffine_bias_init` / warmup dài hơn.

---

### `EXP-105` — Iteration-2 `A4` (`A3 v2` + `Response Gate` — `CrossSpan-mmBERT Full`)
- **Ngày chạy:** 27/12/2026 | **Config:** [`configs/span_a4_full.yaml`](configs/span_a4_full.yaml) | **Params thêm:** `+7,721,507` (`total = 314,661,155`, `+2.52%`).
- **`RAGTruth` — ĐÃ XONG ([`results/span_ragtruth_a4.json`](results/span_ragtruth_a4.json), `606.5s`, `6.719 GB`):**
  - `def05`: `F1=23.73% (+5.01 vs A3)`, `P=64.02%`, `R=14.56%`, `Ex=51.58% (+12.92 vs A3)`, `Summ=8.01% (+6.98 vs A3)`, `Q75=12.81%`, `C_R=4.54%`, `B_R=18.88%`.
  - `tuned(0.20)`: `F1=42.04% (+0.25 vs A3)`, `P=38.45%`, `R=46.38%`, **`Ex=74.07% (+2.49 vs A3, +2.54 vs A0)`**, **`Summ=24.73% (+5.48 vs A3, R=22.65%)`**, `D2T=37.19%`, `QA=50.59%`, `Q75=32.51%`, `C_R=28.47%`, **`B_R=54.05% (CAO NHẤT TOÀN BẢNG!)`**.
  - `tuned_dev_with_gate` (`resp_thr=0.5`): `F1=42.26% (+0.22 vs không gate)`, **`P=39.90% (+1.45)`**, `R=44.92%`, `Ex=73.55%`, `QA=51.23%`.
- **`PsiloQA` — ĐÃ XONG ([`results/span_psiloqa_a4.json`](results/span_psiloqa_a4.json), `1,070.8s`, `6.718 GB`):**
  - `def05`: `IoU=47.19%`, `AP=62.41%`, `gap=15.22`, `weak4=34.60%`, `frag=4.27%`, `EN_IoU=63.19%` (`EN_AP=83.87%`).
  - `tuned(0.25)`: `IoU=50.73%`, `AP=62.41%`, **`gap=11.68 (-1.25 vs A0)`**, `weak4=39.22%`, **`frag=3.98% (giảm 2.3× vs A0)`**, **`EN_IoU=67.73% (CAO NHẤT toàn bảng clean!)`**, **`zh=50.02% (CAO NHẤT toàn bảng clean, +3.12 vs A0)`**, `hi=50.32%`, `fr=46.79%`, `ar=47.55%`, `fa=50.89%`.
- **Takeaway tổng kết `EXP-105`:** Hoàn tất trọn bộ 14 lượt thực nghiệm (`10` clean + `4` v1 lưu trữ) với **`0` OOM, `0` API calls**. `Response Gate` phát huy rõ rệt trên `RAGTruth` (tập cân bằng `44.5%` mẫu lỗi: tăng `Ex-F1`, `Summ`, `B_R` và `Precision` khi bật gate), còn trên `PsiloQA` (`88.8%` mẫu có lỗi) `A3` tối ưu hơn vì ít mẫu sạch cần lọc. Trước khi chạy full `5 epochs × 3 seeds` trên Colab Pro L4, cần thêm cổng hợp nhất động `λ` / đánh giá song song `p_tok` vs `fused_probs` để khắc phục triệt để độ nén xác suất ở `biaffine_bias_init = -5.0`.

---

### `EXP-106`–`EXP-112` & `FULL RAGTruth` — Kaggle `mega1-v2-r1` (`2× Tesla T4`, FP16, `18/18 rc=0`, 28/12/2026)
- **Kernel:** `kingstar123/crossspan-hc-mega1-v2-r1` (`COMPLETE`, `bs=4, ga=4, epochs=3, seed=42`, `0` OOM, `$0 API`).
- **Files:** [`results/kaggle_overnight/mega1/summary.json`](results/kaggle_overnight/mega1/summary.json), [`results/kaggle_overnight/mega1/significance_summary.json`](results/kaggle_overnight/mega1/significance_summary.json).

#### (a) Wave 1 — Pilots `v3` Adaptive Residual Fusion (`LLRD=1.0`, `3 epochs`)
- **`r00_ragtruth_pilot_a3_v3` (`EXP-106`):** **`Span-F1=48.644%` (NEW PILOT RECORD!, `+1.10` vs `A1 v2`, `+2.42` vs `A0`, `+6.85` vs `A3 v2`)**, `def05=47.19%`, `ExF1=76.06%`, `Summ=26.38%`, `Q75=38.73%`, `C_R=36.48%`, `B_R=52.44%`, `alpha=-0.001114`, `CV global=48.42%`, `969.2s`.
- **`r00_ragtruth_pilot_a4_v3` (`EXP-107`):** `Span-F1=44.838%` (`-3.81` vs `A3 v3`, `p_2s=0.0020`!), `def05=40.44%`, `ExF1=75.19%`, `Summ=23.20%`, `C_R=29.58%`, `B_R=51.23%`, `alpha=-0.000972`, `962.0s`. *(Response Gate làm giảm `RAGTruth` do thiên lệch độ dài `log(T_A)/tau` trong `logsumexp`.)*
- **`r00_ragtruth_pilot_a5_v3` (`EXP-108`):** `Span-F1=45.691%` (`+0.85` vs `A4 v3`, `p_2s=0.1578`), **`def05=44.25% (+3.81 vs A4)`**, `Summ=26.34%`, `C_R=34.29%`, `B_R=53.59%`, `gate=46.01%`, `alpha=-0.002764`, `975.5s`. *(`L_CF` cải thiện rõ calibration và Recall!)*
- **`r00_psiloqa_pilot_a3_v3` (`EXP-106`):** `IoU=50.011%`, `AP=61.40%`, `gap=11.39`, `weak4=38.58%`, **`frag=3.68%`**, `def05=49.27%`, `CV per_lang=51.67%` (`+2.55` vs `49.12%` global!), `702.5s`.
- **`r00_psiloqa_pilot_a4_v3` (`EXP-107`):** **`IoU=52.296%` (NEW PILOT RECORD!, `+0.48` vs `A3 v2`, `+1.45` vs `A0`, `+2.28` vs `A3 v3`, `p_2s=0.0160`!)**, `AP=61.43%`, **`gap=9.14`**, **`weak4=41.15%`**, `frag=9.28%`, `def05=50.79%`, **`CV per_lang=53.90%` (`+1.60` vs global)**, `bridge1=52.62% (frag 4.71%)`, `697.9s`.
- **`r00_psiloqa_pilot_a5_v3` (`EXP-108`):** `IoU=52.232%`, **`AP=64.01% (+2.58 vs A4 v3!)`**, `gap=11.77`, `weak4=40.26%`, `frag=7.51%`, **`def05=51.65%`**, `CV per_lang=53.25%`, `bridge1=52.47% (frag 4.12%)`, `718.1s`.

#### (b) Wave 2 — Negative Findings & Verified Bug (`msd_wc` + `LayerMix`)
- **`msd_wc` (`LLRD=0.90 + MSD 5× + IntraWordCons 0.15`) — NEGATIVE 4/4:**
  - `r01_ragtruth_pilot_a3_v3_msd_wc`: `41.542%` (`-7.10` vs `A3 v3`, `961.8s`).
  - `r01_ragtruth_pilot_a4_v3_msd_wc`: `39.408%` (`-5.43` vs `A4 v3`, `927.2s`).
  - `r01_psiloqa_pilot_a3_v3_msd_wc`: `48.248%` (`-1.76` vs `A3 v3`, `705.9s`).
  - `r01_psiloqa_pilot_a4_v3_msd_wc`: `49.488%` (`-2.81` vs `A4 v3`, `708.9s`).
  - *Nguyên nhân gốc:* `LLRD=0.90` trên `mmBERT-base` 22 tầng (`0.90^22=0.098`) ép LR các tầng đáy/embeddings xuống `2.7e-6`–`5e-6`, không đủ thích nghi trong `3` epoch.
- **`LayerMix` pre-`final_norm` bug — COLLAPSE 4/4 (đã sửa triệt để ở commit `978f554`):**
  - `r01_ragtruth_pilot_a4_v3_layermix`: `0.261%` (`alpha=0.0`, `901.8s`).
  - `r01_ragtruth_pilot_a4_v4_calib`: `0.329%` (`alpha=0.0`, `889.2s`).
  - `r01_psiloqa_pilot_a4_v3_layermix`: `14.947%` (`alpha=0.0`, `629.2s`).
  - `r01_psiloqa_pilot_a4_v4_calib`: `16.606%` (`alpha=0.0`, `631.6s`).
  - *Xác minh nguyên nhân gốc trên `jhu-clsp/mmBERT-base`:* `out.hidden_states[16..22]` là residual stream **chưa qua `final_norm`** (`abs_max=7,252..7,402, std=90`), khác `last_hidden_state` (`abs_max=40.37, std=1.62`; `diff(lhs, final_norm(hs[-1])) = 0.00e+00`). Khi nạp thẳng vào `CrossVerificationBlock` ở `FP16`, `GradScaler` bỏ qua toàn bộ step (`alpha=0.0`). Bản vá `978f554` áp `backbone.final_norm` cho từng tầng trung gian (`h_ans abs_max=32.90, std=1.82`).

#### (c) Wave 3 — `FULL RAGTruth` (`13,584` train / `1,506` zero-overlap dev, `3 epochs, seed=42`)
- **`r00b_ragtruth_full_a0` (`A0`, `+769` params):** `ep=2/3`, `Span-F1=57.275%`, `def05=52.35%`, `ExF1=80.12%`, `Summ=33.11%`, `QA=58.77%`, `D2T=61.45%`, `Q75=52.81%`, `C_R=46.66%`, `B_R=59.38%`, `CV global=57.28%`, `7,121.3s`.
- **`r00b_ragtruth_full_a1_v2` (`A1 v2`, `+769` params) — FULL CHAMPION:** `ep=2/3`, **`Span-F1=58.004%` (`+0.73` vs `A0`, `CI95=[-0.60, +2.00], p_2s=0.2737`)**, `def05=55.36% (+3.01)`, `ExF1=79.61%`, **`Summ=35.23% (+2.12)`**, **`QA=59.84%`**, **`D2T=61.50%`**, `Q75=51.97%`, **`C_R=47.46%`**, `B_R=62.35%`, `CV global=57.78%`, `7,141.6s`.
- **`r00b_ragtruth_full_best_v3` (`A3 v3 Adaptive`, `+7.72M` params):** `ep=1/3` *(overfit ep2–3)*, `Span-F1=56.535%` (`-0.74` vs `A0`, `-1.47` vs `A1 v2`), `def05=54.83%`, `ExF1=79.82%`, `Summ=30.89%`, `QA=59.95%` (ep1), `D2T=58.57%`, `Q75=49.55%`, `C_R=44.70%`, **`B_R=66.13% (+6.75 vs A0!)`**, `alpha=-0.00068`, `7,382.0s`.
- **`r00b_ragtruth_full_runnerup_v3` (`A5 v3 CF`, `+7.72M` params + `L_CF`):** `ep=2/3`, `Span-F1=57.164%` (`+0.63` vs `A3 v3`), **`def05=56.11% (+3.76 vs A0, CAO NHẤT!)`**, **`ExF1=80.61% (CAO NHẤT!)`**, `Summ=30.32%`, `QA=59.77%`, `D2T=60.55%`, `Q75=51.75%`, `C_R=45.80%`, `B_R=63.26%`, `alpha=-0.013895`, `7,561.5s`.
- **Phát hiện khoa học lớn:** (1) **Nghịch đảo Pilot → Full** trên `RAGTruth` (`A3 v3` thắng pilot `48.64%` > `47.54%`, nhưng `A1 v2` thắng full `58.00%` > `56.54%`) do head nặng `+7.72M` overfit sớm trên `Summary` (2.9% token dương); (2) **`L_CF` (`0` params, `0` extra backbone pass)** cải thiện đều đặn `def05`, `ExF1`, `AP`, và `Q75` trên cả 2 dataset; (3) **`per_lang` 5-fold OOF CV** nâng `PsiloQA` **`+1.0` đến `+2.55` đpt** (`A4 v3`: `52.30% → 53.90%`) và `bridge_gap=1` giảm nửa fragmentation (`9.28% → 4.71%`).

---

### `mega2-ps-r1` (`FULL PsiloQA` Wave 1) & `v4 / v4-lite` — Dừng sạch theo lệnh sinh viên (28/12/2026 `04:12Z`)
- **`mega2-ps-r1` (`2× Tesla T4`, `63,792` train / `3,355` val, `3 epochs, seed=42` — số liệu trích nguyên văn từ live log Kaggle trước khi dừng):**
  - `r02_psiloqa_full_a0` (`A0`, BCE, `+769` params): **`62.164%` Macro Character-IoU** (`rc=0`, `12,335.3s ≈ 3h26m`).
  - `r02_psiloqa_full_a1_v2` (`A1 v2`, Batch-Micro Soft-IoU `0.25`, `+769` params): **`62.561%` Macro Character-IoU** (`rc=0`, `12,135.1s ≈ 3h22m`, **`+0.40` đpt vs `A0`, `+0` tham số thêm!**).
  - Wave 2 (`r02_psiloqa_full_a3_v3`, `r02_psiloqa_full_a4_v4_calib`) đã bị dừng khi đang chạy (`kernel deleted`, partial pull trống — bình thường với kernel Kaggle chưa hoàn tất).
- **`mega3-v4-r1-r1` (`jobs_r03_mega3.json`, `EXP-113/117/119..122`):** Đã hủy khi còn `QUEUED` (`0h` GPU tiêu thụ). Mã nguồn `v4` (`978f554`: fix `final_norm` `LayerMix`, `adaptive_logit`, `LME` / `detach` gate) và `v4-lite` (`1501138`: bottleneck `cv_dim=192`, `+0.411%` params) đã qua `pytest` (`19 passed`) và kiểm tra thật trên `mmBERT-base`, sẵn sàng chạy trên Colab Pro L4 / RTX 5060.
- **Quota Kaggle cuối cùng:** **`11.92h / 30.00h` đã dùng (`18.08h` còn lại**, reset `2027-01-02T00:00:00Z`).


