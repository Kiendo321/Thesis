# Báo cáo Thực nghiệm Tự chủ Liên tục — CrossSpan-mmBERT (Kaggle GPU Overnight)

> **Nhánh Git:** `exp/kaggle-overnight` (tách từ `main` `01766c2`)  
> **Chi phí API:** `$0` (100% open-weight `jhu-clsp/mmBERT-base`, 1 backbone forward pass, tham số thêm ≤ 5%)  
> **Bảo vệ dữ liệu:** Khóa cứng tập test chính thức (`PsiloQA test: 2,897`, `RAGTruth test: 2,700`). Không chỉnh sửa [`docs/proposal_draft.md`](proposal_draft.md).  
> **Trạng thái:** Đã hoàn tất **`mega1-v2-r1` (`18/18 rc=0`)**; **`mega2-ps-r1`** (`Full PsiloQA`) đã xong Wave 1 (`A0=62.164%`, `A1 v2=62.561%`) và đang chạy Wave 2 (`A3 v3`, ETA ~`05:05Z`). Đã vá lỗi `LayerMix` pre-`final_norm` + thêm `adaptive_logit` / `LME` / `detach` ở commit `978f554`.

---

## 1. Mốc đối chiếu nền tảng (RTX 5060 8GB Pilot, `seed=42`, `2 epochs`)

| Dataset | Model | Metric chính (tuned) | Default 0.5 | Hard Slices / Chẩn đoán |
| :--- | :--- | :---: | :---: | :--- |
| **RAGTruth pilot** (`1,506/1,506`) | `A0` (BCE) | `46.22%` Span-F1 | `32.80%` | Ex=`71.53%`, Summ=`27.93%`, Q75=`40.30%`, C_R=`34.16%`, B_R=`47.42%` |
| **RAGTruth pilot** | **`A1 v2` (Soft-IoU)** | **`47.54%`** Span-F1 | `43.16%` | Ex=`74.66%`, Summ=`29.11%`, Q75=`42.04%`, C_R=`40.33%`, B_R=`50.78%` |
| **RAGTruth pilot** | `A2 v2` (+Cross-Verify) | `44.69%` Span-F1 | `39.06%` | Ex=`73.21%`, Summ=`24.28%`, Q75=`35.73%`, C_R=`36.27%`, B_R=`52.49%` |
| **RAGTruth pilot** | `A3 v2` (+Word+Biaffine) | `41.79%` Span-F1 | `18.72%` | Bị nén xác suất do `0.6/0.4` cứng + `bias=-5.0` |
| **RAGTruth pilot** | `A4 v2` (+RespGate) | `42.04%` Span-F1 | `23.73%` | B_R=`54.05%`, Ex=`74.07%`; w/ gate `0.5`: `42.26%` |
| **PsiloQA pilot** (`3,189/939`) | `A0` (BCE) | `50.85%` Macro IoU | — | AP=`63.79%`, gap=`12.93`, weak4=`40.40%`, frag=`9.28%` |
| **PsiloQA pilot** | `A1 v2` (Soft-IoU) | `51.06%` Macro IoU | `50.31%` | AP=`64.84%`, gap=`13.78`, weak4=`39.76%`, frag=`11.05%` |
| **PsiloQA pilot** | `A2 v2` (+Cross-Verify) | `50.18%` Macro IoU | `ep1: 51.58%` | frag=`3.68%` (giảm 2.5×) |
| **PsiloQA pilot** | **`A3 v2` (+Word+Biaffine)** | **`51.82%`** Macro IoU | `48.54%` | AP=`63.30%`, gap=`11.48`, weak4=`41.01%`, frag=`3.24%` |
| **PsiloQA pilot** | `A4 v2` (+RespGate) | `50.73%` Macro IoU | `47.19%` | EN=`67.73%`, zh=`50.02%`, frag=`3.98%` |

*Lưu ý chuẩn mực:* Không bao giờ trộn lẫn `Macro Character-IoU` (`PsiloQA`), `AP`, `Micro Span-F1` (`RAGTruth`) và `Example-F1`.

---

## 2. Hạ tầng v3/v4 đã triển khai

1. **`WordAwareResidualAdapter` (Pre-LN + LayerScale `0.01`):** Bảo toàn đặc trưng tiền huấn luyện của `mmBERT-base` tại step 0.
2. **Vectorized `BoundedBiaffineHead.max_pool_to_tokens` & `max_pool_logits_to_tokens`:** Chuyển vòng lặp đôi `O(W²)` sang `F.max_pool1d` theo chiều rộng `W` (`atol=1e-6`).
3. **Adaptive Residual / Logit Fusion Gate (`adaptive_residual` & `adaptive_logit`):** Thay trộn cứng `0.6/0.4` bằng cổng học được; `v4` (`978f554`) bổ sung `adaptive_logit` + `fuse_alpha_lr_mult=20×` để khắc phục `fuse_alpha` bị kẹt sát `0`.
4. **Counterfactual Context-Swap Loss (`L_CF`, 1 backbone pass):** Đảo ngữ cảnh trong batch (`torch.roll(seq_h.detach(), shifts=1, dims=0)`) không tốn thêm forward qua backbone.
5. **Bản vá `v4` (`978f554`):** (a) Chuẩn hóa `backbone.final_norm` cho từng tầng trung gian trong `LayerMix` (sửa tràn `FP16` từ `abs_max≈7,400` → `32.90`); (b) Thêm `resp_lse_length_norm` (Log-Mean-Exp khử thiên lệch độ dài `ln(T_A)/τ`) và `detach_resp_lse`.
6. **Đánh giá & Phân tích:** `train.py` (T4 native `FP16` gate), `postprocess.py` (nối khe 1 ký tự + K-fold CV threshold), `significance.py` (paired bootstrap `n=1000, seed=42`), `analyze_round.py`, `kaggle_dispatch.py` & `kaggle_multi_monitor.py`.

---

## 3. Nhật ký tiến trình Continuous Hill-Climbing

| Round | Exp | Dataset / Mode | Thay đổi chính | Metric chính (tuned) | Tok-only | Def 0.5 | Slice nổi bật | Trạng thái | Ghi chú |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| *ref* | `EXP-102` | RAGTruth pilot | `A1 v2` (RTX 5060) | `47.54%` | `47.54%` | `43.16%` | Summ=`29.11%`, Q75=`42.04%` | baseline | Mốc cần vượt |
| *ref* | `EXP-104` | PsiloQA pilot | `A3 v2` (RTX 5060) | `51.82%` | — | `48.54%` | weak4=`41.01%`, frag=`3.24%` | baseline | Mốc cần vượt |
| `mega1` W1 | `EXP-106` | RAGTruth pilot | **`A3 v3` Adaptive (`3 ep`)** | **`48.64%`** | `48.64%` | `47.19%` | Ex=`76.06%`, Summ=`26.38%`, C_R=`36.48%` | **ACCEPT (pilot)** | `+1.10` vs `A1 v2`, `+6.85` vs `A3 v2` |
| `mega1` W1 | `EXP-107` | RAGTruth pilot | `A4 v3` (+RespGate) | `44.84%` | `44.84%` | `40.44%` | Summ=`23.20%`, C_R=`29.58%` | negative | RespGate hại `RAGTruth` (`-3.81`, `p=0.002`) |
| `mega1` W1 | `EXP-108` | RAGTruth pilot | `A5 v3` (`A4 + L_CF`) | `45.69%` | `45.70%` | `44.25%` | Summ=`26.34%`, C_R=`34.29%`, B_R=`53.59%` | keep signal | `L_CF` `+0.85` vs `A4 v3`, `def05 +3.81` |
| `mega1` W1 | `EXP-106` | PsiloQA pilot | `A3 v3` Adaptive (`3 ep`) | `50.01%` | `50.01%` | `49.27%` | AP=`61.40%`, gap=`11.39`, **frag=`3.68%`** | tested | CV `per_lang=51.67%` |
| `mega1` W1 | `EXP-107` | PsiloQA pilot | **`A4 v3` (+RespGate)** | **`52.30%`** | `52.30%` | `50.79%` | AP=`61.43%`, **gap=`9.14`**, weak4=`41.15%` | **ACCEPT (pilot)** | `+0.48` vs `A3 v2`; CV `per_lang=53.90%` |
| `mega1` W1 | `EXP-108` | PsiloQA pilot | `A5 v3` (`A4 + L_CF`) | `52.23%` | `52.21%` | **`51.65%`** | **AP=`64.01%`**, frag=`7.51%` | keep signal | `L_CF` `+2.58` AP, `+0.86` def05 vs `A4 v3` |
| `mega1` W2 | `EXP-109` | RAGTruth pilot | `A3 v3 msd_wc` (`LLRD=0.90`) | `41.54%` | `41.54%` | `33.85%` | Summ=`22.90%` | **PRUNED** | `-7.10` vs `A3 v3` (`LLRD=0.90` quá thấp) |
| `mega1` W2 | `EXP-110` | RAGTruth pilot | `A4 v3 msd_wc` (`LLRD=0.90`) | `39.41%` | `39.41%` | `32.28%` | Summ=`23.50%` | **PRUNED** | `-5.43` vs `A4 v3` |
| `mega1` W2 | `EXP-109` | PsiloQA pilot | `A3 v3 msd_wc` (`LLRD=0.90`) | `48.25%` | `48.25%` | `46.17%` | AP=`59.42%`, frag=`5.89%` | **PRUNED** | `-1.76` vs `A3 v3` |
| `mega1` W2 | `EXP-110` | PsiloQA pilot | `A4 v3 msd_wc` (`LLRD=0.90`) | `49.49%` | `49.49%` | `48.13%` | AP=`60.59%`, frag=`8.54%` | **PRUNED** | `-2.81` vs `A4 v3` |
| `mega1` W2 | `EXP-111/112` | Both pilots | `layermix` / `v4_calib` (bug) | `0.26%` / `14.95%` | same | — | `alpha=0.0` (skipped steps) | **BUG (fixed)** | Pre-`final_norm` overflow, đã sửa `978f554` |
| `mega1` W3 | `EXP-101` | **RAGTruth FULL** | `A0` (BCE, `+769`, `3 ep`) | `57.28%` | `57.28%` | `52.35%` | Ex=`80.12%`, Summ=`33.11%`, Q75=`52.81%`, B_R=`59.38%` | **full baseline** | `ep=2/3`, `7,121s` |
| `mega1` W3 | `EXP-102` | **RAGTruth FULL** | **`A1 v2` (Soft-IoU, `+769`)** | **`58.00%`** | `58.00%` | `55.36%` | **Summ=`35.23%`**, QA=`59.84%`, **C_R=`47.46%`**, B_R=`62.35%` | **ACCEPT (full champ)** | **`+0.73` vs `A0`, `+0` params!**, `ep=2/3` |
| `mega1` W3 | `EXP-106` | **RAGTruth FULL** | `A3 v3` (`+7.72M`) | `56.54%` | `56.54%` | `54.83%` | Summ=`30.89%`, **B_R=`66.13%`** | negative (full) | `ep=1/3` overfit, nghịch đảo pilot→full |
| `mega1` W3 | `EXP-108` | **RAGTruth FULL** | `A5 v3` (`+7.72M + L_CF`) | `57.16%` | `57.17%` | **`56.11%`** | **Ex=`80.61%`**, Summ=`30.32%`, B_R=`63.26%` | mixed (best cal.) | `+0.63` vs `A3 v3`, kỷ lục `def05` & `ExF1` |
| `mega2` W1 | `EXP-101` | **PsiloQA FULL** | `A0` (BCE, `+769`, `3 ep`) | `62.164%` | `62.164%` | — | *(chờ pull `mega2`)* | full baseline | `12,335.3s` (`~3h26m`) |
| `mega2` W1 | `EXP-102` | **PsiloQA FULL** | **`A1 v2` (Soft-IoU, `+769`)** | **`62.561%`** | `62.561%` | — | *(chờ pull `mega2`)* | **interim full champ** | **`+0.40` vs `A0`, `+0` params!**, `12,135.1s` |

---

## 4. Kiểm định thống kê (Paired Bootstrap `n=1000, seed=42`) & Hậu xử lý (5-Fold OOF CV)

| So sánh | Metric | Base | Cand | Delta | CI 95% | `p` (2-sided) | Ý nghĩa (`<0.05`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RAGTruth FULL`: `A1 v2` vs `A0` | Span-F1 | `57.28%` | `58.00%` | `+0.73` | `[-0.60, +2.00]` | `0.2737` | Chưa (1 seed) |
| `RAGTruth FULL`: `A3 v3` vs `A0` | Span-F1 | `57.28%` | `56.54%` | `-0.74` | `[-2.49, +0.91]` | `0.4515` | Không |
| `RAGTruth FULL`: `A3 v3` vs `A1 v2` | Span-F1 | `58.00%` | `56.54%` | `-1.47` | `[-3.09, +0.19]` | `0.0839` | Biên |
| `RAGTruth FULL`: `A5 v3` vs `A0` | Span-F1 | `57.28%` | `57.16%` | `-0.11` | `[-1.93, +1.65]` | `0.9391` | Không |
| `RAGTruth FULL`: `A5 v3` vs `A1 v2` | Span-F1 | `58.00%` | `57.16%` | `-0.84` | `[-2.53, +0.92]` | `0.3716` | Không |
| `RAGTruth pilot`: `A3 v3` vs `A4 v3` | Span-F1 | `44.83%` | `48.64%` | **`+3.81`** | `[+2.16, +5.48]` | **`0.0020`** | **Có (`**`)** |
| `RAGTruth pilot`: `A5 v3` vs `A4 v3` | Span-F1 | `44.83%` | `45.70%` | `+0.87` | `[-0.20, +2.15]` | `0.1578` | Chưa |
| `PsiloQA pilot`: `A4 v3` vs `A3 v3` | Macro IoU | `50.01%` | `52.30%` | **`+2.28`** | `[+0.37, +4.09]` | **`0.0160`** | **Có (`*`)** |

**Hậu xử lý không tốn GPU (5-fold OOF CV trên `mega1`):**
- **`PsiloQA` per-language threshold calibration** tăng mạnh trên **cả 3** mô hình khỏe: `A3 v3` (`49.12% → 51.67%`, `+2.55`), **`A4 v3` (`52.30% → 53.90%`, `+1.60`)**, `A5 v3` (`52.24% → 53.25%`, `+1.01`).
- **`bridge_gap=1`** giảm **một nửa** tỷ lệ đứt gãy span ngắn trên `PsiloQA` (`A4 v3`: **`9.28% → 4.71%`**, `IoU 52.30% → 52.62%`; `A5 v3`: **`7.51% → 4.12%`**, `IoU 52.24% → 52.47%`).

---

## 5. Vấn đề kỹ thuật & Nhật ký đổi hướng

- Đã xác minh trên Kaggle CLI `2.2.6` (tài khoản `kingstar123`, quota GPU **`30.00h / 30.00h` còn nguyên**): `kaggle kernels delete -y <slug>` hoạt động tốt ngay khi kernel ở trạng thái `QUEUED`.
- **Phát hiện 1 (19:02Z):** `NvidiaL4` không khả dụng trên tài khoản Kaggle miễn phí (`P100` đã ngừng từ 09/2026); 9 lần thử đầu trên `NvidiaL4` đều kẹt `QUEUED`. Đã đối chiếu metadata kernel GPU cũ của tài khoản (`machineShape: "NvidiaTeslaT4"`).
- **Phát hiện 2 (19:08Z & 19:16Z — Sliding-window HTTP 429):** Sau 13 lần `SaveKernel` trong 16 phút (`19:08:38Z`), Kaggle trả `429 Too Many Requests`. Sau `6.5` phút cooldown (`19:15:15Z`), `attempt 1` (`NvidiaTeslaT4/script`) thành công (`rc=0`), kẹt `QUEUED` `50s`, xóa, đợi `30s`, và `attempt 2` (`19:16:46Z`) **lập tức bị `429` trở lại** — chứng tỏ cửa sổ rate-limit trượt của `SaveKernel` đang đầy và việc xóa ở `50s` làm mất vị trí FIFO lẫn mất lượt `SaveKernel`.
- **Phát hiện 3 (20:16Z — Xác nhận chính thức từ Kaggle Staff `product-feedback/766456`):** Cả `nb-r1` (`25.8` phút hold) lẫn `nb-r2` (`25.8` phút hold) đều `QUEUED` không lỗi (`quota 30.00h/30.00h` còn nguyên). Bài đăng chính thức của Kaggle Staff (12/2026) xác nhận nhu cầu GPU miễn phí `T4 x2` tăng gấp đôi, tạo hàng đợi FIFO thực 1.000–2.000+ người; **xóa session đang `QUEUED` làm mất vị trí FIFO**.
- **Phát hiện 4 (21:11Z — ĐÃ CẤP `2× Tesla T4` thật sau `81.6` phút FIFO! + Sửa 2 lỗi runtime):**
  - `crossspan-hc-mega1-nb-r2` vào `RUNNING` lúc `21:11:51Z` trên **`2× Tesla T4 (15.64 GB VRAM, 2.68 TB /tmp, torch 2.11.0+cu130)`**, chỉ tốn `0.02h` quota (`29.98h` còn lại).
  - **Lỗi #1 (đã sửa):** `ensure_packages()` import trực tiếp `transformers=5.20.2` vào `sys.modules` trước khi hạ xuống `4.x`, khiến `prefetch_backbone()` cùng process lỗi `ValueError: Offending backend: keras_nlp`. Đã đổi sang kiểm tra version qua `importlib.metadata.version(...)` (0 import) và chạy `prefetch_backbone()` trong **subprocess Python sạch** xác minh `<5.0.0`.
  - **Lỗi #2 (tối ưu tốc độ 3–4×):** `torch 2.11` báo `is_bf16_supported() == True` trên T4 (`sm_75`) qua giả lập phần mềm chậm. Đã chặn `use_bf16` theo `get_device_capability()[0] >= 8` để T4 dùng Tensor-Core `FP16 + GradScaler`.
  - **Chiến lược Dual-FIFO song song:** Xếp hàng đồng thời **Slot #1 `mega1-v2`** (`18` jobs: Wave 1+2 pilots gồm `EXP-112 L_max=48` + Wave 3 Full `RAGTruth 13,584`) và **Slot #2 `mega2-ps`** (`4` jobs Full `PsiloQA 63,792`: `A0`, `A1 v2`, `A3 v3`, `A4 v4 Calib L48`), chỉ tốn `0` lệnh `SaveKernel` khi theo dõi.

---

## 6. Chẩn đoán Tokenization & Span-Width trên `mmBERT-base` (CPU Zero-GPU, `train/dev` ONLY)

> Chạy bằng [`src/span_detection/eda_diagnostics.py`](../src/span_detection/eda_diagnostics.py) → [`token_span_diagnostics.json`](../experiments/results/kaggle_overnight/token_span_diagnostics.json). Tuyệt đối **KHÔNG** đọc tập `test`.

| Chỉ số | `PsiloQA` (`4,128` mẫu) | `RAGTruth` (`3,012` mẫu) | Hệ quả thiết kế |
| :--- | :---: | :---: | :--- |
| `aligned_zero_rate` (span mất khi map offset) | `0.07%` (`4/5,544`) | **`0.00%`** (`0/2,494`) | Xác nhận `data.py` căn chỉnh chính xác |
| `ans_truncated_rate` (`max_answer_len=512`) | `0.65%` | **`0.00%`** | Không mất ngữ cảnh câu trả lời |
| Token positive rate | `41.78%` (`logit=-0.33`) | `5.60%` (`logit=-2.83`) | `Summary` cực thưa: **`2.93%`** vs `QA`: `8.39%` |
| Độ rộng span `p50 / p90 / p95` (token) | `7.0 / 49.1 / 83.0` | `6.0 / 24.0 / 34.0` | Đuôi dài tập trung ở `QA` & đa ngôn ngữ |
| Tỷ lệ cắt cụt **`L_max=32 → 48 → 64`** | **`15.8% → 10.3% → 7.4%`** | **`5.4% → 2.2% → 1.3%`** | **`RAGTruth QA`: `20.04% → 9.47%`!** |
| Mật độ cặp span `p_span` (`L_max=32 / 48`) | `6.5e-4 / 5.1e-4` | `1.6e-4 / 1.2e-4` | Mật độ span thưa hơn token **~350×** trên `RAGTruth` |
| `optimal_bias_init = log(p/(1-p))` (`L32 / L48`) | `-7.34 / -7.58` | `-8.73 / -9.05` | Lý giải gốc vì sao `0.6/0.4` cứng + `bias=-5.0` nén xác suất |

**Subword-per-word fertility (bằng chứng định lượng cho `WordAwareResidualAdapter` & `IntraWordConsistencyLoss`):**
- Tiếng Anh (`RAGTruth`): `1.25–1.28` subwords/từ (`16.8–19.0%` từ bị tách); `PsiloQA EN`: `1.475` (`23.4%`).
- Ngôn ngữ chắp dính / phi-Latin trên `PsiloQA`: **`fi = 2.964` (`76.7%` từ bị tách)**, **`eu = 2.365` (`68.4%`)**, **`hi = 2.306` (`58.6%`)**, **`ar = 2.208` (`57.1%`)**, **`sv = 2.145` (`54.6%`)**, **`cs = 2.114` (`57.8%`)**.
- Đã thêm cấu hình hiệu chuẩn **`experiments/configs/span_a4_v4_calibrated.yaml` (`EXP-112`)** (`biaffine_max_width=48`, `biaffine_bias_init=-7.5`, `LayerMix`, `MSD 5×`, `IntraWordConsistency`, `LLRD 0.90`) sẵn sàng cho `mega2` / Colab Pro.
