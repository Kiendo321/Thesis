# Báo cáo Thực nghiệm Tự chủ Liên tục — CrossSpan-mmBERT (Kaggle GPU Overnight)

> **Nhánh Git:** `exp/kaggle-overnight` (tách từ `main` `01766c2`)  
> **Chi phí API:** `$0` (100% open-weight `jhu-clsp/mmBERT-base`, 1 backbone forward pass, tham số thêm ≤ 5%)  
> **Bảo vệ dữ liệu:** Khóa cứng tập test chính thức (`PsiloQA test: 2,897`, `RAGTruth test: 2,700`). Không chỉnh sửa [`docs/proposal_draft.md`](proposal_draft.md).  
> **Trạng thái:** Đang khởi chạy Round 0a (`crossspan-hc-r00-v3`).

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

## 2. Hạ tầng v3 đã triển khai trước Round 0a

1. **`WordAwareResidualAdapter` (Pre-LN + LayerScale `0.01`):** Khắc phục hiện tượng post-LN không LayerScale làm xáo trộn đặc trưng tiền huấn luyện của `mmBERT-base` tại step 0.
2. **Vectorized `BoundedBiaffineHead.max_pool_to_tokens`:** Chuyển vòng lặp đôi `O(W²)` sang `F.max_pool1d` theo chiều rộng `W`, cho kết quả khớp tuyệt đối (`atol=1e-6`).
3. **Adaptive Residual Fusion Gate (`biaffine_fusion_mode: adaptive_residual`):** Thay phép trộn cứng `0.6*p_tok + 0.4*span_tok_probs` bằng cổng học được `tok_logits + alpha * g_t * (span_tok_probs - sigmoid(bias_offset))`, khởi tạo `alpha = 0.0` nên tại step 0 đầu ra **bảo toàn chính xác `tok_logits`**, đồng thời giám sát song song `0.5 * raw + 0.5 * fused` cho cả token loss và soft-IoU loss.
4. **Counterfactual Context-Swap Loss (`L_CF`, 1 backbone pass):** Đảo ngữ cảnh trong batch (`torch.roll(seq_h.detach(), shifts=1, dims=0)`) để ép xác suất hallucination tăng tối thiểu `margin=0.4` trên các token vốn được hỗ trợ, không tốn thêm lượt forward qua backbone.
5. **Đánh giá & Phân tích:** `train.py` ghi song song `tok_only` và `fused`, xuất `best_epoch` `dev_preds.jsonl`; thêm `postprocess.py` (nối khe 1 ký tự khoảng trắng + K-fold CV threshold), `significance.py` (paired bootstrap `n=1000, seed=42`), `plot_figures.py`, và `kaggle_dispatch.py` (self-extracting bundle, vòng thử lại `50s` khi `QUEUED`, fallback `NvidiaL4 → NvidiaTeslaT4` song song 2 GPU).

---

## 3. Nhật ký tiến trình Continuous Hill-Climbing

| Round | Exp | Dataset / Mode | Thay đổi chính | Metric chính (tuned) | Tok-only | Def 0.5 | Slice nổi bật | Trạng thái | Ghi chú |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| *ref* | `EXP-102` | RAGTruth pilot | `A1 v2` (RTX 5060) | `47.54%` | `47.54%` | `43.16%` | Summ=`29.11%`, Q75=`42.04%` | baseline | Mốc cần vượt |
| *ref* | `EXP-104` | PsiloQA pilot | `A3 v2` (RTX 5060) | `51.82%` | — | `48.54%` | weak4=`41.01%`, frag=`3.24%` | baseline | Mốc cần vượt |

*(Sẽ cập nhật ngay sau từng round hoàn tất trên Kaggle GPU.)*

---

## 4. Kiểm định thống kê (Paired Bootstrap) & Hậu xử lý (Zero-GPU)

*(Sẽ cập nhật khi có `dev_preds.jsonl` từ Kaggle.)*

---

## 5. Vấn đề kỹ thuật & Nhật ký đổi hướng

- Đã xác minh trên Kaggle CLI `2.2.6` (tài khoản `kingstar123`, quota GPU **`30.00h / 30.00h` còn nguyên**): `kaggle kernels delete -y <slug>` hoạt động tốt ngay khi kernel ở trạng thái `QUEUED`.
- **Phát hiện 1 (19:02Z):** `NvidiaL4` không khả dụng trên tài khoản Kaggle miễn phí (`P100` đã ngừng từ 09/2026); 9 lần thử đầu trên `NvidiaL4` đều kẹt `QUEUED`. Đã đối chiếu metadata kernel GPU cũ của tài khoản (`machineShape: "NvidiaTeslaT4"`).
- **Phát hiện 2 (19:08Z & 19:16Z — Sliding-window HTTP 429):** Sau 13 lần `SaveKernel` trong 16 phút (`19:08:38Z`), Kaggle trả `429 Too Many Requests`. Sau `6.5` phút cooldown (`19:15:15Z`), `attempt 1` (`NvidiaTeslaT4/script`) thành công (`rc=0`), kẹt `QUEUED` `50s`, xóa, đợi `30s`, và `attempt 2` (`19:16:46Z`) **lập tức bị `429` trở lại** — chứng tỏ cửa sổ rate-limit trượt của `SaveKernel` đang đầy và việc xóa ở `50s` làm mất vị trí FIFO lẫn mất lượt `SaveKernel`.
- **Chiến lược mới (Patient Hold + Notebook Mode):**
  - Chờ cooldown đến `19:23:00Z`, thêm cờ `--hold_queued` (không xóa kernel khi còn `QUEUED`; giữ chỗ trong hàng đợi và poll HTTPS GET mỗi `20s`, **0 lệnh `SaveKernel` phát sinh**).
  - Chuyển `mega1` sang `kernel_type: "notebook"` trên `NvidiaTeslaT4` (T4 x2, chạy 2 worker song song, `prefetch_backbone()` tải trước `mmBERT-base`).
  - Gộp **3 wave (`16` jobs)** vào 1 session duy nhất: Wave 1 (`6` pilot v3) → Wave 2 (`6` pilot `MSD 5x` + `IntraWordConsistencyLoss 0.15` + `LLRD 0.90` + **`Top-K LayerMix +3 params`**) → Wave 3 (`4` Full `RAGTruth 13,584`: `A0`, `A1 v2`, và tự động chọn top-2 pilot v3 thắng cuộc).
