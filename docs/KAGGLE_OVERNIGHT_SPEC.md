# KAGGLE_OVERNIGHT_SPEC — Đặc tả Thực thi Tự chủ & Continuous Hill-Climbing (Cloud Agent CPU + Kaggle GPU)

> **Mục đích:** Điều phối phiên chạy tự chủ **liên tục leo dốc (*Continuous Hill-Climbing*)** cho **Khóa luận Tốt nghiệp (`CrossSpan-mmBERT`)** kết hợp **Antigravity Cloud Agent (CPU)** và **Kaggle GPU CLI** — **tiếp tục lặp vòng cải tiến cho đến khi hết quota GPU Kaggle hoặc người dùng yêu cầu dừng.**  
> **Mốc nền tảng:** `v0.1-proposal` (đã có `A0–A4` pilot trên `RTX 5060 8GB`, `tests/test_span_detection.py` `10/10` pass, hỗ trợ sẵn tự động `bf16` trên L4 và `fp16 + GradScaler` trên T4 trong `src/span_detection/train.py`).

---

## 1. Rào chắn Khoa học & Bảo mật (Bắt buộc — Không bao giờ vi phạm)

1. **Chi phí `$0 API`:** 100% mô hình mã nguồn mở (`jhu-clsp/mmBERT-base`), **không gọi LLM API trả phí**.
2. **Khóa cứng tập `test` chính thức:** Tuyệt đối **KHÔNG** đánh giá hay tinh chỉnh trên `PsiloQA test (2,897)` hoặc `RAGTruth test (2,700)` trong suốt vòng lặp hill-climbing. Chỉ sử dụng `PsiloQA val` (`3,355` full / `939` pilot) và `RAGTruth source_hash dev` (`1,506`, `zero_source_overlap_verified: true`).
3. **Bảo vệ đề cương sạch:** Tuyệt đối **KHÔNG** chèn số liệu thực nghiệm pilot/Kaggle vào [`docs/proposal_draft.md`](proposal_draft.md). Mọi kết quả thực đo chỉ ghi vào [`experiments/experiment_log.md`](../experiments/experiment_log.md), [`docs/proposal_validation_report.md`](proposal_validation_report.md), và `docs/overnight_kaggle_report.md`.
4. **An toàn kho mã Git:** **KHÔNG** commit `kaggle.json`, `.parquet`, `data/eval/span_detection/*.jsonl`, `kaggle_job/`, `kaggle_outputs/`, hoặc trọng số `.pt/.safetensors`. Luôn làm việc trên nhánh **`exp/kaggle-overnight`**.
5. **Trung thực học thuật (*Zero Fabrication*):** Ghi đầy đủ và trung thực cả **kết quả âm tính / nhánh bị loại / lỗi kỹ thuật**. Tuyệt đối không trộn lẫn `Macro Character-IoU` (`PsiloQA`), `AP`, `Micro Span-F1` (`RAGTruth`) và `Example-F1`. Mọi cải tiến giữ lại phải **đơn mô-đun, gọn nhẹ và bảo vệ được trước hội đồng**.

---

## 2. Quy tắc Kỹ thuật Kaggle (Anti-Failure Checklist)

Mọi kernel đẩy bằng `kaggle kernels push` phải tuân thủ 4 quy tắc bắt buộc sau:

1. **Self-extracting code bundle (~15 KB):** Đóng gói `src/span_detection/`, `experiments/configs/`, và `data/eval/span_detection/split_manifest.json` thành chuỗi `base64(tar.gz)` nhúng thẳng vào `kaggle_job/run_kaggle.py`. Nhờ đó Kaggle luôn chạy đúng **phiên bản code mới nhất** do Cloud Agent vừa sửa mà không cần GitHub token hay phụ thuộc repo public/private.
2. **Cô lập cache khỏi `/kaggle/working/`:** Luôn set:
   ```python
   os.environ["HF_HOME"] = "/tmp/hf_cache"
   os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
   os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
   os.environ["TQDM_DISABLE"] = "1"
   os.environ["PYTHONUNBUFFERED"] = "1"
   ```
   để cache HuggingFace không làm phình `kaggle kernels output`.
3. **Lưu kết quả từng run ngay khi xong:** Xuất từng file JSON kết quả và dev predictions JSONL thẳng vào `/kaggle/working/results/` ngay sau mỗi mô hình (in log kèm `flush=True` mỗi epoch) để nếu kernel timeout vẫn giữ được toàn bộ các run đã hoàn tất.
4. **Chọn GPU linh hoạt & đúng Precision:**
   - Ưu tiên `NvidiaL4` (`24 GB VRAM`, native `BF16`, `batch_size=8, grad_accum=2`).
   - Nếu tài khoản Kaggle không cho phép `NvidiaL4`, tự động fallback sang `NvidiaTeslaT4` (`16 GB VRAM`, **`FP16 + GradScaler`** tự động trong `src/span_detection/train.py`, `batch_size=4, grad_accum=4`).
   - Luôn bật `"enable_gpu": true` và `"enable_internet": true` trong `kernel-metadata.json`.

---

## 3. Quy trình Khởi tạo & Vòng lặp Continuous Hill-Climbing

### Giai đoạn 1 — Khởi tạo Hạ tầng trên Cloud VM (CPU, ~15–20 phút)
1. **Kiểm tra Kaggle CLI:** Chạy `kaggle --version` và `kaggle competitions list` (xác nhận không lỗi `401`). Tạo nhánh Git `exp/kaggle-overnight`.
2. **Sửa lỗi gốc `A3/A4` (*Adaptive Residual Fusion Gate*):**
   - Trong `src/span_detection/model.py`, thay công thức trộn cứng `0.6 * p_tok + 0.4 * span_tok_probs` (gây nén xác suất trên tập thưa `RAGTruth` khi `biaffine_bias_init = -5.0`) bằng **Adaptive Residual Fusion Gate** khởi tạo `alpha = 0.0` (đảm bảo **không bao giờ kéo tụt xác suất** khi đầu Biaffine chưa hội tụ).
   - Trong `src/span_detection/train.py`, log song song chỉ số **`tok_only`** và **`fused`** trong JSON kết quả, và thêm cờ **`--save_dev_preds <path.jsonl>`** để lưu xác suất dự đoán `dev` phục vụ hậu xử lý & paired bootstrap mà không phải chạy lại GPU.
3. **Thêm nhánh tùy chọn `Counterfactual Context-Swap Loss (L_CF)`:**
   - Bổ sung `use_cf_loss`, `cf_weight`, `cf_margin=0.4` trong `src/span_detection/losses.py` & `model.py` + config `experiments/configs/span_a5_cf.yaml`.
4. **Bộ công cụ phân tích & kiểm chứng:**
   - `src/span_detection/postprocess.py`: hiệu chỉnh ngưỡng theo ngôn ngữ/hệ chữ viết trên `dev` + nối khe 1 ký tự khoảng trắng giảm phân mảnh (`short_span_frag_rate`).
   - `src/span_detection/significance.py`: kiểm định **Paired Bootstrap (`p-value`)** trên dự đoán `dev` JSONL.
   - `src/span_detection/eval_zeroshot.py`: khung đánh giá *zero-shot* sang **`MEMERAG`** (`Balanced Accuracy`) và **`Mu-SHROOM`** (`IoU`, `Spearman ρ`).
   - `src/span_detection/plot_figures.py`: xuất 3 biểu đồ chuẩn bài báo (`PNG 300dpi` + `PDF`) vào `report/figures/`.
5. **Kiểm thử:** Mở rộng `tests/test_span_detection.py` bao phủ mọi module mới trên dummy `ModernBertConfig` (`pytest` phải **100% pass**).

### Giai đoạn 2 — Vòng lặp Nền & Continuous Hill-Climbing (`Round r = 1, 2, 3, ...`)

**Mốc khởi đầu (Baseline Kernels — chạy trước để chốt `champion`):**
- **Round 0a (`crossspan-pilot-v3`):** Chạy `A3 v3 (Adaptive Gate)`, `A4 v3 (Adaptive Gate)`, và `A5 (L_CF)` trên **cả `RAGTruth` & `PsiloQA` pilot** (`3 epochs, seed=42`). So trực tiếp với mốc RTX 5060 (`A0` & `A1 v2`).
- **Round 0b (`crossspan-ragtruth-full`):** Chạy **FULL `RAGTruth`** (`13,584` inner train / `1,506` zero-overlap dev, `3 epochs, seed=42`) cho `A0` Baseline, `A1 v2`, và cấu hình `v3` thắng từ Round 0a.

**Sau Round 0b → CHẠY VÒNG LẶP CONTINUOUS HILL-CLIMBING (`Round r = 1, 2, 3, ...`):**

> **Điều kiện dừng duy nhất:** CHỈ dừng vòng lặp khi **(a) người dùng chủ động yêu cầu DỪNG**, HOẶC **(b) Kaggle GPU hết quota / API trả lỗi cạn quota** → chuyển ngay sang Giai đoạn 3 (Finalization).

Mỗi vòng **`Round r`** tuân thủ nghiêm ngặt **6 bước chuẩn hóa**:

1. **Diagnose (Chẩn đoán):** Đọc kết quả JSON & `dev_preds.jsonl` của `champion` hiện tại trên **4 lát cắt lỗi**: *(a)* `AP − IoU` & `weak4 (cs, eu, de, fr)` + phi-Latin, *(b)* `short_span_frag_rate`, *(c)* `RAGTruth Summary / Q75`, *(d)* `Conflict Recall` vs `Baseless Recall`.
2. **Hypothesize (Chọn đúng 1 cải tiến sạch/vòng từ Thang Giả thuyết 6 Tầng):**
   - **Tầng 1 — Fusion & Calibration:** Điều chỉnh `Adaptive Residual Fusion Gate` (logit vs prob fusion, học gate phụ thuộc entropy/độ dài), hiệu chỉnh `biaffine_bias_init` theo prior thực tế từng tập (`-2.9` cho `RAGTruth` vs `-0.4` cho `PsiloQA`), cân bằng `soft_iou_weight` & `biaffine_weight`.
   - **Tầng 2 — Hard-Error Objectives:** `Counterfactual Context-Swap Loss (L_CF)`, trọng số theo độ thưa tác vụ (`Summary`/`Conflict`), quét `biaffine_focal_gamma` (`1.0 / 2.0`), label smoothing nhẹ chống overfit.
   - **Tầng 3 — Architecture Refinements:** Multi-layer Cross-Verification (ví dụ gộp tầng `16 + 22` phá điểm mù sớm hơn), tinh chỉnh `LayerScale` & tỷ lệ `lr_head / lr_backbone`, `L_max = 48` vs `32`, Multi-Sample Dropout (`5` nhánh) ở token/biaffine head.
   - **Tầng 4 — Optimization Dynamics:** *Layer-wise Learning Rate Decay (`LLRD = 0.90–0.95`)*, *EMA weights*, lịch warmup/epoch (`3 → 5 epochs`), cosine decay với min-lr.
   - **Tầng 5 — Deterministic Post-Processing *(0 GPU cost, chạy trực tiếp trên `dev_preds.jsonl`)*:** Hiệu chỉnh ngưỡng theo ngôn ngữ/hệ chữ viết (có cross-validation tránh overfit `dev`), nối khe 1 ký tự khoảng trắng, ngưỡng kết hợp `Response Gate` tối ưu.
   - **Tầng 6 — Full-Data Promotion:** Mỗi khi một ứng viên pilot vượt `champion` pilot **`≥ +0.5` điểm** (mà không đánh sụp lát cắt phụ), **đưa ngay lên chạy FULL `RAGTruth (13,584)` và/hoặc FULL `PsiloQA (63,792)`** trên Kaggle GPU!
3. **CPU Pre-Flight:** Chạy `pytest tests/test_span_detection.py` (`100%` pass) trên Cloud VM **trước khi** đẩy bất kỳ kernel nào lên Kaggle (không lãng phí quota GPU cho lỗi cú pháp/shape).
4. **Kaggle GPU Dispatch & Monitor:** Đóng gói bundle mới nhất, đẩy kernel với slug rõ ràng (`crossspan-hc-r<NN>-<tag>`), theo dõi `kaggle kernels status` tới khi `complete`, kéo JSON metrics + `dev_preds.jsonl` về `experiments/results/kaggle_overnight/` (xóa/bỏ qua mọi file `.pt/.safetensors`).
5. **Accept or Revert + Anti-Burn Guard:**
   - **ACCEPT:** Nếu ứng viên vượt `champion` trên `dev` mà không làm sụp lát cắt phụ → cập nhật `experiments/results/kaggle_overnight/champion_tracker.json`, giữ mã nguồn sạch.
   - **REVERT:** Nếu ứng viên kém/tụt điểm → **ghi trung thực kết quả âm tính** (giữ JSON kết quả + 1 dòng trong `experiment_log.md`) rồi **hoàn tác (`revert`)** phần code không hiệu quả để kho mã luôn gọn sạch.
   - **Anti-Burn Guard:** Nếu **3 vòng liên tiếp** chỉ cải thiện `< +0.15` điểm trên cùng 1 tầng/dataset → tự động **chuyển sang Tầng trực giao khác**, **đổi dataset (`RAGTruth` ↔ `PsiloQA`)**, hoặc **nâng lên xác nhận full-data**.
6. **Live Checkpointing sau MỖI vòng:** Cập nhật ngay `experiments/experiment_log.md` (`EXP-106+`), `docs/overnight_kaggle_report.md`, `git commit` và `git push origin exp/kaggle-overnight` sau từng vòng để dù dừng bất kỳ lúc nào (hoặc cạn quota đột ngột) vẫn giữ **100% thành quả**.

### Giai đoạn 3 — Đóng gói & Tổng kết (Khi hết quota GPU hoặc nhận lệnh DỪNG)
1. Chạy `postprocess.py` và `significance.py` (Paired Bootstrap) trên toàn bộ `dev_preds.jsonl` của `champion` vs `A0`/`A1 v2`.
2. Chạy `plot_figures.py` tái tạo đầy đủ biểu đồ tiến trình hill-climbing + 4 lát cắt lỗi vào `report/figures/` (`PNG 300dpi` + `PDF`).
3. Đồng bộ cấu hình `champion` cuối cùng vào `src/span_detection/build_colab_notebook.py` và sinh lại `notebooks/CrossSpan_mmBERT_Colab_Full.ipynb` (`nbformat.validate` pass).
4. Hoàn thiện [`experiments/experiment_log.md`](../experiments/experiment_log.md), [`docs/proposal_validation_report.md`](proposal_validation_report.md), và `docs/overnight_kaggle_report.md` (bảng lịch sử mọi vòng Accept/Revert, so sánh với mốc RTX 5060, và hướng dẫn chạy `3 seeds` mở khóa `test` về sau).
5. Kiểm tra cuối: `pytest` 100% pass, xác minh `docs/proposal_draft.md` **0 số liệu thực nghiệm rò rỉ** & `15/15` citations khớp `report/references.bib`, commit & push lần cuối lên nhánh **`exp/kaggle-overnight`**.
