# KAGGLE_OVERNIGHT_SPEC — Đặc tả Thực thi Tự chủ (Cloud Agent CPU + Kaggle GPU)

> **Mục đích:** Điều phối phiên chạy đêm tự chủ cho **Khóa luận Tốt nghiệp (`CrossSpan-mmBERT`)** kết hợp **Antigravity Cloud Agent (CPU)** để nâng cấp mã nguồn/kiểm thử/phân tích và **Kaggle GPU CLI** để chạy thực nghiệm thật.  
> **Mốc nền tảng:** `v0.1-proposal` (đã có `A0–A4` pilot trên `RTX 5060 8GB`, `tests/test_span_detection.py` `10/10` pass, hỗ trợ sẵn tự động `bf16` trên L4 và `fp16 + GradScaler` trên T4 trong `src/span_detection/train.py`).

---

## 1. Rào chắn Khoa học & Bảo mật (Bắt buộc)

1. **Chi phí `$0 API`:** 100% mô hình mã nguồn mở (`jhu-clsp/mmBERT-base`), **không gọi LLM API trả phí**.
2. **Khóa cứng tập `test` chính thức:** Tuyệt đối **KHÔNG** đánh giá hay tinh chỉnh trên `PsiloQA test (2,897)` hoặc `RAGTruth test (2,700)`. Chỉ sử dụng `PsiloQA val` (`3,355` full / `939` pilot) và `RAGTruth source_hash dev` (`1,506`, `zero_source_overlap_verified: true`).
3. **Bảo vệ đề cương sạch:** Tuyệt đối **KHÔNG** chèn số liệu thực nghiệm pilot/Kaggle vào [`docs/proposal_draft.md`](proposal_draft.md). Mọi kết quả thực đo chỉ ghi vào [`experiments/experiment_log.md`](../experiments/experiment_log.md), [`docs/proposal_validation_report.md`](proposal_validation_report.md), và `docs/overnight_kaggle_report.md`.
4. **An toàn kho mã Git:** **KHÔNG** commit `kaggle.json`, `.parquet`, `data/eval/span_detection/*.jsonl`, `kaggle_job/`, `kaggle_outputs/`, hoặc trọng số `.pt/.safetensors`. Luôn làm việc trên nhánh mới **`exp/kaggle-overnight`**.
5. **Trung thực học thuật (*Zero Fabrication*):** Ghi đầy đủ và trung thực cả **kết quả âm tính / lỗi / nhánh không vượt baseline**. Tuyệt đối không trộn lẫn `Macro Character-IoU` (`PsiloQA`), `AP`, `Micro Span-F1` (`RAGTruth`) và `Example-F1`.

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

## 3. Quy trình 3 Giai đoạn Chạy Đêm

### Giai đoạn 1 — Cloud VM (CPU, ~15–20 phút)
1. **Kiểm tra Kaggle CLI:** Chạy `kaggle --version` và `kaggle competitions list` (xác nhận không lỗi `401`). Tạo nhánh Git `exp/kaggle-overnight`.
2. **Sửa lỗi gốc `A3/A4` (*Adaptive Residual Fusion Gate*):**
   - Trong `src/span_detection/model.py`, thay công thức trộn cứng `0.6 * p_tok + 0.4 * span_tok_probs` (vốn làm nén xác suất trên tập thưa `RAGTruth` khi `biaffine_bias_init = -5.0`) bằng **Adaptive Residual Fusion Gate** khởi tạo `alpha = 0.0` (ví dụ `z_fused = z_tok + alpha * logit(span_tok_probs)` hoặc `gate * p_tok + (1 - gate) * span_tok_probs` với `gate` khởi tạo gần `1.0`), đảm bảo **không bao giờ kéo tụt xác suất** khi đầu Biaffine chưa hội tụ.
   - Trong `src/span_detection/train.py`, log song song chỉ số **`tok_only`** và **`fused`** trong JSON kết quả, và thêm cờ **`--save_dev_preds <path.jsonl>`** để lưu xác suất dự đoán `dev` phục vụ hậu xử lý & paired bootstrap mà không phải chạy lại GPU.
3. **Thêm nhánh tùy chọn `Counterfactual Context-Swap Loss (L_CF)`:**
   - Bổ sung `use_cf_loss`, `cf_weight`, `cf_margin=0.4` trong `src/span_detection/losses.py` & `model.py` + config mới `experiments/configs/span_a5_cf.yaml`.
4. **Xây dựng bộ công cụ đánh giá & trực quan hóa:**
   - `src/span_detection/postprocess.py`: hiệu chỉnh ngưỡng theo ngôn ngữ/hệ chữ viết trên `dev` + nối khe 1 ký tự khoảng trắng giảm phân mảnh (`short_span_frag_rate`).
   - `src/span_detection/significance.py`: kiểm định **Paired Bootstrap (`p-value`)** trên dự đoán `dev` JSONL.
   - `src/span_detection/eval_zeroshot.py`: khung đánh giá *zero-shot* từ checkpoint sang **`MEMERAG`** (`Balanced Accuracy`) và **`Mu-SHROOM`** (`IoU`, `Spearman ρ`).
   - `src/span_detection/plot_figures.py`: xuất 3 biểu đồ chuẩn bài báo (`PNG 300dpi` + `PDF`) vào `report/figures/`.
5. **Kiểm thử toàn diện:** Mở rộng `tests/test_span_detection.py` bao phủ mọi module mới trên dummy `ModernBertConfig` (`pytest` phải **100% pass** trước khi đẩy Kaggle).

### Giai đoạn 2 — Kaggle GPU Batch Kernels (3 Kernels tách gọn)
*(Trong mỗi kernel: chạy `src/span_detection/download_and_audit.py` rồi `src/span_detection/data.py` để tái tạo đúng splits `seed=42`.)*

1. **Kernel 1 — `crossspan-pilot-v3` (~40–60 phút):**
   - Chạy **`A3 v3 (Adaptive Gate)`**, **`A4 v3 (Adaptive Gate)`**, và **`A5 (L_CF)`** trên cả **`RAGTruth` pilot** và **`PsiloQA` pilot** (`3 epochs, seed=42`), lưu JSON metrics + dev prediction JSONLs.
   - So sánh trực tiếp với mốc RTX 5060 đã lưu (`A0` & `A1 v2` trong `experiments/results/`).
2. **Kernel 2 — `crossspan-ragtruth-full` (~2–3.5 giờ):**
   - Chạy **FULL `RAGTruth`** (`13,584` inner train / `1,506` zero-overlap dev, `3 epochs, seed=42`) cho **`A0` Baseline**, **`A1 v2`**, và **cấu hình `v3` thắng cuộc** từ Kernel 1.
   - Lưu JSON metrics + dev prediction JSONLs (không lưu hàng loạt checkpoint nặng; tối đa chỉ giữ 1 best `state_dict` nếu thực sự cần và tuyệt đối không commit file `.pt` lên Git).
3. **Kernel 3 — `crossspan-psiloqa-full` *(tùy chọn nếu còn thời gian & quota, ~2–3.5 giờ)*:**
   - Chạy **FULL `PsiloQA`** (`63,792` train / `3,355` val, `2–3 epochs, seed=42`) cho **`A0` Baseline** và **cấu hình `v3` thắng cuộc**.

### Giai đoạn 3 — Cloud VM (Thu hoạch, Phân tích & Chốt Báo cáo)
1. Kéo kết quả từng kernel bằng `kaggle kernels output` vào `experiments/results/kaggle_overnight/` (xóa/bỏ qua mọi file trọng số `.pt/.safetensors` trước khi commit Git).
2. Chạy `postprocess.py` và `significance.py` trên các file dev prediction JSONLs thu được; chạy `plot_figures.py` tái tạo `report/figures/*.png` & `.pdf` có tích hợp số liệu Kaggle mới.
3. Đồng bộ cấu hình thắng cuộc vào `src/span_detection/build_colab_notebook.py` và sinh lại `notebooks/CrossSpan_mmBERT_Colab_Full.ipynb` (`nbformat.validate` pass).
4. Cập nhật [`experiments/experiment_log.md`](../experiments/experiment_log.md) (mã `EXP-106+`), [`docs/proposal_validation_report.md`](proposal_validation_report.md), và viết bản tổng kết sáng mai **`docs/overnight_kaggle_report.md`**.
5. Chạy kiểm tra cuối: `pytest` pass 100%, xác minh `docs/proposal_draft.md` **0 số liệu pilot/Kaggle rò rỉ** & `15/15` citations khớp `report/references.bib`, commit & push nhánh **`exp/kaggle-overnight`** *(không push đè lên `main`)*.
