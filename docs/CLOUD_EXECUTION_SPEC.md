# CLOUD_EXECUTION_SPEC.md — Đặc tả Thực thi Tự chủ 6 Giai đoạn (Benchmark-First Proposal Validation)

> Tài liệu chuẩn hóa để phiên **Antigravity Remote Agent (Cloud)** (hoặc chế độ `/goal` local) thực thi trọn gói **không dừng giữa chừng**, bền vững qua context compaction, và tuân thủ nghiêm ngặt chuẩn mực học thuật trong [`GEMINI.md`](../GEMINI.md).

---

## 1. Sứ mệnh & Hai Sản phẩm Bàn giao (Dual Deliverables)

Mục tiêu: Hoàn tất **kiểm chứng thực nghiệm trước ở hậu trường** cho một Proposal khóa luận chuẩn **Benchmark-First** (bám sát góp ý GVHD ngày `25/12/2026`, `DEC-003`), hạn sử dụng **trước Thứ 2, 28/12/2026**.

### Deliverables bắt buộc khi kết thúc:
1. **`docs/proposal_validation_report.md` (Báo cáo kiểm chứng nội bộ cho sinh viên):**
   - Bảng quét mở rộng Giai đoạn 1 (15–25 ứng viên 2024–2026, bảng chấm điểm Top 3–4 cụm, lý do chọn cụm thắng & lý do loại các cụm khác).
   - Kết quả **EDA định lượng** của cả 2 bộ dữ liệu công khai (quy mô, split, ngôn ngữ, phân phối nhãn, độ dài, trường hợp biên/nhiễu).
   - Bảng đối chiếu **Baselines tái hiện vs. số liệu công bố trong paper gốc** (nêu rõ khác biệt nếu dùng API/subset).
   - **Error Analysis** trên `dev_explore` kèm ví dụ mẫu sai cụ thể đã phân nhóm.
   - Bảng kết quả thực chạy **cả 3 phương án `Method A`, `Method B`, `Method C` (và tổ hợp nếu có)** trên `dev_explore`.
   - Bảng kết quả **xác nhận khách quan đúng 1 lần trên `dev_confirm`** của **CẢ 2 datasets** (kèm khoảng tin cậy & *paired bootstrap p-value*, `n=1000`) + **Mini-Ablation** chứng minh đóng góp từng thành phần.
   - Giải thích **first-principles** cơ chế toán học/thuật toán và các đoạn code lõi của phương án thắng để sinh viên làm chủ 100%.
   - Phân tích trung thực hạn chế (*Limitations*), rủi ro khi mở rộng lên tập `test` đầy đủ, và **5 câu hỏi phản biện dự kiến từ Cô Hậu + đáp án ngắn gọn**.
2. **`docs/proposal_draft.md` (Bản Đề cương Chi tiết gửi Cô Nguyễn Thị Hậu):**
   - Viết bằng tiếng Việt học thuật mạch lạc (giữ thuật ngữ tiếng Anh chuẩn), gọn và sắc nét:
     1. *Đặt vấn đề & Phạm vi thu gọn (1 bài toán chuẩn duy nhất)*
     2. *Tổng quan 2–4 bài báo lõi (Q1/Q2 hoặc A/A\*, 2024–2026) & Điểm yếu cụ thể của Baselines*
     3. *Hai bộ dữ liệu công khai, Metric chính thức & Giao thức so sánh công bằng*
     4. *Phương pháp đề xuất (trình bày dưới dạng giả thuyết khoa học & thiết kế cơ chế rõ ràng, kèm kế hoạch Ablation — và tùy chọn mục nhỏ "Kết quả khảo sát khả thi sơ bộ" trích từ `dev_confirm` trung thực)*
     5. *Lộ trình thực thi 14 tuần & Dự toán tài nguyên tới mốc Demo (~03–04/2027)*
3. **Đồng bộ Repo & Git Commit:**
   - Cập nhật [`experiments/experiment_log.md`](../experiments/experiment_log.md) (`EXP-001`..`EXP-00N`, **kể cả thí nghiệm không đạt kỳ vọng**).
   - Lưu đầy đủ config `.yaml` trong `experiments/configs/`, code chuẩn hóa/eval bất biến trong `src/evaluation/`, code 3 phương án cắm–rút trong `src/methods/`.
   - Cập nhật khóa trích dẫn xác thực vào [`report/references.bib`](../report/references.bib) (mọi `[@key]` trong 2 file báo cáo phải khớp 1-1).
   - Commit sạch toàn bộ code, config, báo cáo và file metric nhỏ (tuyệt đối **không** commit `.env`, API cache hay file data lớn).

---

## 2. Kiến trúc Môi trường Cloud, Tài nguyên & 5 Chốt chặn An toàn

### 2.1. Kiểm tra Phần cứng & Khóa API (Fail-Fast ở Giai đoạn 0)
- **Phát hiện phần cứng động:** Chạy kiểm tra CPU/RAM/Disk/`nvidia-smi`. Nếu container Cloud **không có GPU** (mặc định của Remote Agent), **tuyệt đối không** huấn luyện PyTorch nặng nhiều giờ trên CPU.
- **Đọc secrets chỉ từ biến môi trường** (xem [`.env.example`](../.env.example)): `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY`/`KAGGLE_API_TOKEN`.
  - Ở Giai đoạn 0, chạy 1 ping test tối thiểu (~5 token) tới từng LLM API có biến môi trường để xác nhận key thật hợp lệ. **Không in giá trị key ra log hay commit.**
  - Nếu **không có bất kỳ LLM API key hợp lệ nào**, báo rõ lỗi cấu hình và dừng ở hết Giai đoạn 1 (đã hoàn tất quét rộng & chọn cụm dataset) thay vì treo hoặc bịa số liệu.
- **Tận dụng GPU Kaggle nếu được cấu hình:** Nếu có `KAGGLE_USERNAME`+`KAGGLE_KEY` hoặc `KAGGLE_API_TOKEN` và thực sự cần chạy model >1B tham số / LoRA / batch embedding lớn, đẩy script qua `kaggle kernels push` → poll `status` → kéo kết quả `output`.
- **Chiến thuật Backbone công bằng:** Mọi baseline và phương án đề xuất phải chạy trên **CÙNG 1 backbone** (ưu tiên `Qwen/Qwen2.5-7B-Instruct` hoặc `meta-llama/Llama-3.1-8B-Instruct` qua OpenRouter nếu khả dụng để khớp chuẩn bài báo gốc; hoặc `gemini-2.5-flash` qua Gemini API nếu chỉ có key Gemini — ghi rõ phiên bản model + ngày chạy).

### 2.2. Năm Chốt chặn An toàn (Bắt buộc)
1. **Shared Deterministic Disk Cache (`experiments/cache/`):** Băm SHA-256 theo `(provider, model, temperature, seed, messages)`. Mọi nhánh `Method A/B/C` và `Baseline` dùng chung 1 cache — **0 gọi trùng lặp API**.
2. **Global Concurrency & Retry:** Giới hạn `max_concurrency=4..6` kèm *exponential backoff* cho lỗi `HTTP 429` / `5xx`. Pre-compute và cache các đặc trưng/vector dùng chung 1 lần duy nhất (đặc biệt khi GPU giới hạn VRAM hoặc chạy CPU).
3. **Đóng băng `src/evaluation/`:** Hàm tải split và hàm tính metric chính thức được khóa cứng sau Giai đoạn 3. Mọi phương án A/B/C chỉ là các module độc lập `src/methods/method_{a,b,c}.py` + `experiments/configs/method_{a,b,c}.yaml`.
4. **Chống Overfitting Đa Giả thuyết (`dev_explore` vs. `dev_confirm` vs. Frozen `test`):**
   - `official_test` (nếu có): **Đóng băng 100%**, không đọc, không thống kê lỗi, không chạy trong toàn bộ đợt kiểm chứng Proposal này.
   - `dev_explore` (~150 mẫu phân tầng, `seed=42`): Dùng để EDA lỗi, thiết kế và sàng lọc `Method A`, `Method B`, `Method C` + kiểm tra ghép bổ trợ.
   - `dev_confirm` (~200–300 mẫu phân tầng **tách rời hoàn toàn** khỏi `dev_explore`, `seed=42`): **Không soi lỗi trong lúc thiết kế**; chỉ chạy **đúng 1 lần** cho Baseline + phương án vô địch + Mini-Ablation trên **cả 2 datasets** kèm *paired bootstrap test* (`n=1000`).
5. **Cắt tỉa sớm (*Early Pruning*):** Sàng lọc `A/B/C` trước trên mini-slice phân tầng (~60–80 mẫu của `dev_explore`); nhánh kém hoặc hỏng cơ chế bị cắt ngay để tiết kiệm API/quota/thời gian, dồn lực cho nhánh mạnh nhất.

---

## 3. Quy trình 6 Giai đoạn Liên hoàn

### Giai đoạn 0 · Pre-flight Check
- Xác nhận phiên bản Python/`uv`, dung lượng đĩa trống, CPU/GPU, và ping test các biến môi trường API (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`, `KAGGLE_*`).
- Khởi tạo/đồng bộ `pyproject.toml` hoặc dùng `uv run` với môi trường `.venv` sạch.

### Giai đoạn 1 · Quét Rộng 3 Phễu (2024–2026) & Khóa 1 Cụm Thắng Cuộc
> **Không giới hạn trong các bài cũ.** Xem các bài đã khảo sát trong [`docs/bao_cao_khao_sat_tong_hop.md`](bao_cao_khao_sat_tong_hop.md) chỉ là nhóm hạt giống sàn (*seed candidates*).

- **Phễu 1 — Broad Discovery (15–25 ứng viên):** Tra cứu trực tiếp OpenAlex (kèm *forward/backward citation graph*), ACL Anthology, arXiv, HuggingFace Datasets, và GitHub trên 3 nhánh gần đề tài gốc (ưu tiên **đa ngôn ngữ**):
  1. *Multilingual Faithfulness / Hallucination / Attribution Verification* (hạt giống: `MEMERAG`, `mFACE`, `STEMF`, `MiniCheck`...)
  2. *Cross-lingual / Multilingual RAG & Language-Bias Reranking* (hạt giống: `BordIRLines`, `XRAG`, `MLQA`, `CrossRAG`, `LAURA`...)
  3. *Knowledge Conflict & Context-Faithfulness trong RAG* (ưu tiên tìm bản **đa ngôn ngữ** mới 2024–2026 nếu có; hạt giống: `FaithEval`, `RAMDocs`, `WikiContradict`, `FaithfulRAG`, `MADAM-RAG`...)
- **Phễu 2 — Hard Feasibility Filter:** Loại thẳng nếu dataset bị khóa/gated không có quyền, bắt tự dựng index >10 GB (full Wikipedia dump), không có repo code/metric rõ ràng, baseline đòi cụm multi-GPU, hoặc điểm baseline đã bão hòa (khó vượt).
- **Phễu 3 — Chấm điểm Rubric 6 Tiêu chí & Smoke-test Tải Thật (Top 3–4 cụm):**
  1. Uy tín nguồn công bố (Q1/Q2, A/A\*, 2024–2026) — trọng số 15%
  2. Mức độ đa ngôn ngữ — trọng số 20%
  3. Độ sạch & tốc độ tải/chạy của **2 datasets đóng gói sẵn** — trọng số 25%
  4. Độ hoàn chỉnh của repo code baseline tái hiện — trọng số 15%
  5. Dư địa cải thiện (*headroom*) & độ rõ failure mode — trọng số 15%
  6. Khớp tài nguyên Cloud/API (và RTX 5060 sau này) — trọng số 10%
  - Tải thử 5 mẫu thật của Top cụm trước khi khóa **1 cụm thắng cuộc (đúng 2 public datasets + 2–3 baselines)**. Lưu trọn bảng điểm & lý do loại vào `docs/proposal_validation_report.md`.

### Giai đoạn 2 · Tải Dữ liệu, Anti-Leakage Split & EDA
- Tải nguyên bản 2 datasets vào `data/raw/` (bất biến).
- Viết script tái chạy được `src/prepare_data.py` chuẩn hóa schema về JSONL thống nhất tại `data/processed/`.
- Khóa tuyệt đối `official_test`; tạo split phân tầng cân bằng theo ngôn ngữ và nhãn (`seed=42`):
  - `data/eval/<ds>_dev_explore.jsonl` (~150 mẫu/dataset)
  - `data/eval/<ds>_dev_confirm.jsonl` (~200–300 mẫu/dataset, hoặc toàn bộ phần dev còn lại nếu dataset nhỏ)
  - Lưu manifest ID/hash tại `data/eval/split_manifest.json` để chống rò rỉ tuyệt đối.
- Chạy script EDA và lưu bảng thống kê (số mẫu, ngôn ngữ, nhãn, độ dài, outliers/duplicates).

### Giai đoạn 3 · Unified Evaluation Harness & Tái hiện Baselines (`EXP-001`, `EXP-002`)
- Xây `src/evaluation/metrics.py` (cài đúng metric chính thức của 2 datasets + `paired_bootstrap_pvalue` `n=1000`, `seed=42`) và `src/evaluation/runner.py` (tích hợp disk cache + retry + đo token/latency). **Đóng băng `src/evaluation/`.**
- Cài 2–3 Baselines chuẩn (ví dụ: *Simple Zero-shot / Naive baseline*, *Official Strong Baseline #1*, *Official Strong Baseline #2*) chạy trên cùng backbone.
- Chạy và cache kết quả trên `dev_explore` và `dev_confirm` (ghi log `EXP-001`, `EXP-002`). **Không đọc lỗi từng mẫu của `dev_confirm` ở bước này.**

### Giai đoạn 4 · Error Analysis trên `dev_explore` → Thiết kế 3 Phương án A, B, C
- Viết script phân tích lỗi định lượng trên **`dev_explore` duy nhất**: gom lỗi theo ngôn ngữ, loại nhãn, độ dài ngữ cảnh, độ lệch xác suất/điểm số, độ nhầm lẫn cụ thể; trích 5–10 ca lỗi điển hình.
- Thiết kế **3 phương án cải tiến khác hẳn cơ chế** (không phải 3 bản tinh chỉnh prompt gần giống nhau):
  - `Method A`: nhắm trực tiếp failure mode #1 (ví dụ: tầng biểu diễn / cân bằng ngôn ngữ / cấu trúc đầu vào).
  - `Method B`: nhắm failure mode #2 (ví dụ: phân rã có cấu trúc / căn chỉnh bằng chứng / tương phản hai chiều).
  - `Method C`: nhắm failure mode #3 (ví dụ: hiệu chuẩn ngưỡng / xác minh đa góc nhìn / tự nhất quán có trọng số).
- Cài đặt sạch dưới dạng `src/methods/method_{a,b,c}.py` + `experiments/configs/method_{a,b,c}.yaml` kèm unit test nhẹ xác nhận đầu vào/đầu ra đúng schema.

### Giai đoạn 5 · Early Pruning → Synergy → One-Shot `dev_confirm` & Mini-Ablation
- **Vòng loại nhanh:** Chạy `A`, `B`, `C` trên mini-slice phân tầng (~60–80 mẫu) của `dev_explore` → loại ngay phương án kém/hỏng.
- **Vòng chọn lọc:** Chạy các phương án tiềm năng trên **full `dev_explore`** của cả 2 datasets; nếu 2 hướng trực giao cùng tăng điểm rõ rệt, thử thêm 1 tổ hợp gọn (`A+B` hoặc `B+C`) và ghi log `EXP-003..EXP-00N`.
- **Vòng xác nhận khách quan (ĐÚNG 1 LẦN):** Chạy **duy nhất phương án thắng cuộc** trên **`dev_confirm` của CẢ 2 datasets**, so sánh paired bootstrap với Baselines đã cache.
- **Mini-Ablation:** Tắt từng thành phần cốt lõi của phương án thắng trên `dev_confirm` (hoặc `dev_explore` nếu giới hạn API, ghi rõ tập chạy) để chứng minh nguồn gốc của mức tăng điểm.
- **Nguyên tắc trung thực:** Nếu phương án thắng **không** vượt baseline có ý nghĩa thống kê trên `dev_confirm` ở 1 hoặc cả 2 dataset, **báo cáo nguyên trạng** (Zero Fabrication) và phân tích rõ nguyên nhân để sinh viên mang số liệu thật trao đổi với Cô.

### Giai đoạn 6 · Hoàn thiện Báo cáo Kép, Xác minh & Commit
- Sinh `docs/proposal_validation_report.md` và `docs/proposal_draft.md` đầy đủ theo Mục 1.
- Đồng bộ `experiments/experiment_log.md`, `report/references.bib` (verify mọi `[@key]` và không bịa DOI/arXiv/tác giả), `docs/roadmap.md`, `docs/supervisor_notes.md`.
- Kiểm tra không còn secret lộ trong staged files (`git diff --cached` + kiểm tra `.env` bị ignore), kiểm tra không có file >50MB, và commit sạch lên nhánh `main` (push lên remote nếu quyền GitHub của phiên Cloud cho phép).

---

## 4. Ràng buộc Trung thực & Định dạng Báo cáo
- **Zero Fabrication:** Mọi con số trong bảng phải trích trực tiếp từ file kết quả JSON/CSV trong `experiments/results/` hoặc nguồn học thuật đã xác thực.
- **Không dùng ngôn ngữ phóng đại:** Phân biệt rõ *kết quả thực nghiệm sơ bộ trên `dev_confirm`* với *giả thuyết sẽ kiểm chứng đầy đủ trên `official_test` trong giai đoạn làm khóa luận chính thức*.
- Báo cáo rõ tổng số API calls, ước tính chi phí USD (nếu tính được) và tổng thời gian chạy thực tế ở cuối `docs/proposal_validation_report.md`.
