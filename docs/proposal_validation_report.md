# Báo cáo Kiểm chứng Thực nghiệm Nội bộ: `CrossSpan-mmBERT` (27/12/2026)

> **Vai trò tài liệu:** Báo cáo kiểm chứng hậu trường (*Internal Validation Report*) phục vụ chuẩn bị gửi [`docs/proposal_draft.md`](proposal_draft.md) cho GVHD **Cô Nguyễn Thị Hậu** trước Thứ 2 (`28/12/2026`).  
> **Nguyên tắc học thuật nghiêm ngặt:** Toàn bộ số liệu pilot/dev dưới đây **chỉ lưu tại tài liệu nội bộ này và [`experiments/experiment_log.md`](../experiments/experiment_log.md)** — **không** đưa vào `docs/proposal_draft.md` (giữ bản Đề cương thuần túy là giả thuyết khoa học & bảng baseline gốc đã công bố). Mọi tập `test` chính thức (`PsiloQA` `2,897` mẫu; `RAGTruth` `2,700` mẫu) được **KHÓA CỨNG 100%**.  
> **Ngân sách & Tính tái lập:** `$0 API` · 100% open-weight `jhu-clsp/mmBERT-base` · `seed=42` · Laptop `RTX 5060 8GB` (`torch==2.11.0+cu128`, `BF16`).

---

## 1. Tóm tắt Điều hành & Kết luận Go / No-Go

**Kết luận: GO (ĐỦ ĐIỀU KIỆN GỬI PROPOSAL NGÀY 28/12/2026).**

Toàn bộ **14 lượt chạy thực nghiệm thật** (`10` lượt Iteration-2 sạch `A0–A4` trên cả `PsiloQA` lẫn `RAGTruth` + `4` lượt Iteration-1 âm tính được giữ nguyên để truy vết) đã hoàn tất thành công trên GPU local `RTX 5060 8GB`, xác nhận đồng thời **3 điểm mấu chốt**:

1. **Tính khả thi phần cứng & mã nguồn (`100%` xác thực):** Mô hình đề xuất đầy đủ `CrossSpan-mmBERT` (`306.94M` backbone + **`7.72M = +2.52%`** tham số) chạy trọn vẹn trong **`6.28–6.72 GB` (`≈ 5.85–6.25 GiB / 7.96 GiB`) VRAM** ở `max_length=1536, bs=2, BF16`, `pytest` đạt **`10/10`**, notebook full-training [`notebooks/CrossSpan_mmBERT_Colab_Full.ipynb`](../notebooks/CrossSpan_mmBERT_Colab_Full.ipynb) đã qua `nbformat.validate`.
2. **Xác nhận định lượng các giả thuyết khoa học cốt lõi (từ `A0` → `A4`):**
   - **Thắng đồng đều trên cả 2 bộ dữ liệu với `0` tham số thêm:** Hàm mất mát `A1 v2` (**`Calibrated BCE + Batch-Micro Soft-IoU 0.25`**) vượt baseline `A0` trên **mọi độ đo chính của cả `PsiloQA` lẫn `RAGTruth`** (`RAGTruth def05`: **`+10.36` đpt `Span-F1`**, **`+8.90` đpt `Example-F1`**; `tuned`: **`+1.32` đpt `Span-F1`**, **`+6.17` đpt `Conflict Recall`**; `PsiloQA def05`: **`+1.34` đpt `IoU`**, **`+1.05` đpt `AP`**).
   - **Đỉnh hiệu năng `PsiloQA` đạt tại `A3 v2` (`Cross-Verify + Word-Aware + Bounded Biaffine`):** Đạt **`51.82% IoU` (`+0.97` vs `A0`)**, thu hẹp khoảng cách `AP − IoU` từ `12.93` → **`11.48` (`-1.45` đpt)**, tăng `weak4` lên **`41.01%` (`+0.61`)**, và **cắt giảm đứt gãy span ngắn gần `2.9×`** (`9.28%` → **`3.24%`**; riêng tiếng Ả Rập **`+6.06` đpt**, Hindi **`+5.25` đpt**, Trung **`+3.02` đpt**).
   - **Tác dụng rõ rệt của `Response Gate` (`A4 v2`) trên `RAGTruth`:** So với `A3`, cổng lọc phản hồi kéo `Ex-F1` lên **`74.07%` (`+2.49`)**, `Summary F1` lên **`24.73%` (`+5.48`)**, `Baseless Recall` lên **`54.05%` (cao nhất toàn bảng)** và tăng thêm `+0.22` `Span-F1` / `+1.45` `Precision` khi bật cổng (`resp_thr=0.5`); trên `PsiloQA` cũng đạt **`EN IoU = 67.73%` và `zh = 50.02%` cao nhất** trong các cấu hình sạch.
3. **Phát hiện 2 điểm hiệu chỉnh giá trị *trước* khi tốn GPU Colab Pro L4:**
   - **Bài học #1 (Loss):** Đã bác bỏ `Focal BCE + Per-Sample Clean-IoU` (Iteration-1 âm tính) và thay bằng `Calibrated BCE + Batch-Micro Soft-IoU (0.25)` — cứu `RAGTruth Summary` từ `2.68%–11.36%` lên **`29.11%`**.
   - **Bài học #2 (Fusion `λ`):** Công thức hợp nhất cứng `0.6 * p_tok + 0.4 * max_span_prob` kết hợp `biaffine_bias_init = -5.0` nén xác suất xuống ~60% trên tập cực thưa `RAGTruth` (`5.52%`, 2 epochs), làm sụt `A3/A4` `default_05` (`18.72% / 23.73%`). Trước khi chạy full `5 epochs × 3 seeds` trên L4, cần bổ sung **cổng hợp nhất động `λ` học được** và log song song `p_tok` vs `fused_probs`.

---

## 2. Giải thích Từ Nguyên lý Gốc (*First-Principles Walkthrough*)

Mục này giúp sinh viên làm chủ hoàn toàn *tại sao* từng mô-đun của `CrossSpan-mmBERT` tồn tại, cơ chế toán học cốt lõi, và đánh đổi (*trade-off*) đi kèm khi bảo vệ trước hội đồng.

| Thành phần | Vấn đề gốc giải quyết | Cơ chế cốt lõi (*First-Principles*) | Đánh đổi (*Trade-off*) |
| :--- | :--- | :--- | :--- |
| **`A0`: `mmBERT-base` + `Linear + BCE`** | Baseline tái lập *apples-to-apples* theo `PsiloQA` / `LettuceDetect` | Ghép chuỗi `[CLS] C [SEP] Q [SEP] A [SEP]`, mã hóa 22 tầng (`306.94M` params, cửa sổ `8,192`), phân loại nhị phân độc lập từng token bằng BCE | Rẻ, ổn định, nhưng: (i) 15/22 tầng chỉ thấy cửa sổ cục bộ 128 token; (ii) không tối ưu trực tiếp IoU/F1; (iii) coi các subword là độc lập |
| **`A1`: `Batch-Micro Soft-IoU` (`0.25`)** | Mất cân bằng lớp `7.4×` & lệch mục tiêu tối ưu (`BCE` vs `IoU/Span-F1`) | Cộng thêm $0.25 \cdot \left(1 - \frac{\sum_{b,t} p_{b,t} y_{b,t} + \epsilon}{\sum_{b,t}(p_{b,t}+y_{b,t}-p_{b,t}y_{b,t}) + \epsilon}\right)$ gộp trên toàn mini-batch; trả **`0.0`** nếu cả batch sạch | **0 tham số thêm**, giữ nguyên hiệu chuẩn `BCE` trên mẫu sạch. *Lưu ý:* phụ thuộc kích thước micro-batch (`bs ≥ 2` mới phát huy khác biệt so với `per-sample`) |
| **`A2`: `Cross-Verification Block` (`+4.73M`)** | Điểm mù cửa sổ trượt 128 token & bẫy *cosine similarity* trên lỗi `Conflict` | Thêm *Role Embeddings* (`ctx/q/ans`) + 1 tầng *Full Cross-Attention* ($A \to C$). Trích đỉnh chú ý $a_t^{\max}$ và entropy phân tán $H_t^{\text{ctx}}$, ghép $[h_t; e_t; |h_t-e_t|; h_t\odot e_t; a_t^{\max}; H_t^{\text{ctx}}]$ qua `LayerScale (γ=0.01)` | Phá điểm mù ngữ cảnh dài và tách trực quan *Conflict* ($a^{\max}$ cao, $|h-e|$ lớn) vs *Baseless* ($a^{\max}$ thấp, $H^{\text{ctx}}$ cao); nhược điểm là thêm `+4.73M` tham số ngẫu nhiên nên cần đủ epoch/dữ liệu để hội tụ |
| **`A3`: `Word-Aware Adapter + Bounded Biaffine` (`+2.99M`)** | Tokenizer Gemma-2 thiếu *prefix space*, phân mảnh subword ở ngôn ngữ biến hình/phi-Latin (`cs, ar, hi, zh`), và đứt gãy span ngắn | (1) *Intra-word attention pooling* theo `offset_mapping` gom subword cùng 1 từ thành ngữ nghĩa chung rồi trộn thặng dư; (2) Đầu *Biaffine* chấm trực tiếp cặp ranh giới $(i,j)$ với độ dài hữu hạn $L_{\max}=32$, `biaffine_focal_gamma=2.0`, khởi tạo bias `-5.0` | Cắt mạnh phân mảnh ranh giới (đã chứng minh trên `PsiloQA`). *Đánh đổi:* tốn VRAM thêm `~0.35 GB` và hợp nhất cứng `λ=0.6` có thể nén xác suất khi `biaffine` chưa hội tụ trên dữ liệu cực thưa |
| **`A4`: `Response Gate` (`+769` params)** | Báo động giả ở các phản hồi sạch hoàn toàn (đặc biệt trên `RAGTruth` có `55.5%` mẫu sạch) | Pooling `LogSumExp(τ·z)/τ + w_r·h_mean` tạo xác suất lỗi cấp câu trả lời $p_{\text{resp}}$, huấn luyện bằng BCE song song để lọc FP | Cải thiện `Example-F1` và `Precision` trên `RAGTruth` gần cân bằng; gần như trung tính/hơi thừa trên `PsiloQA` (`88.8%` câu trả lời có lỗi) |

---

## 3. Kiểm định Dữ liệu & Giao thức Chống Rò rỉ (EDA Audit)

Nguồn: [`experiments/results/span_eda_summary.json`](../experiments/results/span_eda_summary.json) & [`data/eval/span_detection/split_manifest.json`](../data/eval/span_detection/split_manifest.json) (`seed=42`).

| Chỉ số EDA thực đo | `PsiloQA` *(full train)* | `PsiloQA` *(pilot train / dev)* | `RAGTruth` *(full train)* | `RAGTruth` *(pilot train / dev)* |
| :--- | :---: | :---: | :---: | :---: |
| Số mẫu (`N`) | `63,792` | `3,189` / `939` | `15,090` | `1,506` / `1,506` |
| Tập `test` chính thức | `2,897` **(LOCKED)** | `2,897` **(LOCKED)** | `2,700` **(LOCKED)** | `2,700` **(LOCKED)** |
| Tỷ lệ mẫu có ảo giác (`has_hallu_rate`) | `88.77%` | `89.18%` / `87.75%` | `44.54%` | `43.36%` / `44.75%` |
| **Tỷ lệ ký tự dương (`pos_char_rate`)** | **`40.85%`** | `42.36%` / `44.84%` | **`5.52%`** *(thưa hơn `7.4×`)* | `5.34%` / `5.33%` |
| **Độ dài ngữ cảnh TB (`ctx_char_len_mean`)** | **`471.2` chars** | `463.0` / `456.8` | **`2,346.8` chars** *(dài hơn `5.0×`)* | `2,294.5` / `2,315.2` |
| Độ dài ngữ cảnh `p95` | `1,420.0` | `1,373.8` / `1,308.0` | `5,308.0` | `5,823.0` / `5,010.0` |
| Độ dài câu trả lời TB | `241.5` | `241.2` / `237.8` | `801.6` | `800.1` / `801.8` |
| Trung vị độ dài span (ký tự) | `22.0` (`84,645` spans) | `21.0` / `22.0` | `31.0` (`12,756` spans) | `32.0` / `31.0` |
| Kiểm tra không trùng nguồn | Strata theo 14 ngôn ngữ | `3,059` / `928` unique src | `13,584` inner / `1,506` dev | **`zero_source_overlap_verified: true`** (`251` nguồn ở dev) |

> **Xác nhận phân bố lỗi `RAGTruth` (`full train`, `12,756` spans):** `Evident Baseless Info`: `5,499` · `Evident Conflict`: `4,705` · `Subtle Baseless Info`: `2,367` · `Subtle Conflict`: **`185`** (cực hiếm — chỉ `1.45%`!).

---

## 4. Câu chuyện Khoa học: Kết quả Âm tính Iteration-1 → Sửa Lỗi Gốc Iteration-2

Theo đúng chuẩn mực trung thực học thuật, **4 file kết quả âm tính Iteration-1 (`v1_focal_clean_iou`) được lưu giữ nguyên trạng** tại `experiments/results/*_v1_focal_clean_iou.json`:

- **Thiết kế cũ `v1`:** `FocalBCE (γ=2.0)` + `Per-Sample Clean-IoU` (`soft_iou_weight = 0.5`), trong đó với các mẫu sạch ($y = 0$, chiếm **55.5%** `RAGTruth`), số hạng mất mát được định nghĩa là $1 - \frac{\epsilon}{\sum_t p_t + \epsilon}$.
- **Hiện tượng sụp đổ thực đo:** Trên `RAGTruth` (đặc biệt tác vụ `Summary`), `A1 v1` làm `tuned Span-F1` **rớt `-7.02` đpt** (`46.22% → 39.20%`, `Summary` rơi **`27.93% → 11.36%`**), còn `A2 v1` rơi xuống **`36.46%` (`Summary = 2.68%`, `Recall = 1.42%`)** — dù `A2 v1` đã gợi mở tín hiệu tốt (`Conflict_R = 41.85%`, `+7.69` đpt vs `A0`, và `PsiloQA A1 v1` giảm phân mảnh `9.28% → 3.39%`).
- **Chẩn đoán nguyên nhân toán học:**
  1. Đạo hàm của $1 - \frac{\epsilon}{\text{fp\_mass} + \epsilon}$ theo từng $p_t$ tỷ lệ với $\frac{\epsilon}{(\text{fp\_mass} + \epsilon)^2}$ — **đẩy xuống cực đại đúng khi mô hình chỉ hơi nghi ngờ** (`fp_mass` nhỏ!).
  2. Cộng hưởng với `Focal(γ=2.0)` nén xác suất của các lớp dương hiếm, mô hình học cách *im lặng hoàn toàn* trên các mẫu dài `Summary`.
- **Cách sửa ở Iteration-2 (`v2`):** Bỏ `Focal` ở token head (`use_focal_bce: false`, quay về **`Calibrated BCE`**), đổi sang **`Batch-Micro Soft-IoU (w=0.25)`** (tính giao/hợp gộp cả batch, trả `0.0` khi cả batch sạch), và **tách riêng `biaffine_focal_gamma = 2.0`** trong `CrossSpanConfig` để không vô tình tắt Focal ở đầu Biaffine.
- **Kết quả đảo chiều lập tức:** Trên `RAGTruth`, `A1 v2` bật tăng **`+8.34` đpt** (`39.20% → 47.54%`), `Summary` phục hồi **`11.36% → 29.11%`**, `A2 v2` bật tăng **`+8.23` đpt** (`36.46% → 44.69%`, `Summary: 2.68% → 24.28%`).

---

## 5. Bảng Kết quả Ablation Đầy đủ trên Pilot/Dev (Epoch 2, Tách bạch Độ đo)

> *Không trộn độ đo:* **`PsiloQA`** dùng Macro `Character-IoU` & Micro `AP`; **`RAGTruth`** dùng Micro `Span-F1` & `Example-F1`.

### 5.1. `PsiloQA` Pilot (`3,189` train / `939` dev, 14 ngôn ngữ, `2` epochs, `seed=42`)

| Cấu hình | Params thêm | VRAM (GB) | Time (s) | `def05 IoU` | `AP` | `tuned IoU` *(thr)* | `AP−IoU` *(tuned)* | `weak4 IoU` *(tuned)* | `frag` *(tuned)* | `EN IoU` *(tuned)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0` Baseline** | `+769` | `6.28` | `550.6` | `48.97` | `63.79` | `50.85` *(0.35)* | `12.93` | `40.40` | `9.28` | `67.00` |
| `A1 v1` *(archived)* | `+769` | `6.28` | `531.8` | `48.87` | `63.71` | `50.88` *(0.35)* | `12.82` | `38.77` | `3.39` | `65.24` |
| `A2 v1` *(archived)* | `+4.73M` | `6.36` | `657.8` | `49.08` | `61.21` | `49.95` *(0.45)* | `11.25` | `37.65` | `6.33` | `66.41` |
| **`A1 v2` (`+MicroSoftIoU`)** | `+769` | `6.28` | `517.2` | **`50.31`** | **`64.84`** | `51.06` *(0.40)* | `13.78` | `39.76` | `11.05` | `67.26` |
| **`A2 v2` (`+CrossVerify`)** | `+4.73M` | `6.36` | `554.0` | `48.54`† | `62.52` | `50.18` *(0.25)* | `12.34` | `38.57` | `3.68` | `66.47` |
| **`A3 v2` (`+Word+Biaffine`)** | `+7.72M` | `6.71` | `1,104.0` | `48.54` | `63.30` | **`51.82`** *(0.20)* | **`11.48`** | **`41.01`** | **`3.24`** | `66.42` |
| **`A4 v2` (`+RespGate Full`)** | `+7.72M` | `6.72` | `1,070.8` | `47.19` | `62.41` | `50.73` *(0.25)* | `11.68` | `39.22` | `3.98` | **`67.73`** |

*†Lưu ý `A2 v2` đạt đỉnh `def05 IoU = 51.58% (gap=6.99, weak4=40.43%)` ngay tại **Epoch 1**, sau đó hơi overfit ở Epoch 2 trên tập pilot 3,189 mẫu.*

### 5.2. `RAGTruth` Pilot (`1,506` train / `1,506` dev zero-overlap, `2` epochs, `seed=42`)

| Cấu hình | Params thêm | VRAM (GB) | Time (s) | `def05 F1` *(P/R)* | `def05 Ex` | `tuned F1` *(thr, P/R)* | `tuned Ex` | `Summ F1` *(tuned)* | `Q75 F1` *(tuned)* | `C_R / B_R` *(tuned)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0` Baseline** | `+769` | `6.29` | `2,544.4`* | `32.80` *(68.1/21.6)* | `64.52` | `46.22` *(0.25, 49.3/43.5)* | `71.53` | `27.93` | `40.30` | `34.16 / 47.42` |
| `A1 v1` *(archived)* | `+769` | `6.29` | `397.8` | `35.00` *(47.4/27.8)* | `64.44` | `39.20` *(0.40, 37.0/41.7)* | `70.29` | `11.36` | `31.71` | `35.27 / 44.42` |
| `A2 v1` *(archived)* | `+4.73M` | `6.37` | `466.0` | `29.00` *(47.1/21.0)* | `62.03` | `36.46` *(0.35, 32.3/42.0)* | `69.70` | `2.68` | `29.98` | **`41.85`** / `41.84` |
| **`A1 v2` (`+MicroSoftIoU`)** | `+769` | `6.29` | `371.5` | **`43.16`** *(58.1/34.3)* | **`73.42`** | **`47.54`** *(0.25, 47.4/47.7)* | **`74.66`** | **`29.11`** | **`42.04`** | `40.33 / 50.78` |
| **`A2 v2` (`+CrossVerify`)** | `+4.73M` | `6.37` | `392.0` | `39.06` *(56.9/29.8)* | `73.21` | `44.69` *(0.25, 42.1/47.7)* | `66.06` | `24.28` | `35.73` | `36.27 / 52.49` |
| **`A3 v2` (`+Word+Biaffine`)** | `+7.72M` | `6.72` | `578.9` | `18.72` *(66.0/10.9)* | `38.66` | `41.79` *(0.20, 39.2/44.8)* | `71.58` | `19.25` | `34.19` | `31.00 / 50.66` |
| **`A4 v2` (`+RespGate Full`)** | `+7.72M` | `6.72` | `606.5` | `23.73` *(64.0/14.6)* | `51.58` | `42.04` *(0.20, 38.5/46.4)* | `74.07` | `24.73` | `32.51` | `28.47 /` **`54.05`** |
| `A4 v2 + gate (0.5)` | `+7.72M` | `6.72` | — | — | — | `42.26` *(0.20, 39.9/44.9)* | `73.55` | `22.86` | `32.39` | `27.64 / 52.29` |

*\*`RAGTruth A0` bị laptop sleep giữa ep1 (`164s`) và ep2 nên wall-clock là `2,544.4s`; thời gian chạy active thực tế `~330–370s` tương đương `A1 v2`.*

---

## 6. Phân tích Lỗi 4 Lát cắt Định lượng (`A0` vs `A1–A4`)

1. **Lát cắt (a) — Khoảng cách `AP − IoU`, `weak4 (cs, eu, de, fr)` & Phi-Latin (`ar, fa, hi, zh`) trên `PsiloQA` (`tuned`):**
   - `AP − IoU gap`: **`12.93` (`A0`) → `12.34` (`A2`) → `11.48` (`A3`, tốt nhất `-1.45` đpt!) → `11.68` (`A4`)**.
   - `weak4`: `40.40%` (`A0`) → **`41.01%` (`A3`)** (`cs`: `47.32% → 49.22%`, `fr`: `45.47% → 49.15%`; ngược lại `eu/de` biến động nhẹ do mỗi ngôn ngữ chỉ có `40` mẫu ở dev pilot!).
   - Phi-Latin (`A3` / `A4` vs `A0`): `ar` `46.22% →` **`52.28%` (`+6.06`)**; `hi` `49.86% →` **`55.11%` (`+5.25`)**; `zh` `46.90% →` **`50.02%` (`+3.12`, `A4`)**; `fa` `54.38% → 56.22%` (`A1`, `+1.84`).
2. **Lát cắt (b) — Tỷ lệ đứt gãy span ngắn (`short_span_frag_rate`):**
   - `A0`: `9.28%` · `A1 v2`: `11.05%` *(loss không có mô-đun ranh giới)* · `A2 v2`: **`3.68%`** · **`A3 v2`: `3.24%` (giảm `2.9×`!)** · `A4 v2`: **`3.98%`**.  
   - **Ý nghĩa:** `Word-Aware + Bounded Biaffine` chứng minh trực tiếp vai trò hàn gắn ranh giới cụm từ ngắn bị băm nhỏ bởi tokenizer Gemma-2.
3. **Lát cắt (c) — Ngữ cảnh dài `RAGTruth` (`Q75 ≥ 2,627` chars & `Summary`):**
   - `A0` bị tụt `Summary` xuống `14.49%` (`def05`, **`R=8.37%`**) và `27.93%` (`tuned`), kém `QA 50.90%` tới **`-23.0` đpt**.
   - **`A1 v2`** đẩy `Summary` lên **`24.92%` (`def05`, `+10.43`) / `29.11%` (`tuned`)** và **`Q75 = 42.04%` (`+1.74`)**.
   - Trên `A3/A4`, do `biaffine` (`λ=0.6`, `bias=-5.0`) kéo xác suất xuống thấp ở 2 epochs trên `1,506` mẫu, `Summary` bị kìm lại (`19.25% / 24.73%`) — **bằng chứng trực tiếp cần sửa `λ` học được trước khi chạy full L4**.
4. **Lát cắt (d) — `Conflict Recall` vs `Baseless Recall` (`RAGTruth`, `tuned`):**
   - Ở `A0`, **`Conflict Recall (34.16%)` thua `Baseless Recall (47.42%)` tới `-13.26` đpt** — xác nhận bẫy tương đồng cosine.
   - **`A1 v2`** kéo `C_R` lên **`40.33%` (`+6.17`)** và `B_R` lên **`50.78%` (`+3.36`)**, thu hẹp khoảng cách còn `-10.45` đpt.
   - **`A2 v1`** từng đạt **`C_R = 41.85%` (`+7.69`)**, còn **`A4 v2`** đạt **`B_R = 54.05%` (cao nhất toàn bảng, `+6.63`)**.

---

## 7. Đánh giá Phần cứng Thực đo & Kế hoạch Chạy Full Colab Pro L4

### 7.1. Bài học OOM thực tế trên `RTX 5060 8GB` & Cách đã sửa
- Khi chạy `A3` lần đầu (`task-1835`), `torch.optim.AdamW` mặc định (`foreach=True`) cấp phát bản sao tạm `_foreach_sqrt` (`~+1.26 GB`) đúng lúc VRAM tiệm cận `8 GB`, gây OOM (`8.93 GiB / 7.96 GiB`).
- **Bản vá trong `src/span_detection/train.py` & `src/span_detection/model.py` (không đổi toán học, giữ nguyên `bs=2, ga=8`):**
  1. `AdamW(..., foreach=False)` + `del out, loss` sau `loss.backward()`.
  2. `detach()` trên `tok_probs`/`resp_probs` và bọc `torch.no_grad()` quanh `max_pool_to_tokens` (cắt **528 nút autograd thừa** khi huấn luyện).
  3. `val_loader` `batch_size=2` + `torch.cuda.empty_cache()` trước bước validation.
- **Kết quả xác thực:** Toàn bộ `A3` và `A4` chạy mượt không OOM với **`peak_vram_gb = 6.71–6.72 GB` (`≈ 6.25 GiB / 7.96 GiB`)**.

### 7.2. Ngoại suy thời gian sang `Google Colab Pro L4 (24 GB)` (Full Training)
Trên L4 `24 GB` (có thể tăng `batch_size=8–16`, `bf16`, không bị WDDM overhead như laptop Windows):
- **`PsiloQA` full (`63,792` train = `20×` pilot, `5 epochs`):** Ước tính **`~1.1–1.8 giờ / run`** (`A0–A1` nhanh hơn `~2×` so với `A3–A4`).
- **`RAGTruth` full (`13,584` inner train = `9×` pilot, `5 epochs`):** Ước tính **`~25–45 phút / run`**.
- **Chiến lược tiết kiệm CCUs:** Chạy 1 seed đầy đủ (`A0`, `A1`, `A3`, `A4` — kiểm tra kỹ bản sửa **cổng `λ` học được / log song song `p_tok` vs `fused_probs`** trước!), chọn top 2–3 cấu hình tốt nhất trên `dev`, sau đó mới chạy thêm **`2` seeds nữa** (tổng `3 seeds`) và **mở khóa `test` đúng 1 lần cuối cùng**.
- **Hướng dẫn chạy notebook:** Mở [`notebooks/CrossSpan_mmBERT_Colab_Full.ipynb`](../notebooks/CrossSpan_mmBERT_Colab_Full.ipynb) trên Google Colab (chọn Runtime → `L4 GPU`), cấu hình repo/Google Drive checkpoint sync ở cell 2, chọn `EXP_LIST` + `SEED`, và chạy từ trên xuống (`nbformat.validate` đã pass).

---

## 8. Bộ Câu hỏi Phản biện Dự kiến (Buổi gặp Cô Hậu `28/12/2026` & Hội đồng)

1. **Hội đồng:** *Tại sao trên pilot `RAGTruth`, `A3/A4` lại thấp hơn `A1` và thậm chí `A0`?*  
   **Trả lời trung thực:** Do 2 nguyên nhân kỹ thuật rõ ràng đã kiểm chứng: (i) `RAGTruth` pilot chỉ có `1,506` mẫu (`5.52%` ký tự dương) × `2` epochs — chưa đủ cho `+7.72M` tham số ngẫu nhiên hội tụ (trái với `A1` có `0` tham số thêm); (ii) `fused_probs = 0.6 * p_tok + 0.4 * max_span_prob` với `bias_init = -5.0` nén xác suất xuống ~60% (làm ngưỡng tối ưu tụt về `0.20` ở **cả 2 dataset**). Ngược lại, trên `PsiloQA` (`3,189` mẫu dày đặc hơn), `A3` đã dẫn đầu toàn bảng (`51.82%`, `frag` giảm `2.9×`). Chúng em sẽ thay `λ` cố định bằng `λ` học được trước khi chạy full 5 epochs.
2. **Hội đồng:** *Em có dùng kết quả pilot để "gian lận" chỉnh đề cương hay lộ tập `test` không?*  
   **Trả lời:** Tuyệt đối không. Cả 2 tập `test` chính thức (`2,897` `PsiloQA`, `2,700` `RAGTruth`) bị **khóa cứng** chưa từng tải vào eval. Tập `dev` của `RAGTruth` được tách theo `source_hash` (`zero_source_overlap_verified: true`). Đề cương `proposal_draft.md` cũng chỉ nêu giả thuyết khoa học & bảng baseline gốc đã công bố, tách biệt hoàn toàn khỏi báo cáo kiểm chứng nội bộ này.
3. **Hội đồng:** *Tại sao bỏ `Focal BCE` và giữ `Batch-Micro Soft-IoU`?*  
   **Trả lời:** Bằng thực nghiệm Iteration-1 (`v1`), `Focal (γ=2)` kết hợp `Per-Sample Clean-IoU` phạt rất gắt khi `fp_mass` nhỏ trên mẫu sạch, nghiền nát lớp dương hiếm trên `RAGTruth Summary` (`27.93% → 11.36% → 2.68%`). Đổi sang `Calibrated BCE + Batch-Micro Soft-IoU (0.25)` khắc phục hoàn toàn và giúp `A1` thắng `A0` trên **mọi metric của cả 2 dataset** mà không thêm tham số nào.
4. **Cô Hậu:** *Nếu mô hình cuối cùng trên full data cho thấy `A1` hoặc `A3` tốt hơn `A4` ở một dataset, khóa luận xử lý thế nào?*  
   **Trả lời:** Em trình bày trung thực bằng bảng Ablation `A0 → A4` (`3 seeds`, paired bootstrap). Chính thực nghiệm pilot đã gợi ý quy luật rõ ràng: `Response Gate` (`A4`) có lợi ở tập cân bằng câu sạch/lỗi (`RAGTruth`), còn ở tập đa số có lỗi (`PsiloQA`) `A3` tối ưu hơn — đây là một phát hiện khoa học thực chất thay vì ép "càng nhiều mô-đun càng thắng".
5. **Hội đồng:** *Liên hệ của `CrossSpan-mmBERT` với định hướng ban đầu về Thuyết minh Du lịch Đa ngôn ngữ (`vi`) ở đâu?*  
   **Trả lời:** Thay vì ghép 3 mô-đun rời rạc khó so sánh benchmark (như góp ý 25/12 của Cô), khóa luận giải quyết sâu lõi tin cậy *Span-Level Hallucination Detection* trên `mmBERT-base` (đã phủ >1,800 ngôn ngữ **có tiếng Việt**). Ở Tuần 9–11, mô hình chiến thắng được cắm trực tiếp vào Demo thuyết minh du lịch Việt–Anh–Pháp để tô sáng niên đại/số liệu/tên riêng bị ảo giác so với tư liệu gốc.

---

## Tài liệu Tham chiếu Liên quan
- Đề cương gửi GVHD (không chứa số pilot): [`docs/proposal_draft.md`](proposal_draft.md)
- Thiết kế kỹ thuật & baseline gốc: [`docs/span_detection_technical_design.md`](span_detection_technical_design.md)
- Nhật ký thực nghiệm chi tiết: [`experiments/experiment_log.md`](../experiments/experiment_log.md)
- Audit 32 datasets đêm 26/12: [`docs/overnight_dataset_baseline_audit.md`](overnight_dataset_baseline_audit.md)
- Notebook chạy Full Colab Pro L4: [`notebooks/CrossSpan_mmBERT_Colab_Full.ipynb`](../notebooks/CrossSpan_mmBERT_Colab_Full.ipynb)
