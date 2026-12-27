# Roadmap — Lộ trình Thực hiện Khóa luận Tốt nghiệp

- **Sinh viên:** Đỗ Trung Kiên (23020085, K68-IT1, VNU-UET) · **GVHD:** Cô Nguyễn Thị Hậu
- **Đề tài:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
- **Quỹ thời gian:** **20 giờ/tuần** trong ~15–16 tuần (từ **15/12/2026** đến hạn Demo **~Tháng 3–4/2027**, sau đó hoàn thiện báo cáo & bảo vệ)
- **Mốc CỰC GẤP hiện tại:**
  - **18/12/2026 (3 ngày nữa):** Liên hệ cô xếp lịch họp hàng tuần + **Slide báo cáo khảo sát lần 1**
  - **~22/12/2026 (7 ngày nữa):** **Nộp Đề cương chi tiết**

---

## 1. Kế hoạch Tác chiến 7 Ngày (15/12 → 22/12/2026) `[ƯU TIÊN SỐ 1]`

> Với quỹ thời gian gấp nhưng nền tảng kỹ thuật và tiếng Anh tốt của bạn, ta chia 7 ngày thành 2 chặng rõ ràng: **Chặng A (15–18/12) cho Slide báo cáo cô** và **Chặng B (19–22/12) cho Đề cương chi tiết**.

| Ngày | Mục tiêu cụ thể | Đầu ra (Deliverable) |
| :--- | :--- | :--- |
| **15/12 (Thứ 3)** | ~~Khảo sát bài báo **A/A\*, Q1/Q2 (2024–2026)** cho 3 trụ cột + lọc các bài có **Public Dataset/Code**~~ ✅ **XONG** | Đã hoàn thiện `docs/literature_survey.md` (19 bài lõi + 8 bài đọc full-text PDF), `docs/dataset_survey.md` (16 nguồn) & `report/references.bib` (32 mục xác minh) |
| **16/12 (Thứ 4)** | Chốt phương án **6–8 ngôn ngữ**, **3 RQs** và **chiến lược 2 tầng benchmark** → phác thảo kiến trúc đề xuất & dàn ý **Slide báo cáo lần 1** | Cập nhật Decision Log (`DEC-002`) + dàn ý Slide báo cáo 18/12 |
| **17/12 (Thứ 5)** | Phác thảo **Problem Formulation, 3–4 RQs, Kiến trúc Pipeline đề xuất (3 trụ cột gắn kết)** và biên soạn **Slide báo cáo tiến độ lần 1** | Dàn ý + nội dung Slide báo cáo (12–15 slide gọn, sắc nét) |
| **18/12 (Thứ 6)** | **Liên hệ Cô Nguyễn Thị Hậu** xếp lịch báo cáo hàng tuần + chuẩn bị trình bày/gửi slide; bắt đầu viết nháp khung `docs/proposal_draft.md` | Email/lịch họp với cô + bản nháp 60% Đề cương |
| **19–20/12 (T7–CN)** | Hoàn thiện đầy đủ `docs/proposal_draft.md` (tích hợp góp ý từ cô nếu đã gặp, kèm sơ đồ pipeline, bảng baselines/datasets/metrics) | Bản nháp 100% Đề cương chi tiết |
| **21/12 (Thứ 2)** | Rà soát khoa học (kiểm tra trích dẫn BibTeX, tính khả thi VRAM/API, scope guardrail) & chuyển sang LaTeX/Word theo mẫu của Khoa | Bản Đề cương hoàn chỉnh gửi cô duyệt lần cuối |
| **22/12 (Thứ 3)** | Chỉnh sửa cuối cùng và **Nộp Đề cương chi tiết**; **Đóng băng phạm vi (Scope Freeze)** | Đề cương chi tiết đã nộp + cập nhật `Decision Log` |

---

## 2. Lộ trình Thực thi & Thực nghiệm đến Hạn Demo (Cuối 12/2026 → 04/2027)

*Tổng tải ước tính: 20h/tuần × 14 tuần ≈ 280 giờ tập trung — hoàn toàn đủ cho một KLTN kỹ thuật chắc chắn nếu kiểm soát tốt phạm vi.*

### Giai đoạn 2 (Tuần 2–4: 23/12/2026 – 12/01/2027) — Dữ liệu, Public Benchmark & Baseline
- [ ] Chuẩn bị **Public Benchmark(s)** đã chọn từ các bài A\*/A/Q1 để đảm bảo so sánh đánh giá chuẩn xác.
- [ ] Xây dựng & làm sạch corpus **Multilingual Tourism Narration (6–8 ngôn ngữ)** (`data/raw/` → `data/processed/`) và thiết kế bộ `pilot / dev / test` có kịch bản xung đột (`data/eval/`).
- [ ] Cài đặt **Baseline 0 (No-RAG)** và **Baseline 1/2 (Standard Multilingual RAG)**; chạy trên tập `pilot` (10–30 mẫu) để đo VRAM trên RTX 5060 và ước tính chi phí API LLM.
- [ ] Ghi nhận kết quả mốc cơ sở (`EXP-001`, `EXP-002`) vào `experiments/experiment_log.md`.

### Giai đoạn 3 (Tuần 5–9: 13/01/2027 – 16/02/2027) — Xây dựng 3 Trụ cột & Thực nghiệm Chính
- [ ] **Trụ cột 1 — Cross-lingual Retrieval:** Triển khai truy xuất đa ngôn ngữ (multilingual dense embedding + hybrid/reranker nhẹ chạy local trên RTX 5060), tối ưu tốc độ & độ chính xác (tận dụng thế mạnh GPU/inference của bạn).
- [ ] **Trụ cột 2 — Evidence Alignment:** Cài đặt cơ chế phân rã mệnh đề (*claim decomposition*) hoặc căn chỉnh mức câu với bằng chứng xuyên ngôn ngữ (*cross-lingual grounding & attribution*).
- [ ] **Trụ cột 3 — Conflict Detection:** Cài đặt phát hiện xung đột xuyên nguồn (*inter-context*) và giữa nội dung sinh ra với bằng chứng (*faithfulness conflict*) bằng mô hình NLI đa ngôn ngữ nhẹ + cơ chế xử lý/cảnh báo trong bản thuyết minh.
- [ ] Chạy đánh giá so sánh trên **Public Benchmark(s)** (đáp ứng yêu cầu so sánh của cô) + trên tập **Tourism 6–8 ngôn ngữ**.
- [ ] Chạy **Ablation Study** (tắt từng trụ cột để đo đóng góp thực sự).

### Giai đoạn 4 (Tuần 10–12: 17/02/2027 – 10/03/2027) — Phân tích Lỗi & Hoàn thiện Demo
- [ ] **Error Analysis:** Phân tích hiệu năng theo **nhóm ngôn ngữ** (high vs. medium/low resource) và theo **loại xung đột**; chọn case studies minh họa thuyết phục.
- [ ] Đánh giá định tính / kiểm tra thủ công quy mô nhỏ trên mẫu tiếng Việt & tiếng Anh (kèm kiểm chứng chéo cho các ngôn ngữ khác).
- [ ] **Xây dựng Demo hoàn chỉnh** (giao diện nhẹ gọn bằng Streamlit/Gradio hoặc web minimal): người dùng chọn địa điểm + ngôn ngữ đích (6–8 ngôn ngữ) → hiển thị bản thuyết minh có **highlight dẫn chứng xuyên ngôn ngữ** + **bảng cảnh báo xung đột giữa các nguồn** + chế độ so sánh *Baseline RAG vs. Proposed System*.
- [ ] **Code & Results Freeze** trước hạn nộp Demo.

### Giai đoạn 5 (Tuần 13–16: Giữa 03/2027 – 04/2027) — Nộp Demo, Viết Báo cáo LaTeX & Bảo vệ
- [ ] Nộp Demo & hoàn tất bản nháp các chương Markdown trong `report/chapters/`.
- [ ] Biên soạn bản chính trên **LaTeX/Overleaf**, rà soát trích dẫn bằng Citation Checker với `report/references.bib`.
- [ ] Gửi Cô Nguyễn Thị Hậu đọc góp ý bản thảo → hoàn thiện bản nộp chính thức.
- [ ] Chuẩn bị slide bảo vệ & luyện phản biện hội đồng (*Defense Q&A*).

---

## 3. Cảnh báo Kiểm soát Phạm vi (Scope Watchlist)

Với cam kết **20h/tuần** và yêu cầu có cả **so sánh trên public dataset + tập du lịch 6–8 ngôn ngữ + Demo**:
1. **Không tự fine-tune LLM lớn:** Chỉ chạy local các model nhẹ (embedding, reranker, NLI) trên RTX 5060 + gọi LLM qua API có cache raw output JSONL.
2. **Đừng để Demo "nuốt" thời gian nghiên cứu:** Với kinh nghiệm Web/AI agent của bạn, hãy giữ Demo tối giản (Streamlit/Gradio hoặc 1 trang UI sạch trong 1–2 tuần cuối Giai đoạn 4) — tập trung trực quan hóa đúng 3 trụ cột thay vì làm hệ thống quản trị phức tạp.
3. **Tránh ôm quá nhiều public benchmarks:** Chỉ chọn **1–2 public benchmarks phù hợp nhất** (ví dụ 1 cho cross-lingual retrieval/RAG hoặc knowledge conflict/attribution) + **1 tập Tourism 6–8 ngôn ngữ** có kiểm soát.
4. **3 trụ cột phải nối thành 1 pipeline thống nhất:** Tuyệt đối không làm 3 bài toán rời rạc.

---

## 4. Nhật ký Quyết định Nghiên cứu (Decision Log)

| Mã | Ngày | Quyết định | Các lựa chọn đã cân nhắc | Lý do chọn | Ảnh hưởng đến phạm vi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `DEC-001` | `2026-12-07` | Chốt hướng đề tài **Cross-lingual Tourism RAG** (*Cross-lingual Retrieval + Evidence Alignment + Conflict Detection*, 6–8 ngôn ngữ) | (1) Cross-lingual Tourism RAG; (2) Multimodal KG RAG; (3) Agentic & Adaptive Tourism Narration | Phù hợp định hướng kỹ thuật lõi (Python/GPU/Inference, bài toán đánh giá rõ ràng), khả thi cho 1 sinh viên trong 3–4 tháng trên RTX 5060 hơn hướng Multimodal/Agentic phức tạp | Định hình toàn bộ 3 trụ cột pipeline, yêu cầu 6–8 ngôn ngữ và chuẩn bị Demo |
| `DEC-002` | `2026-12-19` | Chốt **Phương án 1 — 7 ngôn ngữ** (`en, vi, zh, ja, ko, fr, de`), chiến lược đánh giá **2 tầng** (`BordIRLines`/`MKQA` + `MEMERAG` + `WikiContradict` & `WikiTour-Conflict` trên Wikipedia+Wikidata+Wikivoyage), và khung hạ tầng **Kaggle/Colab + API** (không ràng buộc phần cứng cá nhân trong thiết kế báo cáo) | (1) 7 ngôn ngữ du lịch VN & cân bằng; (2) 8 ngôn ngữ gồm `ar, th`; (3) 7 ngôn ngữ 100% Wikivoyage | Cân bằng tối ưu giữa thị trường khách du lịch Việt Nam, 4 hệ chữ viết (Latin, Hanzi, Kana/Kanji, Hangul), độ phủ Wikipedia ≥690K bài/ngôn ngữ và chồng lấp 6–7/7 benchmark công khai (`MKQA`, `MIRACL/NoMIRACL`, `MEMERAG`) | Định hình trực tiếp Slide báo cáo 20/12, Đề cương 22/12 và cấu trúc `data/eval/` |
| `DEC-003` | `2026-12-26` | **Pivot sang Proposal chuẩn Benchmark-First** (ghi đè ràng buộc ghép đủ 3 trụ cột/miền du lịch của `DEC-001` & `DEC-002` ở giai đoạn benchmark): Quét rộng 2024–2026 → chọn **1 cụm ~2 public datasets + 2–4 key papers Q1/Q2 hoặc A/A\*** (ưu tiên đa ngôn ngữ, khả thi & có baseline tái hiện được) → thử song song **3 phương án cải tiến A/B/C** trên `dev_explore` → kiểm chứng độc lập đúng 1 lần trên `dev_confirm` (đóng băng `test`) trước khi viết Proposal nộp trước Thứ 2 `28/12/2026` | (1) Giữ nguyên pipeline ghép 4 bước cũ; (2) Chạy tuần tự 1 giả thuyết cải tiến; (3) **Benchmark-First + thử song song 3 phương án A/B/C có `dev_explore`/`dev_confirm`** | Bám sát góp ý trực tiếp của GVHD ngày `25/12/2026`, giảm rủi ro đặt cược vào 1 ý tưởng duy nhất, chống overfitting đa giả thuyết và đảm bảo tái lập sòng phẳng | Chuyển hướng toàn bộ repo sang quy trình tự chủ tại [`docs/CLOUD_EXECUTION_SPEC.md`](CLOUD_EXECUTION_SPEC.md) |
| `DEC-004` | `2026-12-27` | **Chốt cặp Benchmark `PsiloQA` + `RAGTruth` (`$0 API`) & kiến trúc đơn mô-đun `CrossSpan-mmBERT`** (`jhu-clsp/mmBERT-base` + `~3%` tham số: *Answer→Context Cross-Verification* + *Word-Aware & Bounded Biaffine Head* + *Focal BCE + Soft-IoU + Response Gate*). Bỏ PA3 (`Qwen3-1.7B`) ra mục Future Work; Demo thuyết minh du lịch Việt–Anh chuyển về giai đoạn cuối (Tuần 11–13). | (1) Gói 3 `NoMIRACL + MEMERAG` (LLM 7B–8B, lệch tác vụ); (2) Chỉ PA1 `Bi-Span-mmBERT`; (3) **`CrossSpan-mmBERT` (PA1+PA2 tinh gọn)**; (4) Giữ cả PA1+PA2+PA3 (over-scope) | Sau kiểm định đêm 26/12 & 2 vòng Deep Research 27/12: `PsiloQA` (14 ngôn ngữ, 63K train, có context) vá trọn lỗ hổng `Mu-SHROOM`; đồng nhất 100% bài toán & metric tất định; chạy mượt trên `RTX 5060 8GB` + `Colab Pro L4` với `$0 API`; dư địa vượt baseline rõ rệt (`AP-IoU = +12.41` đpt, Summ Recall `35.47%`). | Định hình chính thức [`docs/proposal_draft.md`](proposal_draft.md), [`docs/span_detection_technical_design.md`](span_detection_technical_design.md), `src/span_detection/` và Notebook Colab Full |

---

## 5. Lộ trình Thực thi Cập nhật Theo `DEC-004` (14 Tuần: 28/12/2026 → 04/2027)

| Giai đoạn | Thời gian | Mục tiêu cụ thể | Đầu ra (Deliverable) |
| :--- | :--- | :--- | :--- |
| **Chốt Đề cương** | **27–28/12/2026** | Hoàn thiện `proposal_draft.md` (giả thuyết + bảng baseline gốc), lưu đầy đủ hồ sơ kỹ thuật & chạy Pilot/Dev ablation kiểm chứng nội bộ trên `RTX 5060 8GB` | Đề cương gửi Cô Hậu + `proposal_validation_report.md` + Colab Notebook |
| **Tuần 1–2** | `29/12 – 11/01/2027` | Tái lập đầy đủ **Baseline `A0`** (`mmBERT-base` + BCE) trên toàn bộ `PsiloQA` (63,792 train) và `RAGTruth` (13,590 train / 1,500 dev gom theo `source_id`) trên Colab Pro L4 | Bảng baseline chính thức đối chiếu 1-1 với paper gốc (`EXP-110`, `EXP-111`) |
| **Tuần 3–6** | `12/01 – 08/02/2027` | Triển khai & tối ưu **`CrossSpan-mmBERT` (`A1–A4`)** + tùy chọn `L_CF` (counterfactual context-drop), chạy **3 random seeds** và kiểm định *paired bootstrap* trên tập `test` khóa cứng | Bảng kết quả chính, Ablation Study 5 dòng, p-value thống kê |
| **Tuần 7–8** | `09/02 – 22/02/2027` | Đánh giá chuyển giao **Zero-Shot** trên `MEMERAG` (5 ngôn ngữ, cấp câu) & `Mu-SHROOM` (14 ngôn ngữ, *zero-context*) + Phân tích lỗi 4 lát cắt định lượng | Bảng Transfer + Biểu đồ phân rã 14 ngôn ngữ / độ dài ngữ cảnh / `Conflict vs Baseless` |
| **Tuần 9–11** | `23/02 – 15/03/2027` | Xây dựng **Demo Thuyết minh Du lịch Việt–Anh–Pháp** tích hợp `CrossSpan-mmBERT` tô sáng span ảo giác trực quan + đóng băng code & kết quả (*Code Freeze*) | Web Demo gọn (Gradio/Streamlit) + repo tái lập sạch |
| **Tuần 12–14** | `16/03 – 04/2027` | Viết báo cáo toàn văn trên LaTeX/Overleaf, rà soát Citation Checker (`references.bib`), chuẩn bị slide & luyện phản biện hội đồng | Toàn văn KLTN + Slide + Video Demo dự phòng |
