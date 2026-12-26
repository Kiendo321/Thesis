# ĐỀ CƯƠNG CHI TIẾT KHÓA LUẬN TỐT NGHIỆP (BẢN NHÁP)

> **Hướng dẫn sử dụng file này:**
> - Đây là khung chuẩn cho bản nháp Đề cương chi tiết (cột mốc Tuần 1–3).
> - Không viết dài lan man; đề cương đại học tốt thường gọn trong khoảng **6–12 trang** (tùy biểu mẫu của khoa/trường), sắc nét ở **Bài toán – RQs – Phương pháp – Kế hoạch đánh giá**.
> - Các đoạn trong khung trích dẫn (`> ...`) là câu hỏi gợi ý để bạn tự điền và thảo luận cùng Mentor. Khi hoàn thiện sang LaTeX, xóa các khung hướng dẫn này.

---

## 1. Thông tin chung

- **Tên đề tài (Tiếng Anh):** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
- **Tên đề tài (Tiếng Việt dự kiến):** *Xây dựng hệ thống Truy xuất Tăng cường Sinh xuyên ngôn ngữ đáng tin cậy cho bài toán Thuyết minh Du lịch Đa ngôn ngữ* *(xin góp ý Cô Nguyễn Thị Hậu)*
- **Sinh viên thực hiện:** Đỗ Trung Kiên — MSSV: `23020085` — Lớp: `K68-IT1`
- **Giảng viên hướng dẫn:** Cô Nguyễn Thị Hậu — Bộ môn Các Hệ thống Thông tin
- **Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Công nghệ – Đại học Quốc gia Hà Nội (VNU-UET)
- **Thời gian thực hiện dự kiến:** 12/2026 – 04/2027 (Hạn nộp Đề cương: ~22/12/2026; Hạn nộp Demo: ~03–04/2027)

---

## 2. Đặt vấn đề & Tính cấp thiết của Đề tài (Motivation)

> **Cần trả lời 3 câu hỏi:**
> 1. Bối cảnh thực tế của thuyết minh du lịch đa ngôn ngữ hiện nay có nhu cầu và khó khăn gì?
> 2. Tại sao dùng LLM thuần túy hoặc RAG đơn giản chưa đảm bảo độ tin cậy (*trustworthiness*) trong bối cảnh đa ngôn ngữ? (ảo giác / *hallucination*, lệch thông tin giữa các nguồn ngôn ngữ khác nhau, thiếu dẫn chứng truy vết).
> 3. Tại sao giải quyết đồng thời 3 khía cạnh **Cross-lingual Retrieval + Evidence Alignment + Conflict Detection** lại quan trọng và phù hợp với bài toán này?

*(Nội dung nháp của bạn...)*

---

## 3. Bài toán Nghiên cứu & Câu hỏi Nghiên cứu (Problem Formulation & RQs)

### 3.1. Phát biểu Bài toán (Problem Formulation)
> Định nghĩa rõ ràng đầu vào (Input) và đầu ra (Output):
> - **Đầu vào:** Truy vấn hoặc yêu cầu thuyết minh về một địa điểm du lịch (POI) ở ngôn ngữ đích $L_t \in \mathcal{L}$, cùng kho tri thức du lịch đa ngôn ngữ $\mathcal{D} = \bigcup_{l \in \mathcal{L}} \mathcal{D}_l$.
> - **Đầu ra:** Bản thuyết minh du lịch ở ngôn ngữ $L_t$ thỏa mãn: (i) đầy đủ & tự nhiên, (ii) mỗi mệnh đề quan trọng được căn chỉnh với bằng chứng nguồn (*evidence alignment*), và (iii) phát hiện/xử lý minh bạch các mâu thuẫn thông tin (*conflict detection*).

*(Nội dung nháp của bạn...)*

### 3.2. Các Câu hỏi Nghiên cứu (Research Questions)
> Gợi ý giữ **3–4 RQs** gắn trực tiếp với 3 trụ cột và phân tích đa ngôn ngữ:
> - **RQ1 (Cross-lingual Retrieval):** *(Ví dụ: Chiến lược truy xuất xuyên ngôn ngữ nào đạt hiệu quả và cân bằng tốt nhất giữa các nhóm ngôn ngữ giàu/nghèo tài nguyên trong miền du lịch?)*
> - **RQ2 (Evidence Alignment):** *(Ví dụ: Cơ chế căn chỉnh bằng chứng xuyên ngôn ngữ cải thiện độ trung thực — faithfulness và độ chính xác gắn nguồn — citation accuracy như thế nào so với RAG chuẩn?)*
> - **RQ3 (Conflict Detection):** *(Ví dụ: Làm thế nào để phát hiện và xử lý xung đột thông tin xuyên ngôn ngữ một cách tin cậy với các mô hình nhẹ, và điều này ảnh hưởng ra sao đến chất lượng bản thuyết minh?)*
> - **RQ4 (Cross-lingual Generalization / Trade-off — tùy chọn):** *(Ví dụ: Hiệu năng của toàn bộ pipeline biến thiên như thế nào giữa nhóm ngôn ngữ high-resource và medium/low-resource?)*

*(Nội dung nháp của bạn...)*

---

## 4. Mục tiêu và Phạm vi Nghiên cứu (Objectives & Scope)

### 4.1. Mục tiêu
1. *(Mục tiêu về dữ liệu/benchmark)*
2. *(Mục tiêu về phương pháp/hệ thống tích hợp 3 trụ cột)*
3. *(Mục tiêu về thực nghiệm, so sánh baseline, ablation và phân tích lỗi)*

### 4.2. Phạm vi Nghiên cứu (In-Scope)
- **Ngôn ngữ:** *(6–8 ngôn ngữ đã chốt trong `docs/dataset_survey.md`, kèm lý do chọn)*
- **Miền dữ liệu:** *(Các địa điểm du lịch / di sản văn hóa từ nguồn nào, quy mô bao nhiêu POIs/mẫu)*
- **Ràng buộc tài nguyên:** *(Mô hình embedding/reranker/NLI nhẹ chạy local trên RTX 5060 + LLM qua API)*

### 4.3. Giới hạn Phạm vi (Out-of-Scope / Non-Goals)
> Nêu rõ những gì **KHÔNG làm** giúp hội đồng thấy bạn hiểu rõ biên giới đề tài và tránh bị hỏi xoáy ngoài phạm vi:
- Không huấn luyện lại (pre-train) hoặc fine-tune LLM tham số lớn.
- Không mở rộng sang đa phương thức hình ảnh/tri thức đồ thị hay âm thanh (TTS/ASR) *(đây là hai hướng bài toán khác đã được tách riêng trong nhóm nghiên cứu)*.
- Phần Demo tập trung trực quan hóa rõ ràng hoạt động của 3 trụ cột (truy xuất xuyên ngôn ngữ, gắn dẫn chứng và cảnh báo xung đột), không mở rộng thành hệ thống thương mại hóa phức tạp.

---

## 5. Tổng quan Tình hình Nghiên cứu (Literature Review Summary)

> Tóm lược ngắn gọn từ `docs/literature_survey.md` theo 4 nhánh:
> 1. Cross-lingual Retrieval & Multilingual RAG
> 2. Evidence Alignment & Attribution in RAG
> 3. Knowledge Conflict Detection
> 4. Tourism Narration & Cultural Heritage NLG
> Kết thúc bằng 1 đoạn ngắn nêu rõ **Khoảng trống nghiên cứu (Research Gap)** mà khóa luận hướng tới.

*(Nội dung nháp của bạn...)*

---

## 6. Phương pháp Nghiên cứu & Kiến trúc Hệ thống Đề xuất

> Vẽ 1 sơ đồ tổng quan (Mermaid hoặc hình trong `report/figures/`) thể hiện dòng dữ liệu chạy qua **3 trụ cột thành 1 pipeline khép kín**, sau đó mô tả ngắn gọn từng thành phần:
> 1. **Module 1 — Cross-lingual Retrieval:** *(Embedding model, chiến lược truy xuất đa ngôn ngữ, reranking nếu có)*
> 2. **Module 2 — Evidence Alignment:** *(Tách mệnh đề / claim decomposition hoặc sentence-level grounding, căn chỉnh với evidence xuyên ngôn ngữ)*
> 3. **Module 3 — Conflict Detection & Trustworthy Narration:** *(Phát hiện mâu thuẫn giữa các đoạn nguồn và/hoặc giữa claim với evidence bằng NLI nhẹ / LLM verifier, chiến lược giải quyết hoặc hiển thị cảnh báo trong bản thuyết minh)*

*(Nội dung nháp của bạn...)*

---

## 7. Dữ liệu và Kế hoạch Thực nghiệm (Evaluation Plan)

### 7.1. Dữ liệu & Kịch bản Kiểm thử
*(Kết hợp hai lớp đánh giá theo định hướng GVHD: (1) Đánh giá so sánh chuẩn hóa trên các **bộ dữ liệu công khai (Public Benchmarks)** từ các bài báo A\*/A/Q1; và (2) Đánh giá end-to-end trên **tập thuyết minh du lịch 6–8 ngôn ngữ** có tách rõ `pilot / dev / test` và kịch bản xung đột)*

### 7.2. Các Mô hình Đối chứng (Baselines) & Ablation Study
> Đề xuất tối thiểu các mốc so sánh rõ ràng:
> - **Baseline 0 (No-RAG / Closed-book LLM):** Sinh thuyết minh trực tiếp không truy xuất.
> - **Baseline 1 (Monolingual RAG):** Chỉ truy xuất trong cùng ngôn ngữ đích $L_t$.
> - **Baseline 2 (Standard Cross-lingual RAG):** Truy xuất xuyên ngôn ngữ nhưng chưa có Evidence Alignment & Conflict Detection chuyên biệt.
> - **Proposed System (Full Pipeline):** Đủ 3 trụ cột.
> - **Ablations:** Lần lượt bỏ Evidence Alignment hoặc Conflict Detection để đo tác động riêng lẻ.

### 7.3. Độ đo Đánh giá (Evaluation Metrics)
> Gắn từng metric với từng trụ cột để không thừa/thiếu:
> - **Cross-lingual Retrieval:** Recall@k, MRR, nDCG@k.
> - **Evidence Alignment & Faithfulness:** Citation Precision / Recall / F1, Entailment-based Faithfulness score.
> - **Conflict Detection:** Precision, Recall, Macro-F1 (trên các loại xung đột).
> - **Narration Quality:** Đánh giá độ mạch lạc, tự nhiên và hữu ích (tự động + kiểm tra định tính / human evaluation quy mô nhỏ nếu phù hợp).

---

## 8. Dự kiến Đóng góp của Khóa luận (Expected Contributions)

1. *(Đóng góp 1 — về khung/pipeline kết hợp 3 trụ cột cho bài toán thuyết minh du lịch đa ngôn ngữ)*
2. *(Đóng góp 2 — về bộ dữ liệu / tập đánh giá có kịch bản xung đột xuyên ngôn ngữ trong miền du lịch)*
3. *(Đóng góp 3 — về phân tích thực nghiệm toàn diện trên 6–8 ngôn ngữ, làm rõ hiệu quả và hạn chế theo nhóm ngôn ngữ & loại xung đột)*

---

## 9. Kế hoạch Thực hiện (Timeline)

*(Đồng bộ bảng tóm tắt 14–16 tuần từ `docs/roadmap.md`)*

---

## 10. Tài liệu Tham khảo Dự kiến

*(Đồng bộ từ `report/references.bib` — chỉ liệt kê các tài liệu đã xác minh và thực sự trích dẫn trong đề cương)*

---

## Checklist Tự kiểm tra Trước khi Gửi GVHD

- [ ] Đã đọc và đối chiếu với mẫu Đề cương chính thức của Khoa/Trường chưa?
- [ ] Mỗi Research Question (RQ) đều có **ít nhất 1 thí nghiệm và 1 metric** trả lời trực tiếp?
- [ ] Danh sách 6–8 ngôn ngữ đã có lập luận khoa học rõ ràng chưa?
- [ ] Kiến trúc đề xuất có khả thi với **RTX 5060 + API chi phí thấp** trong **3–4 tháng** không?
- [ ] Đã chỉ rõ phần **Out-of-Scope** để tránh kỳ vọng sai lệch chưa?
- [ ] Mọi tài liệu trích dẫn đã được xác minh trong `report/references.bib` chưa?
