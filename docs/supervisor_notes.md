# Supervisor Notes — Nhật ký Làm việc với Giảng viên Hướng dẫn (GVHD)

> Ghi chép đầy đủ yêu cầu, mốc thời gian và góp ý của GVHD để bám sát định hướng của thầy/cô và tiêu chuẩn đánh giá của Khoa CNTT – ĐH Công nghệ (VNU-UET).

---

## 1. Thông tin Chung

- **Sinh viên:** Đỗ Trung Kiên — MSSV: `23020085` — Lớp: `K68-IT1` (Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN / VNU-UET)
- **GVHD:** Cô **Nguyễn Thị Hậu**
  - Đơn vị: Bộ môn Các Hệ thống Thông tin (*Department of Information Systems*), Khoa CNTT, Trường ĐH Công nghệ – ĐHQGHN (VNU-UET)
  - Văn phòng: Phòng 311, Nhà E3, 144 Xuân Thủy, Cầu Giấy, Hà Nội
  - Website: https://sites.google.com/site/nguyenthihauvnuhn
- **Cam kết thời gian:** **20 giờ/tuần** (như cô đã nhấn mạnh khi đồng ý hướng dẫn).
- **Tần suất trao đổi:** Báo cáo tiến độ **hàng tuần** (kèm slide báo cáo) — liên hệ lại cô vào tầm **18/12/2026** để xếp lịch cố định.

---

## 2. Yêu cầu Cứng & Các Mốc Thời gian từ GVHD

### Tiêu chuẩn khoa học cô đặt ra (BẮT BUỘC TUÂN THỦ)
1. **Nguồn bài báo khảo sát:** Tập trung vào các **tạp chí uy tín Q1/Q2** hoặc **hội nghị hạng A / A\*** (CORE A/A\*, ví dụ: ACL, EMNLP, NAACL, SIGIR, NeurIPS, ICLR, AAAI, TheWebConf/WWW, KDD, CIKM, ECIR, TACL, TOIS, TKDE, IPM...) trong **2–3 năm trở lại đây (2024–2026)** *(có thể kèm 1–2 bài nền tảng 2023 nếu là benchmark chuẩn được trích dẫn rộng rãi)*.
2. **Phân tích có định hướng mô hình đề xuất:** Không chỉ tóm tắt bài báo — phải phân tích rõ **ưu điểm – nhược điểm** của từng phương pháp để rút ra **hướng cho mô hình đề xuất**.
3. **Bắt buộc tìm bài báo có bộ dữ liệu công khai (Public Datasets):** Để có cơ sở triển khai các **thí nghiệm so sánh đánh giá (benchmarks / baselines)** thuyết phục sau này, kết hợp mục tiêu bộ dữ liệu **6–8 ngôn ngữ** cho bài toán du lịch.
4. **Có sản phẩm Demo:** Hạn nộp demo khoảng **3–4 tháng sau** (~Tháng 3–4/2027).

### Các mốc thời gian quan trọng
| Mốc | Thời điểm | Yêu cầu đầu ra |
| :--- | :--- | :--- |
| **Chốt hướng đề tài** | 07/12/2026 *(Đã xong)* | Chọn bài toán **Cross-lingual Tourism RAG** trong 3 hướng cô gợi ý |
| **Liên hệ xếp lịch + Slide báo cáo lần 1** | **18/12/2026** *(Còn 3 ngày)* | Liên hệ cô xếp lịch hàng tuần + **Slide báo cáo** kết quả khảo sát bài báo Q1/Q2 & A/A\*, ưu/nhược điểm, danh sách public datasets và hướng đề xuất ban đầu |
| **Nộp Đề cương chi tiết** | **~22/12/2026** *(1 tuần nữa)* | Hoàn thiện Đề cương chi tiết theo mẫu Khoa CNTT – VNU-UET |
| **Báo cáo tiến độ hàng tuần** | Từ cuối 12/2026 trở đi | Cập nhật tiến độ đều đặn hàng tuần với cô |
| **Hạn nộp Demo** | **~Tháng 3–4/2027** *(3–4 tháng)* | Hệ thống chạy được end-to-end (Cross-lingual Retrieval + Evidence Alignment + Conflict Detection) + kết quả thực nghiệm so sánh |

---

## 3. Câu hỏi Cần Xin ý kiến Cô Nguyễn Thị Hậu (Dịp gặp/báo cáo 18/12/2026)

1. **Về mẫu Đề cương & Hạn nộp chính xác:** Xin cô xác nhận biểu mẫu Đề cương chi tiết của Bộ môn/Khoa và giờ/ngày chốt gửi cô duyệt trước khi nộp bản chính thức (~22/12).
2. **Về chiến lược dữ liệu (Public Benchmark + Tourism 6–8 ngôn ngữ):** Đề xuất kế hoạch kết hợp *đánh giá so sánh trên bộ dữ liệu công khai có sẵn từ các bài A\*/A/Q1* **VÀ** *xây dựng tập thuyết minh du lịch 6–8 ngôn ngữ (có tiếng Việt)* để xem cô thấy tỷ trọng như vậy đã hợp lý chưa.
3. **Về danh sách 6–8 ngôn ngữ cụ thể:** Trình bày bảng tiêu chí đề xuất 6–8 ngôn ngữ để cô góp ý và chốt sớm.
4. **Về yêu cầu Demo sau 3–4 tháng:** Cô kỳ vọng Demo ở mức giao diện tối giản trực quan hóa 3 trụ cột (ví dụ: nhập địa điểm/câu hỏi bằng ngôn ngữ đích → hiện bằng chứng đa ngôn ngữ truy xuất được + căn chỉnh nguồn + cảnh báo xung đột) là đạt yêu cầu chưa?
5. **Về lịch họp hàng tuần:** Chốt khung giờ cố định hàng tuần để báo cáo tiến độ.

---

## 4. Lịch sử Trao đổi & Biên bản Họp (Meeting / Email Log)

### Trao đổi Email #01 — 03/12/2026 → 07/12/2026
- **Nội dung chính:**
  - Kiên gửi thư xin hướng dẫn KLTN, chia sẻ nền tảng (CP, Web/Mobile/AI Agent, Python/C++/GPU/Inference, CPA 3.67/4, tiếng Anh tốt) và mong muốn đề tài có chiều sâu kỹ thuật vừa vặn, làm chỉn chu.
  - Cô Nguyễn Thị Hậu đồng ý nhận hướng dẫn với điều kiện cam kết **20h/tuần**, đưa ra 3 hướng trong mảng AI hỗ trợ thuyết minh đa ngôn ngữ văn hóa–du lịch:
    1. *Cross-lingual Tourism RAG* (`Trustworthy Cross-lingual RAG for Multilingual Tourism Narration`: Cross-lingual retrieval + evidence alignment + conflict detection; 6–8 ngôn ngữ).
    2. *Multimodal Knowledge Graph RAG*.
    3. *Agentic and Adaptive Tourism Narration*.
  - Ngày 07/12/2026: Kiên xác nhận chọn hướng **Cross-lingual Tourism RAG**; cô đã ghi nhận.
- **Yêu cầu giao việc từ cô:**
  - Khảo sát tài liệu trên tạp chí **Q1/Q2** hoặc hội nghị **A, A\*** trong **2–3 năm gần đây** (2024–2026).
  - Phân tích **ưu/nhược điểm** → tìm hướng cho mô hình đề xuất.
  - Tìm các bài báo có **bộ dữ liệu công khai** để so sánh đánh giá sau này.
  - Tầm **18/12/2026** liên hệ cô xếp lịch báo cáo tiến độ hàng tuần và chuẩn bị **slide báo cáo** kết quả tìm hiểu.
- **Action Items (Gấp — Tuần 15/12–22/12/2026):**
  - [ ] 15–16/12: Hoàn thành khảo sát 15–20 bài báo Q1/Q2 & A/A\* (2024–2026), lọc rõ các bài có public dataset/benchmark.
  - [ ] 17/12: Tổng hợp ma trận ưu/nhược điểm, chốt dự kiến 6–8 ngôn ngữ & hướng mô hình đề xuất → làm **Slide báo cáo 18/12**.
  - [ ] 18/12: Liên hệ cô xếp lịch họp tuần & gửi/trình bày kết quả tìm hiểu.
  - [ ] 19–22/12: Hoàn thiện **Đề cương chi tiết** (`docs/proposal_draft.md` → bản nộp chính thức) theo góp ý của cô.

### Trao đổi Trực tiếp #02 — 25/12/2026 (Chốt định hướng làm Proposal mới trước Thứ 2, 28/12/2026)
- **Phản hồi của Cô Nguyễn Thị Hậu:**
  - Mô hình đề xuất ghép 4 bước (3 trụ cột) trước đó chưa bám sát một chuẩn benchmark cụ thể nào nên chưa thuyết phục để so sánh sòng phẳng với các công trình trước.
  - Cô yêu cầu **thu nhỏ phạm vi lại**: chỉ chọn **vài bài báo lõi (*key papers*)**, quan trọng nhất là **kiểm tra kỹ các dataset công khai và chọn khoảng 2 bộ truy cập được**, rồi tìm các phương pháp/baseline đã chạy trên chính 2 dataset đó để có thể **tái hiện lại phép so sánh**.
  - Hướng đề xuất phải **khả thi, so sánh được công bằng, và cho thấy cơ sở/bằng chứng tốt hơn baseline** trên chính các dataset đã chọn.
- **Quyết định điều chỉnh của sinh viên (chốt cùng Mentor):**
  - Ưu tiên số 1 là **khả năng thực hiện & tái lập (*Feasibility & Reproducibility*)**; không bắt buộc giữ đủ 3 trụ cột cũ, không bắt buộc tiếng Việt hay miền du lịch ở bước benchmark (ưu tiên các bộ **đa ngôn ngữ** nếu độ khả thi tương đương).
  - Không giới hạn kỹ thuật đề xuất (inference-time/thuật toán hay fine-tune nhẹ đều được), miễn tái hiện đúng baseline trên cùng backbone và vượt điểm công bằng.
  - Chủ động kiểm chứng thực nghiệm trước trên tập `dev_explore` / `dev_confirm` (đóng băng `test`) ở hậu trường theo [`docs/CLOUD_EXECUTION_SPEC.md`](CLOUD_EXECUTION_SPEC.md) để đảm bảo bản Proposal gửi Cô trước **Thứ 2 (28/12/2026)** vững chắc về mặt thực thi.

### Cập nhật Chuẩn bị Proposal — 27/12/2026 (`DEC-004`, Sẵn sàng nộp trước Thứ 2 `28/12/2026`)
- **Kết quả sàng lọc Benchmark (`$0 API`, open-weight):** Sau kiểm định đêm 26/12 ([`docs/overnight_dataset_baseline_audit.md`](overnight_dataset_baseline_audit.md)) và 2 vòng rà soát sâu 27/12 ([`docs/span_detection_technical_design.md`](span_detection_technical_design.md)), đã chốt **1 bài toán chuẩn duy nhất** (*Grounded Multilingual Span-Level Hallucination Detection for RAG*) trên **2 public benchmarks đồng nhất 100%**: **`PsiloQA`** (EMNLP 2025 Findings, 14 ngôn ngữ, 63,792 train) + **`RAGTruth`** (ACL 2024, tiếng Anh, nhãn người gán 100%).
- **Hướng đề xuất gọn, khả thi:** Một kiến trúc encoder đơn mô-đun **`CrossSpan-mmBERT`** (`jhu-clsp/mmBERT-base 307M` + `~3%` tham số), khắc phục 3 nút thắt gốc có dẫn chứng từ bài báo: mất cân bằng lớp 10× & `AP-IoU = +12.41` đpt, điểm mù cửa sổ trượt 128 token ở 15/22 tầng, và bẫy tương đồng trên lỗi `Conflict`.
- **Chuẩn bị cho buổi báo cáo/gửi Proposal 28/12:** Đã hoàn thiện bản nháp [`docs/proposal_draft.md`](proposal_draft.md) (trình bày dạng giả thuyết + bảng baseline gốc đã kiểm chứng, tách biệt khỏi báo cáo kiểm chứng nội bộ [`docs/proposal_validation_report.md`](proposal_validation_report.md)).
- **Câu hỏi xin ý kiến Cô Hậu khi gửi Proposal:**
  1. Cô đồng ý với cách thu hẹp về **1 bài toán chuẩn `PsiloQA` + `RAGTruth`** trước, sau đó tích hợp Demo kiểm chứng thuyết minh du lịch Việt–Anh ở giai đoạn cuối (Tuần 9–11) không?
  2. Quy ước tách tập `RAGTruth` train nội bộ theo `source_hash` (13,590 train / 1,500 dev / 2,700 locked test) để không rò rỉ dữ liệu nguồn đã đạt chuẩn của Cô chưa?
  3. Xin cô xác nhận hạn nộp bản chính thức theo biểu mẫu Khoa CNTT và lịch báo cáo tiến độ tuần cố định.
