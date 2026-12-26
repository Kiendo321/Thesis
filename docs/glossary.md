# Glossary — Bảng Thuật ngữ Anh–Việt Thống nhất

> **Quy tắc sử dụng thuật ngữ trong báo cáo tiếng Việt:**
> 1. Khi một thuật ngữ xuất hiện **lần đầu tiên** trong báo cáo, viết dạng: *Thuật ngữ tiếng Việt (English Term – viết tắt nếu có)*, ví dụ: *Truy xuất tăng cường sinh (Retrieval-Augmented Generation – RAG)*.
> 2. Với các thuật ngữ NLP/ML quá phổ biến mà dịch sang tiếng Việt dễ gây gượng gạo (như *Embedding, Reranker, Prompt, Baseline, Hallucination*), có thể giữ nguyên tiếng Anh (in nghiêng lần đầu nếu theo chuẩn trường) nhưng phải **thống nhất một cách viết xuyên suốt toàn bộ các chương**.
> 3. Khi xuất hiện thuật ngữ mới trong quá trình đọc bài báo, cập nhật ngay vào bảng này.

---

## Bảng Thuật ngữ Cốt lõi

| Thuật ngữ Tiếng Anh | Cách gọi Tiếng Việt đề xuất | Viết tắt | Giải thích ngắn gọn (bản chất) |
| :--- | :--- | :---: | :--- |
| **Retrieval-Augmented Generation** | Truy xuất tăng cường sinh | RAG | Kết hợp bước truy xuất tài liệu bên ngoài với mô hình ngôn ngữ để sinh câu trả lời có căn cứ thay vì chỉ dựa vào trí nhớ nội tại của mô hình. |
| **Cross-lingual Retrieval** | Truy xuất xuyên ngôn ngữ | CLR | Tìm kiếm tài liệu liên quan ở một hoặc nhiều ngôn ngữ khác với ngôn ngữ của câu truy vấn đầu vào. |
| **Multilingual Tourism Narration** | Thuyết minh du lịch đa ngôn ngữ | — | Sinh đoạn văn thuyết minh/giới thiệu về điểm đến du lịch ở nhiều ngôn ngữ khác nhau, vừa tự nhiên vừa chính xác về văn hóa–lịch sử–thông tin thực tế. |
| **Point of Interest** | Điểm tham quan / Điểm đến | POI | Một địa điểm du lịch, di tích, danh thắng cụ thể cần được giới thiệu hoặc thuyết minh. |
| **Evidence Alignment** | Căn chỉnh bằng chứng | — | Quá trình liên kết rõ ràng từng câu/mệnh đề trong văn bản sinh ra với các đoạn bằng chứng cụ thể đã truy xuất được. |
| **Grounding** | Gắn kết bằng chứng / Có căn cứ | — | Mức độ nội dung sinh ra bám sát và được chứng minh bởi nguồn dữ liệu đầu vào thay vì tự suy diễn. |
| **Attribution / Citation** | Gán nguồn / Trích dẫn nguồn | — | Việc hệ thống chỉ rõ thông tin trong câu sinh ra được lấy từ tài liệu/đoạn trích dẫn nào. |
| **Faithfulness** | Tính trung thực (với nguồn) | — | Mức độ văn bản sinh ra nhất quán với bằng chứng được cung cấp, không bóp méo hoặc thêm thông tin sai lệch so với nguồn. |
| **Hallucination** | Ảo giác (thông tin bịa đặt) | — | Hiện tượng mô hình ngôn ngữ sinh ra nội dung nghe có vẻ hợp lý nhưng sai sự thật hoặc không hề có trong bằng chứng nguồn. |
| **Trustworthiness** | Độ tin cậy | — | Mức độ người dùng có thể tin tưởng vào hệ thống nhờ thông tin chính xác, có thể kiểm chứng nguồn gốc và minh bạch khi có mâu thuẫn/bất định. |
| **Knowledge Conflict** | Xung đột tri thức | — | Tình huống các nguồn thông tin mâu thuẫn nhau (*inter-context conflict*) hoặc tài liệu truy xuất mâu thuẫn với tri thức nội tại của LLM (*context-memory conflict*). |
| **Conflict Detection** | Phát hiện xung đột | — | Tác vụ tự động nhận diện xem hai đoạn bằng chứng hoặc giữa mệnh đề sinh ra và bằng chứng có mâu thuẫn thông tin hay không. |
| **Natural Language Inference** | Suy luận ngôn ngữ tự nhiên | NLI | Tác vụ phân loại quan hệ logic giữa tiền đề (*premise*) và giả thuyết (*hypothesis*) thành 3 nhãn: *Entailment* (suy ra được), *Contradiction* (mâu thuẫn), *Neutral* (trung lập/không đủ căn cứ). |
| **Dense Retrieval** | Truy xuất dày đặc (ngữ nghĩa) | — | Biểu diễn truy vấn và tài liệu thành vector ngữ nghĩa (*embeddings*) rồi tìm kiếm độ tương đồng (ví dụ bằng cosine similarity / FAISS). |
| **Reranking (Cross-Encoder)** | Xếp hạng lại | — | Bước chấm điểm lại nhóm tài liệu top-k đã truy xuất sơ bộ bằng mô hình đọc đồng thời cả truy vấn và tài liệu để tăng độ chính xác. |
| **Claim Decomposition** | Phân rã mệnh đề | — | Tách một đoạn thuyết minh dài thành các mệnh đề nguyên tử (*atomic claims*) để kiểm tra bằng chứng và phát hiện xung đột chính xác hơn. |
| **Baseline** | Mô hình cơ sở / Đối chứng | — | Hệ thống đơn giản hoặc tiêu chuẩn dùng làm mốc so sánh để chứng minh phương pháp đề xuất thực sự mang lại cải thiện. |
| **Ablation Study** | Nghiên cứu loại trừ (thành phần) | — | Thí nghiệm lần lượt tắt/bỏ từng mô-đun trong hệ thống đề xuất để đo đóng góp thực sự của từng thành phần. |
| **Error Analysis** | Phân tích lỗi | — | Kiểm tra định tính và phân loại các trường hợp hệ thống làm sai để hiểu nguyên nhân gốc rễ và chỉ ra hướng cải thiện. |
| **Zero-shot Cross-lingual Transfer** | Chuyển giao xuyên ngôn ngữ không mẫu | — | Khả năng mô hình hoạt động trên ngôn ngữ chưa (hoặc ít) được huấn luyện trực tiếp cho tác vụ đó nhờ không gian biểu diễn đa ngôn ngữ. |
| **Reproducibility** | Tính tái lập | — | Khả năng người khác (hoặc chính tác giả sau này) chạy lại thí nghiệm với cùng dữ liệu/cấu hình và thu được kết quả nhất quán. |
