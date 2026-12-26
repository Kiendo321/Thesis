# Script Thuyết Trình Đầy Đủ — Báo Cáo Khảo Sát Lần 1 (`v7`)

- **File slide đã gắn Speaker Notes:** [KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx](file:///c:/Users/M/Documents/GitHub/Thesis/slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v7.pptx)
- **Đề tài:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
- **Người trình bày:** Đỗ Trung Kiên (`23020085`, K68-IT1, VNU-UET) — **GVHD:** Cô Nguyễn Thị Hậu
- **Chuẩn đo thời lượng:** ~195 tiếng/phút (tương đương ~135–140 từ ghép tiếng Việt/phút — nhịp thuyết trình học thuật điềm tĩnh, có ngắt nghỉ nhấn số liệu).

## 1. Bảng phân bổ thời lượng tổng thể

| Chế độ trình bày | Số slide | Tổng số tiếng | Thời lượng ước tính | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| **Bản đầy đủ (mặc định đang hiện)** | 31 | 4,567 | **~23:25** | Trình bày đủ Phần 0, 8 mô hình (cả `1/2` + `2/2`), Phần 2 và Phần 3 |
| **Bản gọn (ẩn 8 slide `1/2`)** | 23 | 3,710 | **~19:02** | Mỗi slide `2/2` đều có sẵn câu mở đầu tự đủ nghĩa |
| **Nếu hiện thêm M9 (`S25–S26`)** | 33 | 4,869 | **~24:58** | Bổ sung phân tích MADAM-RAG / RAMDocs |
| **Phụ lục Q&A (`A1–A8`)** | 8 | 476 | ~2:26 | Không đọc liền; mở đúng slide khi Cô hỏi sâu |

### Chi tiết từng slide chính (và M9 đang ẩn)

| Slide | Nội dung | Trạng thái | Số tiếng | Thời lượng |
| :---: | :--- | :---: | :---: | :---: |
| `S01` | Chào mở đầu & giới thiệu đề tài | Hiện | 80 | ~0:25 |
| `S02` | 3 mục tiêu & lộ trình 4 phần | Hiện | 125 | ~0:38 |
| `S03` | Động lực thực tế & ca Văn Miếu | Hiện | 211 | ~1:05 |
| `S05` | Trụ cột 1 — thách thức & 4 hướng | Hiện | 163 | ~0:50 |
| `S06` | Trụ cột 2 — vai trò A/B & nguyên tắc | Hiện | 172 | ~0:53 |
| `S07` | Trụ cột 3 — phân loại, cạm bẫy & nguyên tắc | Hiện | 160 | ~0:49 |
| `S08` | Danh mục 9 công trình 3+3+3 | Hiện | 91 | ~0:28 |
| `S09` | M1 (1/2) — Kiến trúc 3 chữ M | Hiện | 111 | ~0:34 |
| `S10` | M1 (2/2) — Kết quả, ưu/nhược & rút ra | Hiện | 215 | ~1:06 |
| `S11` | M2 (1/2) — Thiên vị & quy trình 2 giai đoạn | Hiện | 119 | ~0:37 |
| `S12` | M2 (2/2) — Kết quả, hạn chế & Stage 1 | Hiện | 217 | ~1:07 |
| `S13` | M3 (1/2) — 4 pipeline & lỗi dịch câu hỏi | Hiện | 97 | ~0:30 |
| `S14` | M3 (2/2) — So sánh LR & đánh đổi dịch | Hiện | 221 | ~1:08 |
| `S15` | M4 (1/2) — Quy trình 3 bước đảo ngược | Hiện | 96 | ~0:30 |
| `S16` | M4 (2/2) — Ngắn ~45× & rào cản xuyên ngữ | Hiện | 223 | ~1:09 |
| `S17` | M5 (1/2) — Dữ liệu tương phản C2D/D2C | Hiện | 102 | ~0:31 |
| `S18` | M5 (2/2) — Rẻ >400× & Footnote 2 | Hiện | 214 | ~1:06 |
| `S19` | M6 (1/2) — Tự huấn luyện & LoRA tầng giữa | Hiện | 106 | ~0:33 |
| `S20` | M6 (2/2) — Đối lập CrossRAG vs STEMF | Hiện | 196 | ~1:00 |
| `S21` | M7 (1/2) — Khử hubness & X-FACTMATCH | Hiện | 119 | ~0:37 |
| `S22` | M7 (2/2) — Cảnh báo NLI thuần & hướng nâng cấp | Hiện | 203 | ~1:02 |
| `S23` | M8 (1/2) — Cân bằng 2 lỗi & Self-Think 4 bước | Hiện | 107 | ~0:33 |
| `S24` | M8 (2/2) — Cảnh báo Naive CoT −17,1 điểm | Hiện | 205 | ~1:03 |
| `S25` | M9 (1/2) — Đa tác tử (dùng khi bỏ ẩn / Q&A) | Đang ẩn | 105 | ~0:32 |
| `S26` | M9 (2/2) — RAMDocs & chi phí (dùng khi bỏ ẩn / Q&A) | Đang ẩn | 197 | ~1:01 |
| `S27` | Tổng kết 3+3+3 & nối sang dữ liệu | Hiện | 103 | ~0:32 |
| `S28` | Phần 2.1 — Benchmarks Retrieval & QA | Hiện | 123 | ~0:38 |
| `S29` | Phần 2.2 — Benchmarks Attribution & Conflict | Hiện | 128 | ~0:39 |
| `S30` | Phần 2.3 — Dữ liệu Du lịch – Văn hóa | Hiện | 135 | ~0:42 |
| `S31` | Phần 2.4 — Wikimedia & chọn 7 hay 8 ngôn ngữ | Hiện | 157 | ~0:48 |
| `S32` | Phần 3.1 — Đối chiếu 5 nhóm & 3 nguyên tắc | Hiện | 95 | ~0:29 |
| `S33` | Phần 3.2 — Pipeline 4 bước, MVP & mở rộng | Hiện | 130 | ~0:40 |
| `S34` | Phần 3.3 — 5 baselines, Demo Văn Miếu & lời kết | Hiện | 143 | ~0:44 |

---

## 2. Script chi tiết — Phần trình bày chính (và M9 đang ẩn)

### Slide 01 — Trustworthy Cross-lingual
> `[Slide 01 | Thời lượng: ~0p 25g | Trọng tâm: Chào mở đầu & giới thiệu đề tài]` · **80 tiếng** (~0:25)

Em xin chào Cô ạ. Em là Đỗ Trung Kiên, mã sinh viên 23020085. Hôm nay em xin báo cáo khảo sát tài liệu lần đầu cho đề tài: "Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration" — truy xuất tăng cường sinh xuyên ngôn ngữ đáng tin cậy cho thuyết minh du lịch đa ngôn ngữ.

Bài báo cáo xoay quanh ba trụ cột nối tiếp nhau: Cross-lingual Retrieval, Evidence Alignment và Conflict Detection. Em xin bắt đầu ạ.

### Slide 02 — Mục tiêu báo cáo
> `[Slide 02 | Thời lượng: ~0p 38g | Trọng tâm: 3 mục tiêu & lộ trình 4 phần]` · **125 tiếng** (~0:38)

Thưa Cô, báo cáo có ba mục tiêu: một là phân tích sâu kiến trúc, ưu điểm và giới hạn của các phương pháp thuộc ba trụ cột; hai là rà soát bộ dữ liệu, benchmark công khai và độ phủ Wikimedia để đề xuất 6–8 ngôn ngữ; ba là đề xuất pipeline thống nhất và kế hoạch đánh giá cho đề cương sắp tới.

Nội dung gồm bốn phần: Phần 0 về động lực và phân tích từng trụ cột; Phần 1 đi sâu vào các mô hình; Phần 2 khảo sát dữ liệu và ngôn ngữ; Phần 3 là đối chiếu thiết kế, kiến trúc đề xuất và Demo. Biểu đồ thực nghiệm chi tiết em đặt ở Phụ lục phía sau ạ.

### Slide 03 — Tại sao cần Cross-lingual Tourism RAG
> `[Slide 03 | Thời lượng: ~1p 05g | Trọng tâm: Động lực thực tế & ca Văn Miếu]` · **211 tiếng** (~1:05)

Thưa Cô, động lực đề tài đến từ sự phân mảnh tri thức văn hóa – du lịch giữa các ngôn ngữ: chi tiết lịch sử, kiến trúc thường đầy đủ nhất bằng ngôn ngữ bản địa. Nếu dùng RAG đơn ngữ (monoRAG), du khách quốc tế sẽ bỏ sót tư liệu gốc; còn dịch câu hỏi sang tiếng Anh (tRAG) vẫn bỏ qua nguồn bản địa và dễ dịch sai tên riêng văn hóa.

Ví dụ thực tế trên Wikimedia ngày 20 tháng 12 về Văn Miếu – Quốc Tử Giám cho thấy rõ ba vấn đề. Thứ nhất, dung lượng chênh mạnh: Wikipedia tiếng Việt 58,2 KB, tiếng Anh 20 KB, tiếng Nhật chỉ 16,7 KB. Thứ hai, Wikivoyage tiếng Anh (cập nhật tháng 4/2020) ghi "somewhat similar" với Khúc Phụ và vé 30.000 đồng, trong khi Wikipedia tiếng Việt khẳng định chỉ giống tên gọi. Thứ ba, ngay trong bài tiếng Việt bản 15/12/2026 có mâu thuẫn nội tại: mục Khu Thái Học ghi phá hủy đầu năm 1947, còn Đền Khải Thánh ghi năm 1946. Vì vậy, ba trụ cột phải nối thành một quy trình khép kín: tìm đủ nguồn đa ngữ, đối chiếu gắn trích dẫn, rồi cảnh báo mâu thuẫn trước khi thuyết minh.

### Slide 05 — Cross-lingual Retrieval: thách thức
> `[Slide 05 | Thời lượng: ~0p 50g | Trọng tâm: Trụ cột 1 — thách thức & 4 hướng]` · **163 tiếng** (~0:50)

Ở Slide 05 là Trụ cột 1 — Cross-lingual Retrieval: tìm đúng bằng chứng khi ngôn ngữ câu hỏi khác tài liệu gốc. Có bốn thách thức thực tế: thiên vị ngôn ngữ khiến tiếng Anh lấn át nguồn bản địa; lỗi dịch tên riêng và thuật ngữ văn hóa; mô hình rối hoặc lạc ngôn ngữ khi đọc ngữ cảnh trộn nhiều thứ tiếng; và độ phủ tìm kiếm cao chưa bảo đảm câu trả lời đúng.

Nhìn sang bảng bốn hướng tiếp cận: đơn ngữ thì thiếu nguồn bản địa; dịch câu hỏi thì lệ thuộc máy dịch; tìm chung không gian vector đỡ lỗi dịch nhưng độ căn chỉnh không đều; còn cân bằng ngôn ngữ hoặc dịch bằng chứng tăng độ phủ nhưng tốn chi phí và làm lộ thêm mâu thuẫn. Vì vậy, hệ thống cần kết hợp khớp ngữ nghĩa với tên riêng, cân bằng nguồn bản địa và đánh giá tách theo từng cặp ngôn ngữ.

### Slide 06 — Evidence Alignment: căn chỉnh
> `[Slide 06 | Thời lượng: ~0p 53g | Trọng tâm: Trụ cột 2 — vai trò A/B & nguyên tắc]` · **172 tiếng** (~0:53)

Sang Trụ cột 2 — Evidence Alignment, em tách rõ hai vai trò. Vai trò A diễn ra trước khi sinh: gióng hàng mệnh đề giữa nhiều tài liệu khác ngôn ngữ để biết ý nào trùng khớp, thiếu hay lệch. Vai trò B diễn ra khi sinh và hậu kiểm: nối từng câu thuyết minh với đúng đoạn bằng chứng ngắn tương ứng.

Bốn thách thức chính gồm trích dẫn quá thô ở cả bài dài; khác biệt giữa "trích dẫn có vẻ đúng" và nguồn thực sự tạo câu trả lời; câu ghép nhiều sự kiện che giấu một chi tiết sai; và thiếu công cụ kiểm chứng đa ngôn ngữ. Do đó, cần chọn đoạn ngắn trước khi sinh, khử nhiễu lặp tên địa danh, tách sự kiện kiểm chứng được khỏi lời dẫn xã giao, và từ chối khi thiếu dữ liệu. Lưu ý rằng kiểm chứng nhị phân gộp cả mâu thuẫn lẫn thiếu thông tin về nhãn sai, nên không thay thế được Trụ cột 3.

### Slide 07 — Conflict Detection: phân loại
> `[Slide 07 | Thời lượng: ~0p 49g | Trọng tâm: Trụ cột 3 — phân loại, cạm bẫy & nguyên tắc]` · **160 tiếng** (~0:49)

Ở Trụ cột 3 — Conflict Detection, cần phân biệt xung đột giữa các nguồn (tường minh, nội tại, hoặc có điều kiện), xung đột giữa nguồn với trí nhớ mô hình, và tách "khác biệt hợp lý" (khác thời điểm cập nhật, phạm vi, trùng tên) khỏi mâu thuẫn sai sự thật.

Bốn cạm bẫy phổ biến là: hỏi thẳng mô hình gây bắt lỗi nhầm cao; bộ kiểm tra bảo thủ bỏ sót mâu thuẫn ẩn; so mọi cặp trực tiếp tăng bình phương chi phí; và suy luận tự do không khung bước dễ chọn bừa một phía. Vì vậy, cần tách ba khâu phát hiện – phân loại nguyên nhân – cách trình bày; không lấy số đông xóa nguồn thiểu số bản địa, mà giữ minh bạch hai góc nhìn kèm mốc thời gian. Nói gọn lại, mô hình suy luận ngôn ngữ chỉ gắn cờ nghi ngờ, không tự làm trọng tài sự thật.

### Slide 08 — Danh mục 9 bài báo
> `[Slide 08 | Thời lượng: ~0p 28g | Trọng tâm: Danh mục 9 công trình 3+3+3]` · **91 tiếng** (~0:28)

Từ ba trụ cột trên, em chọn 9 bài báo đề xuất mô hình và phương pháp, chia đều 3–3–3: nhóm Truy xuất gồm BGE-M3, LAURA, CrossRAG; nhóm Gắn nguồn và Kiểm chứng gồm Attribute First, MiniCheck, STEMF; nhóm Đối chiếu và Xung đột gồm InfoGap, FaithfulRAG, MADAM-RAG.

Bảng có sẵn link trực tiếp tới bài báo và mã nguồn; riêng LAURA và CrossRAG chưa thấy kho code kèm theo. Em đang ẩn hai slide MADAM-RAG cho gọn thời lượng, nhưng vẫn có đủ ghi chú nếu Cô muốn mở ạ.

### Slide 09 — BGE-M3 (1/2)
> `[Slide 09 | Thời lượng: ~0p 34g | Trọng tâm: M1 (1/2) — Kiến trúc 3 chữ M]` · **111 tiếng** (~0:34)

Bài đầu tiên là BGE-M3 (Findings ACL 2024). Trên sơ đồ gốc, tác giả khởi tạo từ XLM-RoBERTa-Large (568M), mở rộng ngữ cảnh lên 8.192 token nhờ RetroMAE, và xuất ba biểu diễn trong một lượt chạy: Dense từ token CLS bắt ngữ nghĩa xuyên ngữ, Sparse học trọng số từ kiểu BM25 giữ chuẩn tên riêng, và Multi-vector tương tác muộn kiểu ColBERT.

Điểm nổi bật là tự chưng cất SKD — lấy tổng điểm ba nhánh làm tín hiệu thầy tránh xung đột tối ưu — kèm MCLS đọc tài liệu dài không cần train lại và Split-batch tăng kích thước batch ở 8.192 token lên hơn 20 lần.

### Slide 10 — BGE-M3 (2/2)
> `[Slide 10 | Thời lượng: ~1p 06g | Trọng tâm: M1 (2/2) — Kết quả, ưu/nhược & rút ra]` · **215 tiếng** (~1:06)

BGE-M3 là mô hình embedding đa ngôn ngữ hơn 100 ngôn ngữ, ngữ cảnh 8.192 token, tích hợp Dense, Sparse và Multi-vector trên một encoder nhờ tự chưng cất tri thức. Đối chiếu BM25, mDPR, mE5-large, E5-mistral-7b và OpenAI text-embedding-3-large, bản kết hợp đạt MIRACL nDCG@10 là 71,5; MKQA Recall@100 trung bình 75,5 (tiếng Việt 76,9, vượt OpenAI-3 là 71,1); MLDR tài liệu dài 65,0 và NarrativeQA 61,7. Ablation cho thấy bỏ SKD làm Sparse giảm 17,2 điểm (53,9 xuống 36,7), còn bật MCLS giúp MLDR tăng 41,2 lên 45,0.

Ưu điểm là phủ rộng, có tiếng Việt, đọc tốt bài lịch sử dài và mở hoàn toàn cả code lẫn MLDR. Hạn chế gồm bốn điểm: Multi-vector rất nặng nên chỉ xếp hạng lại top-200; Sparse yếu khi khác hệ chữ; bộ tách từ XLM-RoBERTa ít hơn Lucene 37% token riêng biệt nên M3-Sparse (62,2) chưa vượt BM25 (64,1); và dữ liệu không nhãn lệch về Anh (43,9%) và Trung (20,5%). Chưa kể, BGE-M3 vẫn chỉ tối ưu độ tương đồng bề mặt nên không xử lý được thiên vị ngôn ngữ hay mâu thuẫn giữa các nguồn. Vì vậy, em chọn BGE-M3 Hybrid Dense cộng Sparse làm retriever tầng một rồi bổ sung các tầng khử thiên vị và đối chiếu phía sau.

### Slide 11 — LAURA (1/2)
> `[Slide 11 | Thời lượng: ~0p 37g | Trọng tâm: M2 (1/2) — Thiên vị & quy trình 2 giai đoạn]` · **119 tiếng** (~0:37)

LAURA (ACL 2026) chỉ ra dù bộ truy xuất đã tìm được tài liệu đúng ở nhiều ngôn ngữ, reranker phổ biến vẫn dồn hơn 70% top-5 vào tiếng Anh và ngôn ngữ hỏi. Mức cận trên Oracle khi xếp hạng riêng từng ngôn ngữ cao hơn 14,7 đến 16,5 điểm, trong khi tương quan Pearson của điểm rerank gốc dưới 0,2.

Hình 4 mô tả hai giai đoạn tạo nhãn không cần dịch máy: Stage 1 chia top-100 BGE-M3 theo từng ngôn ngữ, lấy top-5 mỗi nhóm và lọc cân bằng qua 4 LLM; Stage 2 chấm độ hữu ích từng tài liệu, giữ ngưỡng ≥0,8 để tinh chỉnh Listwise và đề xuất độ đo công bằng PEER.

### Slide 12 — LAURA (2/2)
> `[Slide 12 | Thời lượng: ~1p 07g | Trọng tâm: M2 (2/2) — Kết quả, hạn chế & Stage 1]` · **217 tiếng** (~1:07)

LAURA là phương pháp khử thiên vị ngôn ngữ cho reranker bằng lọc cân bằng từng ngôn ngữ và huấn luyện theo độ hữu ích đối với câu trả lời. Trên MKQA giao KILT NQ (2.700 câu test, 13 ngôn ngữ), so với Self-Training và mMARCO, BGE-Reranker cộng LAURA tăng P@5 từ 0,3400 lên 0,3830, NDCG@5 từ 0,4666 lên 0,5531 và PEER từ 0,5941 lên 0,6627. Khoảng cách JS so với Oracle giảm hơn nửa (0,203 xuống 0,090), KL giảm 0,186 xuống 0,041; tương quan Pearson tăng 25% trên BGE và 108% trên Qwen3. Bỏ Stage 2 khiến nhãn dương giả làm giảm hiệu quả rõ rệt.

Ưu điểm là chẩn đoán thuyết phục thiên vị ở reranker, không lệ thuộc dịch máy và khái quát tốt trên cả encoder lẫn LLM. Hạn chế là vẫn cách Oracle 13–14 điểm (49,9 và 47,7 so với 63,6 và 61,3); cải thiện mạnh ở nhóm châu Âu nhưng yếu ở Nhật, Trung và chưa có tiếng Việt; chi phí gọi 4 LLM tạo nhãn cao; mới đo câu trả lời ngắn bằng 3-gram recall và chưa kèm mã nguồn. Vì vậy, bài học thực tế nhất em rút ra là kế thừa ý tưởng phân nhóm ngôn ngữ ở Stage 1 không cần train lại cùng độ đo PEER.

### Slide 13 — CrossRAG & MultiRAG (1/2)
> `[Slide 13 | Thời lượng: ~0p 30g | Trọng tâm: M3 (1/2) — 4 pipeline & lỗi dịch câu hỏi]` · **97 tiếng** (~0:30)

CrossRAG và MultiRAG (Findings EACL 2026) so sánh bốn kiến trúc trên Hình 1: monoRAG tìm cùng ngôn ngữ; tRAG dịch câu hỏi sang tiếng Anh — dễ hỏng tên riêng, như tác phẩm "Campanita del lugar" của Mozart bị dịch nhầm thành Tinkerbell; MultiRAG tìm đa ngữ trực tiếp rồi đưa ngữ cảnh pha trộn vào LLM.

Do LLM dễ bỏ sót ý hoặc lạc ngôn ngữ khi đọc ngữ cảnh trộn, CrossRAG giữ bước tìm đa ngữ nhưng dịch top-5 tài liệu về tiếng Anh trước khi sinh theo ngôn ngữ gốc của câu hỏi.

### Slide 14 — CrossRAG & MultiRAG (2/2)
> `[Slide 14 | Thời lượng: ~1p 08g | Trọng tâm: M3 (2/2) — So sánh LR & đánh đổi dịch]` · **221 tiếng** (~1:08)

CrossRAG là kiến trúc RAG đa ngôn ngữ truy xuất trên toàn kho rồi dịch top tài liệu về tiếng Anh trước khi sinh theo ngôn ngữ câu hỏi. Trên MKQA (12 ngôn ngữ), MLQA (7 ngôn ngữ, có tiếng Việt) và XOR-TyDi QA (8 ngôn ngữ) qua GPT-4o, Command-R-35B và Llama-3-8B, thứ tự hoàn toàn nhất quán: No-RAG thấp nhất, kế đến tRAG và monoRAG, rồi MultiRAG và cao nhất là CrossRAG. Mức tăng so với MultiRAG đạt trung bình 2,2–3,5 điểm, riêng nhóm ít tài nguyên tăng 3,7–5,0 điểm (XOR-TyDi tới 7,1); giữ đúng ngôn ngữ 86–100% và ổn định hơn khi xáo trộn thứ tự (55,1 xuống 53,8 so với 50,6 xuống 45,2).

Ưu điểm là chỉ rõ lỗi đọc ngữ cảnh trộn mà không cần huấn luyện lại LLM và có thực nghiệm tiếng Việt. Hạn chế là dịch cả top-5 tài liệu tăng độ trễ và chi phí (GPT-4o dịch tốt hơn Google Translate nhưng đắt hơn); dịch thô bài du lịch dễ làm mất sắc thái tên riêng, món ăn, lễ hội; chưa xử lý mâu thuẫn và nguồn tiếng Anh vẫn chiếm 32,2% trên truy vấn Việt. Do đó, em đặt monoRAG, MultiRAG và CrossRAG làm baseline đối chứng trực tiếp, giữ văn bản gốc để trích dẫn thay vì mặc định dịch hết.

### Slide 15 — Attribute First, then Generate (1/2)
> `[Slide 15 | Thời lượng: ~0p 30g | Trọng tâm: M4 (1/2) — Quy trình 3 bước đảo ngược]` · **96 tiếng** (~0:30)

Chuyển sang nhóm Gắn nguồn và Kiểm chứng, Attribute First, then Generate (ACL 2024) đảo ngược quy trình sinh trích dẫn thành ba bước ở Hình 2 thay vì sinh xong mới gắn nguồn sau.

Content Selection chọn trước các đoạn ngắn nguyên văn liên quan; Sentence-level Planning gom thành từng cụm ứng với mỗi câu; cuối cùng sinh từng câu lần lượt có truyền câu trước để giữ mạch lạc nhưng khóa chặt bằng chứng ở cụm hiện tại. Triển khai được cả với Gemini prompting (ICL-CoT) lẫn fine-tune PRIMERA 447M kèm ràng buộc n-gram.

### Slide 16 — Attribute First, then Generate (2/2)
> `[Slide 16 | Thời lượng: ~1p 09g | Trọng tâm: M4 (2/2) — Ngắn ~45× & rào cản xuyên ngữ]` · **223 tiếng** (~1:09)

Attribute First, then Generate đảo ngược quy trình sinh có trích dẫn: chọn trước đoạn bằng chứng ngắn nguyên văn, lập kế hoạch theo từng câu rồi mới sinh câu kèm nguồn cục bộ. Đánh giá trên tóm tắt đa văn bản MDS và hỏi đáp dài LFQA tiếng Anh, bản CoT vượt rõ ALCE và hậu kiểm kiểu RARR. Trên LFQA, ROUGE-L tăng 35,2 lên 38,6; AutoAIS tăng 49,8% lên 89,3%; câu không nguồn giảm 26,9% về 0%; và độ dài trích dẫn rút từ 2.153 xuống 48 token (ngắn hơn ~45 lần). Đánh giá người dùng giảm 53% thời gian kiểm chứng trên MDS (47 xuống 22 giây) và 41% trên LFQA (59 xuống 35 giây).

Điểm mạnh là giúp người đọc xác thực nhanh mà vẫn giữ mạch văn trôi chảy nhờ truyền câu tiền tố (cải thiện liên kết khoảng 30% số câu). Hạn chế gồm gọi nhiều bước nối tiếp tốn hơn 10 nghìn input token và độ trễ gần 18 giây trên LFQA; lỗi bỏ sót bước đầu dễ lan truyền; yêu cầu copy nguyên văn và ràng buộc n-gram không áp thẳng sang xuyên ngôn ngữ; và chưa kiểm tra xung đột giữa hai nguồn. Do đó, em kế thừa khung Select – Verify – Narrate nhưng thay copy nguyên văn bằng gióng hàng xuyên ngữ.

### Slide 17 — MiniCheck (1/2)
> `[Slide 17 | Thời lượng: ~0p 31g | Trọng tâm: M5 (1/2) — Dữ liệu tương phản C2D/D2C]` · **102 tiếng** (~0:31)

MiniCheck (EMNLP 2024) giải bài toán chi phí kiểm chứng độ trung thực: LLM lớn chính xác nhưng quá đắt, còn mô hình nhỏ cũ yếu khi kết hợp nhiều câu.

Tác giả tạo hai bộ dữ liệu tương phản tổng hợp: C2D (hơn 7 nghìn mẫu, mở rộng fact thành cặp câu phụ thuộc rồi bỏ ý tạo mẫu âm) và D2C (7,3 nghìn mẫu đi từ tin tức thật). Cộng thêm 21 nghìn mẫu ANLI, ba mô hình 355M–770M chấm thẳng cặp tài liệu – câu với ngưỡng cố định 0,5 mà không cần tách mệnh đề lúc suy luận.

### Slide 18 — MiniCheck (2/2)
> `[Slide 18 | Thời lượng: ~1p 06g | Trọng tâm: M5 (2/2) — Rẻ >400× & Footnote 2]` · **214 tiếng** (~1:06)

MiniCheck là bộ kiểm chứng độ trung thực cấp câu gọn nhẹ 355M–770M tham số, huấn luyện trên 35 nghìn mẫu tương phản tổng hợp để tiệm cận GPT-4 với chi phí thấp. Trên benchmark LLM-AGGREFACT (13 nghìn mẫu test từ 10 bộ), MiniCheck-FT5 đạt 74,7% BAcc không cần tune ngưỡng, vượt AlignScore (70,4% dù train 4,7 triệu mẫu) và SummaC-ZS (67,9%). Đặc biệt, chi phí chỉ 0,24 USD — ngang Claude-3 Opus (74,1%, 165 USD) và sát GPT-4 (75,3%, 107 USD), rẻ hơn >400 lần. Mục 7 cũng chỉ ra tách mệnh đề nguyên tử trước khi chấm không cải thiện MiniCheck-FT5 mà đội chi phí GPT-4 gấp đôi.

Ưu điểm là gọn nhẹ, ổn định ngưỡng cố định 0,5 (chỉ giảm 0,4% khi bỏ tune ngưỡng, trong khi SummaC-CV giảm 9,2%) và mở hoàn toàn giấy phép MIT. Hạn chế gồm chỉ hỗ trợ tiếng Anh; đầu ra nhị phân 0/1 không giải thích vị trí lỗi; mới chấm cặp đơn một tài liệu – một câu; và ở Chú thích 2 chủ động gộp cả mâu thuẫn lẫn thiếu thông tin về nhãn 0. Vì vậy, em chỉ dùng MiniCheck làm baseline tiếng Anh và tách riêng mô-đun phát hiện xung đột thay vì trông chờ bộ kiểm chứng nhị phân.

### Slide 19 — STEMF (1/2)
> `[Slide 19 | Thời lượng: ~0p 33g | Trọng tâm: M6 (1/2) — Tự huấn luyện & LoRA tầng giữa]` · **106 tiếng** (~0:33)

STEMF (Findings EACL 2026) là khung tự huấn luyện bộ đánh giá độ trung thực đa ngôn ngữ không cần nhãn người qua vòng lặp ba bước ở Hình 1.

Mỗi vòng lấy 1.000 bài WikiLingua và dùng Indirect Corruption (sửa tài liệu gốc cho mâu thuẫn rồi tóm tắt lại để lỗi tự nhiên hơn). Mô hình tự sinh lời giải thích JSON kèm 9 loại lỗi FineSurE, chỉ giữ mẫu đoán khớp nhãn thật. Sau đó đóng băng 25% tầng đầu và 25% tầng cuối, chỉ tinh chỉnh LoRA 50% tầng giữa để tiết kiệm bộ nhớ và giữ năng lực đa ngữ gốc.

### Slide 20 — STEMF (2/2)
> `[Slide 20 | Thời lượng: ~1p 00g | Trọng tâm: M6 (2/2) — Đối lập CrossRAG vs STEMF]` · **196 tiếng** (~1:00)

STEMF tự huấn luyện bộ đánh giá độ trung thực đa ngôn ngữ không nhãn người nhờ làm sai tài liệu, tự lọc lời giải thích và LoRA 50% tầng giữa. Trên MEMERAG, mFACE và FRANK, gemma-2-9b cộng STEMF đạt 78,5% và Qwen2.5-7B cộng STEMF đạt 77,4% BAcc, vượt Bespoke-MiniCheck-7B (76,1%) và sát Qwen2.5-72B (80,0%). LoRA tầng giữa hội tụ ngay vòng đầu, ngang full LoRA nhưng giảm nửa bộ nhớ adapter.

Có hai phát hiện thực nghiệm rất đắt giá: chỉ train tổng hợp tiếng Anh chuyển giao đa ngữ tốt hơn (+7,8%) so với trộn 7 ngôn ngữ (+6,2%); ngay cả thay 50% nhãn FRANK thật cũng không vượt bản thuần tổng hợp. Trái ngược CrossRAG, dịch sang tiếng Anh trước khi kiểm chứng lại giảm 1,5–5,4% BAcc ở 8/9 cấu hình Đức, Tây Ban Nha, Pháp (chỉ giúp Hindi yếu). Hạn chế là phụ thuộc năng lực mô hình nền (Qwen2.5-3B bị giảm mạnh tiếng Đức), suy luận 7B–9B chậm hơn MiniCheck, chỉ chấm cùng ngôn ngữ và thiếu tiếng Việt hay Đông Á. Em tách bạch tác vụ dịch và dùng chuẩn 9 lỗi FineSurE để hậu kiểm đa ngữ trực tiếp.

### Slide 21 — InfoGap (1/2)
> `[Slide 21 | Thời lượng: ~0p 37g | Trọng tâm: M7 (1/2) — Khử hubness & X-FACTMATCH]` · **119 tiếng** (~0:37)

Sang nhóm Đối chiếu và Xung đột, InfoGap (EMNLP 2024) kiểm tra có định hướng xem bài ngôn ngữ F có bao hàm từng sự kiện của bài E hay không qua hai bước ở Hình 2.

Mô hình tách cả đoạn văn thành mệnh đề nguyên tử để giữ đồng tham chiếu, nhúng LaBSE rồi lọc cấp đoạn kiểu ColBERT MaxSim. Điểm lõi là hiệu chỉnh khử hubness: trừ khoảng cách cosine cho điểm gần trung bình của mệnh đề đích — rất hợp bài du lịch khi nhiều câu lặp cùng tên địa danh. Sau đó X-FACTMATCH kiểm định bao hàm kèm 2 mệnh đề trước, và chưng cất sang flan-t5-large hoặc mt5-large để giảm chi phí.

### Slide 22 — InfoGap (2/2)
> `[Slide 22 | Thời lượng: ~1p 02g | Trọng tâm: M7 (2/2) — Cảnh báo NLI thuần & hướng nâng cấp]` · **203 tiếng** (~1:02)

InfoGap đối chiếu bài viết đa ngôn ngữ qua hai bước: tách mệnh đề nguyên tử, gióng hàng khử hubness rồi kiểm định bao hàm kèm ngữ cảnh. Trên LGBTBioCorpus (2.700 cặp EN/FR/RU, Cohen's kappa 0,71 và 0,78), cặp X-FACTALIGN cộng X-FACTMATCH đạt 0,78–0,90 F1 và thấy rõ hiệu ứng "local heroes" (độ phủ cao hơn hẳn ở ngôn ngữ bản địa). Ngược lại, đưa NLI thuần (nli-roberta-base) tự ghép cặp trên toàn bài dài chỉ đạt 0,27–0,52 F1, thua đoán ngẫu nhiên ở 3/4 chiều.

Ưu điểm là căn chỉnh mịn từng sự kiện, khử hubness gọn nhẹ tránh ghép nhầm khi nhiều câu lặp cùng tên địa danh, và chưng cất sang flan-t5/mt5-large giữ sát GPT-4 (0,88 Micro-F1; lưu ý flan-t5 vỡ trên chữ Cyrillic nên phải đổi sang mt5-large). Hạn chế là X-FACTMATCH mới phân biệt "có hoặc thiếu", chưa tìm "mâu thuẫn" nên khác niên đại vẫn bị tính là thiếu; chưa có ablation riêng cho khử hubness; mẫu gán tay còn nhỏ và bản gốc GPT-4 tốn >100 nghìn token mỗi bài dài. Vì vậy, em chỉ dùng InfoGap làm bước căn chỉnh nguồn – nguồn trước khi phân loại 3 nhãn có Contradictory bằng NLI đa ngữ.

### Slide 23 — FaithfulRAG (1/2)
> `[Slide 23 | Thời lượng: ~0p 33g | Trọng tâm: M8 (1/2) — Cân bằng 2 lỗi & Self-Think 4 bước]` · **107 tiếng** (~0:33)

FaithfulRAG (ACL 2025) giải quyết xung đột giữa ngữ cảnh truy xuất và trí nhớ tham số — nguyên nhân làm độ chính xác giảm 9,7–29,9%. Các cách ép bám ngữ cảnh cũ giảm lỗi bảo thủ (Over-confidence) nhưng lại làm tăng vọt lỗi hiểu sai ngữ cảnh (Incorrect-match).

FaithfulRAG hoạt động không cần train lại qua ba mô-đun ở Hình 3: Self-Fact Mining trích trí nhớ nội tại thành mệnh đề; Contextual Knowledge Alignment căn chỉnh cosine với từng chunk nguồn; và Self-Think đi qua đúng khung bốn bước cố định: phân tích sự kiện, khớp phương án, kiểm tra ngữ cảnh và xác minh cuối.

### Slide 24 — FaithfulRAG (2/2)
> `[Slide 24 | Thời lượng: ~1p 03g | Trọng tâm: M8 (2/2) — Cảnh báo Naive CoT −17,1 điểm]` · **205 tiếng** (~1:03)

FaithfulRAG xử lý xung đột giữa ngữ cảnh và trí nhớ mô hình (không cần fine-tune) bằng cách trích xuất tri thức nội tại, căn chỉnh nguồn rồi suy luận 4 bước cố định. Trên 4 benchmark tiếng Anh (FaithEval, RealtimeQA, MuSiQue, SQuAD) qua nhiều LLM từ 3B đến 16B, Llama3.1-8B đạt trung bình 81,9%, giảm cả lỗi bảo thủ (-6,8%) lẫn hiểu sai ngữ cảnh (-1,6%) và vượt COIECD gần 10%. Trên tập không có xung đột, KRE bị giảm 13,8% vì từ chối nhầm, còn FaithfulRAG vẫn tăng nhẹ 1,3–1,4%. Đặc biệt, Bảng ablation 3 cho thấy bỏ Self-Fact Mining mất 22,2 điểm, còn thay Self-Think 4 bước bằng Naive CoT mất tới 17,1 điểm.

Ưu điểm là không cần train lại, tương thích API LLM và cân bằng cả hai dạng lỗi đối nghịch. Hạn chế gồm chưa xử lý xung đột giữa nhiều nguồn đa ngôn ngữ (Inter-Context); dễ thiếu hoặc sai khi địa danh ít phổ biến không có trong trí nhớ LLM; nhiều bước gọi nối tiếp tăng độ trễ; và dữ liệu lẫn all-MiniLM-L6-v2 đều nghiêng tiếng Anh. Từ đó, em kế thừa khung 4 bước cố định thay cho suy luận tự do ở tầng xác minh.

### Slide 25 — MADAM-RAG (1/2) *(đang ẩn trong `v7.pptx`)*
> `[SLIDE ĐANG ẨN — Mở lại khi trình bày M9 hoặc Q&A | ~0p 32g | M9 (1/2) — Đa tác tử (dùng khi bỏ ẩn / Q&A)]` · **105 tiếng** (~0:32)

MADAM-RAG (COLM 2025) xử lý tình huống khó khi câu hỏi mơ hồ (cần giữ mọi đáp án đúng), nguồn sai lệch và nhiễu xuất hiện đồng thời. Gộp hết tài liệu vào một prompt khiến LLM thiên vị vị trí, tần suất và làm mất đáp án thiểu số đúng.

Như ví dụ Michael Jordan ở Hình 2, mỗi tài liệu được giao cho một agent độc lập đọc; sau đó bộ Tổng hợp (Aggregator) xáo trộn thứ tự và tranh luận tối đa 3 vòng, dừng sớm khi đáp án hội tụ để giữ các góc nhìn hợp lệ và loại nguồn bịa.

### Slide 26 — MADAM-RAG (2/2) *(đang ẩn trong `v7.pptx`)*
> `[SLIDE ĐANG ẨN — Mở lại khi trình bày M9 hoặc Q&A | ~1p 01g | M9 (2/2) — RAMDocs & chi phí (dùng khi bỏ ẩn / Q&A)]` · **197 tiếng** (~1:01)

MADAM-RAG giao mỗi tài liệu cho một agent độc lập, tranh luận nhiều vòng và tổng hợp qua Aggregator để xử lý xung đột đa tài liệu. Kèm theo là bộ RAMDocs công khai giấy phép MIT (500 truy vấn trộn mơ hồ, sai lệch, nhiễu; TB 5,53 tài liệu/câu). Trên Llama-3.3-70B, mô hình đạt EM 43,1 (FaithEval), 58,2 (AmbigDocs) và 34,4 (RAMDocs), vượt Astute RAG 11,4% trên AmbigDocs; còn Qwen2.5-72B đạt 57,7 FaithEval. Riêng Aggregator nâng vòng 1 RAMDocs từ 30,0 lên 37,8 Acc (F1 59,8 lên 68,6); khi lệch tần suất hay khi tiêm 1–3 tài liệu sai khiến Prompt-based và Astute RAG giảm tới 46%, MADAM-RAG ổn định nhất.

Ưu điểm là giải đúng bài toán Inter-Context và bảo vệ nguồn thiểu số hợp lệ. Hạn chế gồm điểm RAMDocs còn thấp (34,4%); chi phí cực nặng (gấp 3,9 lần input token, gấp 12,3 lần output token, ~19–20 lượt gọi LLM/câu); ngầm dựa vào trí nhớ tham số nên khó với địa danh ít nổi; và mới chỉ thử tiếng Anh. Vì vậy, em không đưa debate nặng này vào Demo mà chỉ học tư duy tách nguồn độc lập và tham chiếu RAMDocs.

### Slide 27 — Tổng kết 9 nghiên cứu
> `[Slide 27 | Thời lượng: ~0p 32g | Trọng tâm: Tổng kết 3+3+3 & nối sang dữ liệu]` · **103 tiếng** (~0:32)

Slide 27 tổng kết cả 9 công trình theo đúng ba nhóm và nối thành một mạch pipeline: BGE-M3 làm nền Hybrid, LAURA cân bằng ngôn ngữ ở reranker, CrossRAG làm baseline dịch tiếng Anh; Attribute First định khung chọn bằng chứng trước khi sinh, MiniCheck là mốc tiếng Anh giá rẻ, STEMF cung cấp chuẩn 9 lỗi FineSurE đa ngữ; InfoGap khử hubness khi ghép cặp, FaithfulRAG giữ khung xác minh 4 bước, và MADAM-RAG gợi ý bảo vệ nguồn thiểu số.

Tiếp theo, em xin chuyển sang Phần 2 về tài nguyên dữ liệu công khai và chọn ngôn ngữ ạ.

### Slide 28 — Truy xuất và Hỏi đáp đa ngôn ngữ
> `[Slide 28 | Thời lượng: ~0p 38g | Trọng tâm: Phần 2.1 — Benchmarks Retrieval & QA]` · **123 tiếng** (~0:38)

Ở Phần 2.1 là 6 benchmark cho Truy xuất và Hỏi đáp đa ngôn ngữ. Hai bộ chính em chọn là MKQA (10.000 câu song song, 26 ngôn ngữ, có tiếng Việt, ghép KILT NQ theo LAURA) và BordIRLines (720 truy vấn, 49 ngôn ngữ, giấy phép MIT, có sẵn code BGE-M3 và nhãn góc nhìn để đo thiên lệch trích dẫn).

Ngoài ra em tham chiếu MIRACL/NoMIRACL (18 ngôn ngữ) cho chuẩn xếp hạng và biết từ chối khi thiếu bằng chứng; MLQA (có tiếng Việt) và XOR-TyDi QA để đối chiếu CrossRAG; cùng XRAG chống rò rỉ dữ liệu mới. Lưu ý tiếng Việt trong BordIRLines mới dừng ở 40 đoạn tranh chấp lãnh thổ, chưa đại diện miền du lịch.

### Slide 29 — Gắn nguồn, Độ trung thực và Phát hiện xung đột
> `[Slide 29 | Thời lượng: ~0p 39g | Trọng tâm: Phần 2.2 — Benchmarks Attribution & Conflict]` · **128 tiếng** (~0:39)

Phần 2.2 tổng hợp benchmark Gắn nguồn, Độ trung thực và Phát hiện xung đột. ALCE cung cấp chuẩn Citation Precision/Recall; LLM-AGGREFACT (13 nghìn mẫu) hiệu chuẩn MiniCheck; AttrScore hữu ích vì tách 3 nhãn có căn cứ, suy diễn quá mức và mâu thuẫn. Với kiểm chứng đa ngôn ngữ, em chọn MEMERAG (2.322 mẫu, 5 ngôn ngữ gán nhãn người cấp câu). Với phát hiện xung đột, em chọn WikiContradict — thu từ thẻ mâu thuẫn thật trên Wikipedia kèm cặp sạch đo tỷ lệ bắt lỗi nhầm — và giữ RAMDocs/FaithEval làm bộ bổ trợ.

Khoảng trống lộ rõ: hầu hết bộ kiểm thử xung đột đều chỉ tiếng Anh; ngay cả MEMERAG vẫn chưa có tiếng Việt và chưa kiểm thử chéo ngôn ngữ.

### Slide 30 — Tập dữ liệu Văn hóa – Du lịch
> `[Slide 30 | Thời lượng: ~0p 42g | Trọng tâm: Phần 2.3 — Dữ liệu Du lịch – Văn hóa]` · **135 tiếng** (~0:42)

Ở Phần 2.3 về miền Văn hóa – Du lịch, M4-RAG (hơn 80 nghìn cặp VQA, 42 ngôn ngữ) thiên về ảnh – chữ trắc nghiệm và thiếu tiếng Việt; em chỉ học cách tách đoạn Wikipedia theo đề mục và bằng chứng ngữ cảnh ngoài tiếng Anh làm giảm điểm tới 32,4%. SynthTRIPs làm mẫu quy trình lấy địa điểm từ Wikivoyage và cho thấy đánh đổi phong cách với bám ràng buộc, nhưng chỉ tiếng Anh. CulturalGround (Apache-2.0, có tiếng Việt) hợp làm danh sách hạt giống di sản.

Tóm lại, chưa có tập văn bản công khai nào vừa phủ 6–8 ngôn ngữ có tiếng Việt, vừa có nhãn gắn nguồn và mâu thuẫn cho du lịch. Nên xương sống dữ liệu sẽ là bộ ba mở Wikipedia, Wikidata QID và Wikivoyage.

### Slide 31 — Kho tri thức mở Wikimedia
> `[Slide 31 | Thời lượng: ~0p 48g | Trọng tâm: Phần 2.4 — Wikimedia & chọn 7 hay 8 ngôn ngữ]` · **157 tiếng** (~0:48)

Slide 31 thống kê thực tế Wikimedia tháng 12/2026 trên 12 ngôn ngữ ứng viên cùng độ phủ benchmark. Wikipedia đạt 690 nghìn đến 7,3 triệu bài ở 11/12 ngôn ngữ và Wikidata QID nối chính xác cùng địa danh xuyên ngôn ngữ với giấy phép mở. Ngược lại, Wikivoyage thiếu hẳn tiếng Hàn, Ả Rập, Thái nên chỉ làm nguồn bổ trợ.

Em đề xuất hai phương án xin ý kiến Cô. Gợi ý 1 ưu tiên gồm 7 ngôn ngữ (Anh, Việt, Trung, Nhật, Hàn, Pháp, Đức): phủ 7/7 MKQA, 6/7 MIRACL và BordIRLines, 3/7 MEMERAG, mọi ngôn ngữ ≥690 nghìn bài Wikipedia và khớp sát khách du lịch tới Việt Nam. Gợi ý 2 mở rộng 8 ngôn ngữ (thêm Tây Ban Nha, Ả Rập, Thái; bỏ Hàn, Đức) để kiểm thử đa hệ chữ phải-sang-trái và không khoảng trắng, nhưng Ả Rập và Thái đều thiếu Wikivoyage và khó tự rà lỗi hơn.

### Slide 32 — Đối chiếu các hướng tiếp cận
> `[Slide 32 | Thời lượng: ~0p 29g | Trọng tâm: Phần 3.1 — Đối chiếu 5 nhóm & 3 nguyên tắc]` · **95 tiếng** (~0:29)

Ở Phần 3, em chỉ xin lướt nhanh định hướng sơ bộ để trao đổi và xin ý kiến Cô trước khi chốt đề cương. Slide 32 tóm lược 5 cặp đánh đổi chính vừa phân tích cùng 3 nguyên tắc em dự định bám theo: không mặc định dịch sang tiếng Anh cho mọi bước vì nó giúp hỏi đáp nhưng hại kiểm chứng; không trộn thô điểm reranker giữa các ngôn ngữ khác thang đo; và luôn hiển thị minh bạch hai nguồn kèm mốc thời gian thay vì tự xóa một phía.

### Slide 33 — Pipeline 4 bước thống nhất
> `[Slide 33 | Thời lượng: ~0p 40g | Trọng tâm: Phần 3.2 — Pipeline 4 bước, MVP & mở rộng]` · **130 tiếng** (~0:40)

Trên Slide 33 là bản phác thảo ban đầu của pipeline 4 bước nối ba trụ cột để Cô góp ý thêm. Bước 1 truy xuất bằng BGE-M3 và xếp hạng cân bằng ngôn ngữ theo ý tưởng LAURA Stage 1. Bước 2 căn chỉnh mệnh đề giữa các nguồn có khử hubness kiểu InfoGap. Bước 3 phát hiện xung đột 2 tầng bằng NLI đa ngữ hậu căn chỉnh kết hợp xác minh 4 bước kiểu Self-Think. Bước 4 sinh thuyết minh gắn trích dẫn cấp câu, cảnh báo mâu thuẫn kèm mốc thời gian và hậu kiểm theo chuẩn FineSurE.

Em tạm tách 4 bước này làm MVP bắt buộc; còn tinh chỉnh nhẹ mô-đun theo LAURA hay STEMF là hướng mở rộng nếu còn thời gian ạ.

### Slide 34 — So sánh 5 cấu hình đối chứng
> `[Slide 34 | Thời lượng: ~0p 44g | Trọng tâm: Phần 3.3 — 5 baselines, Demo Văn Miếu & lời kết]` · **143 tiếng** (~0:44)

Slide cuối tóm gọn kế hoạch đánh giá dự kiến và mô phỏng giao diện Demo. Em dự kiến so sánh 5 cấu hình từ B1 đến B4 và Ablation trên cả benchmark công khai lẫn dữ liệu du lịch Wikipedia cộng Wikivoyage, có đo thêm tỷ lệ bắt lỗi nhầm và độ trễ. Bên phải là minh họa ca Văn Miếu – Quốc Tử Giám khi du khách Nhật hỏi: hệ thống kéo nguồn Việt và Anh về thuyết minh bằng tiếng Nhật kèm trích dẫn, đồng thời cảnh báo hai điểm lệch đã nêu ở đầu bài.

Em xin kết thúc phần báo cáo khảo sát tại đây. Rất mong nhận được góp ý của Cô về phạm vi ngôn ngữ và hướng đề xuất để em hoàn thiện Đề cương chi tiết đúng hạn ạ. Em xin cảm ơn Cô.

---

## 3. Script Phụ lục Q&A (`A1–A8`, Slide 35–42)

### Slide 35 (Phụ lục A1) — Tổng hợp 5 bài báo Survey
> `[PHỤ LỤC A1 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 25g | Phụ lục A1 — 5 bài Survey nền tảng]` · **80 tiếng** (~0:25)

Phụ lục A1 tổng hợp 5 bài survey nền tảng (Q1 và A/A*): Huang và cộng sự (2025) tách ảo giác sự thật với trung thành; Pawar và cộng sự (2025) rà soát >300 bài thiên kiến văn hóa; Fan và cộng sự (2024) hệ thống hóa 4 giai đoạn RAG; Schreieder và cộng sự (2026) tổng hợp 134 công trình, 300 độ đo trích dẫn; và Xu và cộng sự (2024) chuẩn hóa 3 loại xung đột tri thức.

### Slide 36 (Phụ lục A2) — BordIRLines & WikiContradict
> `[PHỤ LỤC A2 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 21g | Phụ lục A2 — BordIRLines & WikiContradict]` · **69 tiếng** (~0:21)

Phụ lục A2 trực quan hóa hai dẫn chứng cho thiết kế đánh giá. Trên BordIRLines (2025), chế độ rel_langs tăng mạnh tính nhất quán so với qlang và BGE-M3 ưu tiên ngôn ngữ hỏi 1,64 lần. Trên WikiContradict (2024), ở cặp đã sửa sạch hết mâu thuẫn, hỏi thẳng GPT-4 bắt nhầm 56% và Llama-3-70B bắt nhầm 52% — lý do em bắt buộc đo False Positive Rate.

### Slide 37 (Phụ lục A3) — M4-RAG & SynthTRIPs
> `[PHỤ LỤC A3 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 19g | Phụ lục A3 — M4-RAG & SynthTRIPs]` · **61 tiếng** (~0:19)

Phụ lục A3 cho thấy hai lưu ý miền du lịch – văn hóa. Trên M4-RAG (2026), mô hình 27B–72B giảm nhẹ khi bật RAG (Inverse Scaling) và ngữ cảnh ngoài tiếng Anh giảm tới 32,4%. Trên SynthTRIPs (2025), ép phong cách 1-shot làm độ bám ràng buộc giảm từ 0,76 xuống 0,04 và gợi ý nơi phổ biến tới 77%.

### Slide 38 (Phụ lục A4) — BGE-M3 & LAURA
> `[PHỤ LỤC A4 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 16g | Phụ lục A4 — Biểu đồ BGE-M3 & LAURA]` · **53 tiếng** (~0:16)

Phụ lục A4 hiển thị biểu đồ số liệu cho BGE-M3 và LAURA. Bên trái tách riêng nDCG@10 và Recall@100: MIRACL 71,5, MKQA tiếng Việt 76,9, bỏ SKD làm Sparse giảm 17,2 điểm. Bên phải minh họa khoảng cách 14,7–16,5 điểm tới cận trên Oracle và việc LAURA giảm hơn nửa JS divergence.

### Slide 39 (Phụ lục A5) — CrossRAG & Attribute First
> `[PHỤ LỤC A5 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 15g | Phụ lục A5 — Biểu đồ CrossRAG & Attribute First]` · **49 tiếng** (~0:15)

Phụ lục A5 gồm biểu đồ CrossRAG (Bảng 14) với mức tăng 2,2–5,0 điểm character 3-gram recall so với MultiRAG trên 3 LLM; và Attribute First tách riêng trục AIS với thời gian kiểm chứng, giảm 53% trên MDS (47s → 22s) và 41% trên LFQA (59s → 35s).

### Slide 40 (Phụ lục A6) — MiniCheck & STEMF
> `[PHỤ LỤC A6 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 16g | Phụ lục A6 — Biểu đồ MiniCheck & STEMF]` · **51 tiếng** (~0:16)

Phụ lục A6 đặt sát hiệu năng và chi phí MiniCheck (74,7% BAcc chỉ tốn 0,24 USD so với GPT-4 là 75,3% tốn 107 USD). Bên phải là chênh lệch điểm STEMF trên MEMERAG khi dịch EN trừ chấm trực tiếp: giảm 1,5–5,4% BAcc ở 8/9 cấu hình DE, ES, FR.

### Slide 41 (Phụ lục A7) — InfoGap & FaithfulRAG
> `[PHỤ LỤC A7 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 16g | Phụ lục A7 — Biểu đồ InfoGap & FaithfulRAG]` · **52 tiếng** (~0:16)

Phụ lục A7 là cơ sở trực tiếp cho Bước 2 và Bước 3: InfoGap đạt 0,78–0,90 F1 trong khi NLI thuần thua đoán ngẫu nhiên ở 3/4 chiều; còn bảng ablation của FaithfulRAG cho thấy thay Self-Think 4 bước bằng Naive CoT mất 17,1 điểm và bỏ hẳn mất 22,2 điểm.

### Slide 42 (Phụ lục A8) — MADAM-RAG / RAMDocs
> `[PHỤ LỤC A8 — Mở khi Cô hỏi sâu / cần biểu đồ | ~0p 19g | Phụ lục A8 — MADAM-RAG / RAMDocs & chi phí]` · **61 tiếng** (~0:19)

Phụ lục A8 phân tích chi tiết MADAM-RAG trên RAMDocs: Aggregator nâng ngay vòng 1 từ 30,0 lên 37,8 Acc (F1 59,8 → 68,6) và chống chịu tốt trước tài liệu sai (lúc các baseline giảm 46%). Tuy nhiên, 5,53 tài liệu × 3 vòng tốn ~19–20 lượt gọi API/câu, nên em chỉ giữ RAMDocs làm bộ tham chiếu mở rộng.

---

## 4. Câu hỏi dự kiến từ Cô Hậu & Slide Phụ lục nên mở

1. **"Sao em không dịch thẳng hết sang tiếng Anh rồi dùng MiniCheck/GPT-4 kiểm tra cho gọn?"**
   - Trả lời ngắn: Dịch sang tiếng Anh giúp tổng hợp câu trả lời QA (`CrossRAG`), nhưng trên `MEMERAG` của `STEMF` dịch sang EN lại làm giảm 1,5–5,4% BAcc ở 8/9 cấu hình DE/ES/FR và làm mất sắc thái tên riêng du lịch. Mở **Phụ lục A5 (`S39`)** và **Phụ lục A6 (`S40`)**.
2. **"InfoGap đã kết luận NLI thuần kém (thua đoán ngẫu nhiên), sao Bước 3 em vẫn dùng NLI?"**
   - Trả lời ngắn: InfoGap thất bại khi bắt `nli-roberta-base` tự ghép cặp trên toàn bài dài. Trong pipeline đề xuất, Bước 2 đã thu hẹp đúng cặp mệnh đề bằng khử hubness nên NLI đa ngữ (`mDeBERTa-v3-xnli`) chỉ phân loại quan hệ trên cặp đã căn chỉnh, sau đó mới gọi xác minh 4 bước Self-Think. Mở **Phụ lục A7 (`S41`)**.
3. **"Vì sao không hỏi thẳng LLM xem hai tài liệu có mâu thuẫn không cho đơn giản?"**
   - Trả lời ngắn: Trên `WikiContradict`, hỏi thẳng GPT-4 bắt lỗi nhầm tới 56% và Llama-3-70B bắt nhầm 52% trên các cặp hoàn toàn thống nhất; còn dùng suy luận tự do Naive CoT làm mất 17,1 điểm theo ablation của `FaithfulRAG`. Mở **Phụ lục A2 (`S36`)** và **Phụ lục A7 (`S41`)**.
4. **"Sao em không triển khai luôn kiến trúc đa tác tử như MADAM-RAG?"**
   - Trả lời ngắn: MADAM-RAG tốt khi nhiều nguồn nhiễu/mơ hồ, nhưng tốn khoảng 19–20 lượt gọi API cho mỗi câu hỏi (gấp 12,3× output token), chưa hợp cho thuyết minh thời gian thực của một sinh viên. Em giữ nguyên lý xử lý độc lập từng nguồn và dùng `RAMDocs` làm bộ tham chiếu mở rộng. Mở **Phụ lục A8 (`S42`)** (hoặc bỏ ẩn `S25–S26`).

*(Ghi chú: 10 slide lưu trữ cũ `S04` và `S43–S51` vẫn giữ ẩn nguyên trạng trong file `.pptx`, chỉ cập nhật ghi chú lưu trữ để tránh nhầm lẫn với bản chính.)*
