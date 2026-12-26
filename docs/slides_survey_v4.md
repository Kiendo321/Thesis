# Kịch bản & Nội dung Đồng bộ — Báo cáo Khảo sát Lần 1 (`v4`)

> **Tệp trình chiếu đi kèm:** [`slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v4.pptx`](../slides/KLTN_BaoCaoKhaoSat_Lan1_DoTrungKien_v4.pptx) (25 slide: 14 slide chính + 11 phụ lục A1–A11)
> **Đề tài:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
> **Sinh viên thực hiện:** Đỗ Trung Kiên (`23020085` · `K68-IT1`, Khoa CNTT, VNU-UET)
> **Giảng viên hướng dẫn:** Cô Nguyễn Thị Hậu (Bộ môn Các Hệ thống Thông tin, VNU-UET)
> **Ngày báo cáo:** 20/12/2026

---

## 1. Hướng dẫn nhịp thời gian (15–18 phút)

| Nhóm slide | Chủ đề | Thời lượng gợi ý | Trọng tâm trình bày |
| :--- | :--- | :---: | :--- |
| **Slide 1–2** | Bìa & Mục tiêu buổi họp | ~1.5 phút | Chốt 3 mục tiêu, giới thiệu cấu trúc 14 slide chính + phụ lục A1–A11 |
| **Slide 3–4** | Bài toán thực tế & Danh mục 11 bài | ~2 phút | Ví dụ thật Văn Miếu (`Q1202019`), chuỗi 1 → 2 → 3, bảng 11 bài CORE A\*/A |
| **Slide 5–8** | Tổng hợp 4 nhánh & Ma trận khoảng trống | ~4–5 phút | Đi nhanh bảng, mỗi nhánh nhấn 1 bài học + 1 biểu đồ đắt nhất; chốt ranh giới kế thừa vs. trọng tâm |
| **Slide 9–10** | Public Datasets & Đề xuất 6–8 ngôn ngữ | ~3 phút | Khoảng trống tiếng Việt, thống kê Wikimedia, 2 phương án 7 vs. 8 ngôn ngữ |
| **Slide 11–12** | Kiến trúc MVP & Demo mô phỏng | ~3–4 phút | Phân tách MVP vs. mở rộng, 2 vai trò Trụ cột 2, Demo xuyên ngữ `ja ← vi/en/wv` |
| **Slide 13–14** | Lộ trình 16 tuần & Xin ý kiến Cô | ~2–3 phút | Đệm nghỉ Tết 02/2027, 4 rủi ro, 3 câu chuyên môn (kèm đề xuất sẵn) + 2 việc hành chính |
| **Phụ lục A1–A11** | Chi tiết từng bài báo | Theo câu hỏi | Chỉ mở ra khi Cô muốn đi sâu vào cơ chế hoặc bảng số liệu |

---

## 2. Nội dung & Kịch bản nói (Speaker Notes) — 14 Slide chính

### Slide 1 — Trang bìa
- **Chủ đề:** *Trustworthy Cross-lingual Retrieval-Augmented Generation for Multilingual Tourism Narration*
- **3 trụ cột (thứ tự nhất quán):** `1. Cross-lingual Retrieval` · `2. Evidence Alignment` · `3. Conflict Detection`
- **Kịch bản nói:**
  > Em chào cô ạ. Hôm nay em xin báo cáo kết quả khảo sát tài liệu lần 1 cho đề tài Trustworthy Cross-lingual RAG cho thuyết minh du lịch đa ngôn ngữ. Bộ slide gồm 14 trang trình bày chính để trao đổi trọng tâm trong khoảng 15 phút, cùng 11 trang phụ lục chi tiết từng bài báo để mở ra khi cô muốn đi sâu.

### Slide 2 — Mục tiêu buổi báo cáo & cấu trúc trình bày
- **3 mục tiêu:** (01) Tổng hợp khảo sát chuẩn CORE A\*/A (2024–2026); (02) Kiểm chứng dữ liệu công khai & đề xuất 6–8 ngôn ngữ; (03) Thống nhất đầu vào viết Đề cương chi tiết (~22/12/2026) và lịch họp hàng tuần.
- **Kịch bản nói:**
  > Em chia buổi họp thành đúng 3 mục tiêu rõ ràng để tiết kiệm thời gian cho cô: tổng hợp điều rút ra từ 4 nhánh nghiên cứu, báo cáo thực tế độ phủ dữ liệu để đề xuất phạm vi ngôn ngữ, và xin ý kiến cô để hoàn thiện Đề cương chi tiết. Phần chi tiết từng bài nằm ở Phụ lục A1 đến A11 phía sau.

### Slide 3 — Bài toán qua ví dụ thực tế (Văn Miếu – Quốc Tử Giám, `Q1202019`)
- **3 bằng chứng thật ngay trong kho Wikimedia (20/12/2026):**
  1. *Bất đối xứng tri thức:* Wikipedia `vi` **58.2 KB** (~37.105 ký tự) vs. `en` **20.0 KB** (~12.695 ký tự) vs. `ja` **16.7 KB** (~3.989 ký tự).
  2. *Mâu thuẫn liên nguồn & dữ liệu cũ (`en.wikivoyage.org/wiki/Hanoi`, cập nhật 04/2020):* Khác biệt nhận định về Khúc Phụ — Wikivoyage `en` ghi *"somewhat similar to the original Confucian Temple in Qufu"*, trong khi Wikipedia `vi` ghi *"điểm giống nhau chỉ là tên gọi mà thôi"*; đồng thời mục giờ mở cửa/giá vé (`08:00–18:00 · 30.000đ`) đã cũ từ 04/2020, dễ gây sai lệch nếu RAG không gắn mốc cập nhật.
  3. *Mâu thuẫn nội tại ngay trong Wikipedia `vi` (`rev 15/12/2026`):* Mục Khu Thái Học ghi *"Đầu năm 1947..."*, mục Đền Khải Thánh ghi *"Năm 1946..."* (lệch 1 năm).
- **Chuỗi nhân quả:** `1. Cross-lingual Retrieval` → `2. Evidence Alignment` → `3. Conflict Detection`.
- **Ranh giới phạm vi:** Tập trung RAG văn bản xuyên ngôn ngữ; không mở rộng sang Multimodal KG RAG hay Agentic / cá nhân hóa thích ứng.
- **Kịch bản nói:**
  > Thay vì ví dụ giả định, em trích trực tiếp dữ liệu thật từ Wikipedia và Wikivoyage ngày 20/12/2026 cho Văn Miếu – Quốc Tử Giám. Cô thấy rõ 3 vấn đề nằm ngay trong kho Wikimedia: độ dài bài chênh lệch rất mạnh giữa tiếng Việt, Anh và Nhật; khác biệt liên nguồn giữa Wikivoyage en và Wikipedia vi về mức độ tương đồng với Khúc Phụ (kèm thông tin giờ mở cửa và giá vé trên Wikivoyage chưa cập nhật từ 04/2020); và ngay trong bài tiếng Việt cũng có chi tiết lệch giữa năm 1946 và 1947. Đó là lý do 3 trụ cột cần đi theo đúng trình tự 1, 2, 3 như sơ đồ giữa.

### Slide 4 — Danh mục 11 bài báo cốt lõi (2024–2026, chuẩn CORE A\*/A)
- **Phân loại:** 6 `[Method]` · 2 `[Method + Data]` · 3 `[Benchmark]` trải đều 4 nhánh:
  - Nhánh 1 (Retrieval): `BGE-M3` (A1), `LAURA` (A2), `BordIRLines` (A3)
  - Nhánh 2 (Alignment): `Attribute First, then Generate` (A4), `MiniCheck` (A5), `STEMF` (A6)
  - Nhánh 3 (Conflict): `WikiContradict` (A7), `InfoGap` (A8), `FaithfulRAG` (A9)
  - Nhánh 4 (Du lịch & Di sản): `M4-RAG` (A10), `SynthTRIPs` (A11)
- **Kịch bản nói:**
  > Từ khoảng 40 bài ứng viên quét ban đầu, em lọc ra 11 bài cốt lõi không trùng vai trò, toàn bộ đều thuộc hội nghị CORE A* hoặc A giai đoạn 2024–2026. Bốn slide tiếp theo sẽ tổng hợp bức tranh chung theo từng nhánh, còn phân tích sâu từng bài em đặt gọn ở Phụ lục A1 đến A11.

### Slide 5 — Tổng hợp Nhánh 1: Cross-lingual Retrieval (`A1–A3`)
- **Điểm nhấn:** `BGE-M3` (`MKQA vi Recall@100 = 76.9`) mạnh nhưng nhánh Sparse yếu xuyên ngữ (`45.3` vs. Dense `75.1`); `LAURA` chỉ ra reranker mặc định kém Oracle `14.7–16.5` điểm; `BordIRLines` đo thiên lệch ngôn ngữ hỏi (`1.64×` BGE-M3) và tiếng Anh (`1.72×` OpenAI).
- **Hướng kế thừa:** Giữ `BGE-M3` (Dense + Sparse) làm nền, bổ sung xếp hạng lại cân bằng ngôn ngữ (ý tưởng Stage 1 của `LAURA`), đo bằng `PEER` và cặp `nr / cr`.
- **Kịch bản nói:**
  > Ở nhánh Truy xuất xuyên ngôn ngữ, điểm rút ra rõ nhất từ cả 3 bài là bài toán không chỉ nằm ở retriever. BGE-M3 đã xử lý tiếng Việt rất tốt ở mức 76.9 Recall@100, nhưng BordIRLines và LAURA chứng minh cả embedding lẫn reranker mặc định đều bị thiên lệch mạnh về tiếng Anh và ngôn ngữ câu hỏi — làm kém cận trên Oracle khoảng 15 điểm. Do đó ở đề tài, em dự kiến giữ BGE-M3 làm nền và thêm bước xếp hạng lại cân bằng ngôn ngữ, đo bằng PEER và tỷ lệ trích dẫn.

### Slide 6 — Tổng hợp Nhánh 2: Evidence Alignment (`A4–A6`)
- **Điểm nhấn:** `Attribute First` chọn bằng chứng trước khi sinh giúp trích dẫn ngắn hơn `~45×` và giảm `41–53%` thời gian kiểm chứng; `MiniCheck` (770M, chi phí `\$0.24` vs. GPT-4 `\$107`) gộp `Contradiction` và `Neutral` về nhãn `0` (Footnote 2); `STEMF` (Table 4 trên `MEMERAG`) cho thấy dịch sang EN trước khi chấm làm giảm **1.5–5.4% BAcc ở 8/9 cấu hình trên DE/ES/FR (chỉ 1 ngoại lệ +0.3% ở DE)**.
- **Hướng kế thừa:** Chọn bằng chứng trước khi sinh, tách riêng Trụ cột 3 khỏi verifier nhị phân, ưu tiên hậu kiểm đa ngữ trực tiếp.
- **Kịch bản nói:**
  > Sang nhánh 2 về căn chỉnh bằng chứng, có hai kết luận thực nghiệm rất rõ. Thứ nhất, theo Attribute First, việc chọn bằng chứng trước khi sinh giúp người đọc kiểm chứng nhanh hơn 41 đến 53%. Thứ hai, liệu ta có nên dịch tất cả sang tiếng Anh rồi dùng MiniCheck chấm cho rẻ không? Câu trả lời là không, vì hai lý do: MiniCheck chủ động bỏ lớp Contradiction, và bài STEMF tại EACL 2026 chứng minh dịch sang tiếng Anh làm giảm 1.5 đến 5.4 điểm ở 8 trên 9 cấu hình trên DE, ES, FR (chỉ 1 ngoại lệ tăng 0.3% ở DE).

### Slide 7 — Tổng hợp Nhánh 3: Conflict Detection (`A7–A9`)
- **Điểm nhấn:** `WikiContradict` chứng minh hỏi trực tiếp LLM gây báo động giả `56%` (GPT-4) và `52%` (Llama-3-70B) trên cặp nhất quán (biểu đồ nhóm đối xứng `GPT-4` vs. `Llama-3-70B` trên `P4`, `P5 Explicit`, `P5 Implicit`); `InfoGap` chỉ ra dùng NLI thuần (`nli-roberta-base`) để ghép cặp trực tiếp thua ngẫu nhiên ở 3/4 chiều; `FaithfulRAG` cảnh báo `Naive CoT` giảm `17.1` điểm so với lập luận có cấu trúc 4 bước.
- **Hướng kế thừa:** Khử `hubness` để ghép cặp mệnh đề trước → chỉ dùng NLI đa ngữ (`mDeBERTa-v3-xnli`) và so khớp số liệu/niên đại trên cặp **đã ghép** → xác minh có cấu trúc kiểu `Self-Think` → luôn đo tỷ lệ báo động giả (`FPR`).
- **Kịch bản nói:**
  > Nhánh 3 cảnh báo rõ ba cách làm ngây thơ cần tránh. Một là hỏi thẳng LLM xem hai đoạn có mâu thuẫn không — như biểu đồ đỏ bên phải, GPT-4 báo động giả tới 56% trên cặp hoàn toàn nhất quán. Hai là dùng NLI thuần để tự ghép cặp trực tiếp xuyên ngôn ngữ sẽ thua cả ngẫu nhiên nếu không hiệu chỉnh hubness theo InfoGap. Ba là dùng Naive CoT trên ngữ cảnh mâu thuẫn khiến độ chính xác giảm 17.1 điểm theo FaithfulRAG. Vì vậy hướng thiết kế đúng là ghép mệnh đề khử hubness và lọc 2 tầng có đo tỷ lệ báo động giả.

### Slide 8 — Nhánh 4 (Du lịch – Di sản) & Ma trận khoảng trống
- **Bảng Nhánh 4:** `M4-RAG` (CVPR'26: heading-aware chunking, ngữ cảnh phi-Anh giảm tới `32.4%`, thiếu `vi`/`de`); `SynthTRIPs` (SIGIR'25: Wikivoyage làm kho tri thức, đánh đổi phong cách vs. bám ràng buộc `0.76 → 0.04`, thiên lệch điểm phổ biến `77%`).
- **Ma trận khoảng trống (tiêu chí nhất quán):**
  - Cột `Đa ngữ (có tiếng Việt)`: Nhánh 1, **Nhánh 2** (`STEMF` 7 ngôn ngữ nhưng thiếu `vi`), Nhánh 3, Nhánh 4 đều chấm `△ Một phần`.
  - Dòng `Định hướng KLTN`: ghi **`✓ Kế thừa`** ở 2 cột đầu (`Đa ngữ có vi` và `Cross-lingual Retrieval`) và **`★ Trọng tâm`** ở 3 cột sau (`Evidence Alignment`, `Conflict Detection`, `Thuyết minh Du lịch`).
- **Kịch bản nói:**
  > Ở nhánh du lịch và di sản, M4-RAG cho ta kỹ thuật tách đoạn theo đề mục và cảnh báo ngữ cảnh phi-Anh làm giảm độ chính xác tới 32.4%, còn SynthTRIPs hợp thức hóa việc dùng Wikivoyage và chỉ rõ đánh đổi giữa văn phong với độ bám nguồn. Khi đặt 4 nhánh cạnh nhau trong ma trận khoảng trống, em phân biệt rõ phần kế thừa mô hình/kho mở và 3 cột trọng tâm tích hợp để phạm vi khóa luận thật sự thực tế.

### Slide 9 — Bản đồ Public Datasets & kiểm chứng Wikimedia (1/2)
- **Chuẩn hóa ký hiệu:** Dùng thống nhất `TC1–TC3` (= Trụ cột 1–3) thay cho viết tắt `P1–P3`.
- **Phát hiện thực nghiệm Wikimedia (12 ngôn ngữ ứng viên):** Không thể chỉ dùng Wikivoyage (`vi ~1.59K`, `ja ~1.83K`, `ko/ar/th = 0` bài độc lập). Xương sống khả thi nhất là Wikipedia (`CC BY-SA 4.0`, ≥690K bài ở 11/12 ngôn ngữ) liên kết qua mã thực thể `Wikidata QID` (`CC0 1.0`), chồng thêm Wikivoyage làm nguồn bổ trợ.
- **Kịch bản nói:**
  > Slide này gom toàn bộ 10 nhóm dataset công khai vào một bảng duy nhất thay vì dàn trải nhiều trang. Điểm đáng chú ý là bên phải — biểu đồ thực nghiệm em đo trực tiếp trên Wikimedia cho thấy không thể chỉ dựa vào Wikivoyage vì tiếng Việt chỉ có hơn 1.500 bài, tiếng Nhật hơn 1.800 bài, còn tiếng Hàn, Ả Rập và Thái hoàn toàn chưa có bản riêng. Vì vậy Wikipedia kết hợp mã thực thể Wikidata QID phải là xương sống, còn Wikivoyage đóng vai trò lớp bổ trợ.

### Slide 10 — Gợi ý lựa chọn 6–8 ngôn ngữ (2/2)
- **Gợi ý 1 (7 ngôn ngữ — đề xuất ưu tiên):** `en, vi, zh, ja, ko, fr, de` — 7/7 `MKQA`, 6/7 `MIRACL/NoMIRACL`, 6/7 `BordIRLines` (`de` xác nhận chưa có theo Appendix Table 2), 3/7 `MEMERAG`, tất cả ≥690K bài Wikipedia, khớp thị trường khách quốc tế lớn đến Việt Nam.
- **Gợi ý 2 (8 ngôn ngữ — mở rộng đa hệ chữ):** `en, vi, zh, ja, fr, es, ar, th` — thêm `ar` (RTL) và `th` (không tách từ), đánh đổi là cả `ar` và `th` đều 0 bài Wikivoyage và Wikipedia `th` chỉ 170K bài.
- **Kịch bản nói:**
  > Từ ma trận độ phủ thực tế phía trên, em đã kiểm chứng lại cả ô tiếng Đức trong BordIRLines theo Appendix Table 2 là chưa có, không để sót dấu hỏi nào. Dựa trực tiếp vào dữ liệu đó, em đề xuất 2 phương án để cô chọn: Gợi ý 1 gồm 7 ngôn ngữ cân bằng nhất giữa độ phủ benchmark và thị trường du lịch Việt Nam; Gợi ý 2 mở rộng thêm tiếng Ả Rập và Thái để thử thách đa hệ chữ nhưng đánh đổi là nguồn dữ liệu thưa và khó tự rà lỗi thủ công.

### Slide 11 — Phác thảo kiến trúc 1 → 2 → 3 (Phân tách MVP vs. Mở rộng)
- **4 bước thuận chiều:**
  1. *Bước 1 · Trụ cột 1 (Cross-lingual Retrieval):* Kho Wikipedia + Wikivoyage tách theo đề mục, `BGE-M3` (Dense + Sparse), rerank cân bằng ngôn ngữ nhẹ.
  2. *Bước 2 · Trụ cột 2 (Evidence Alignment):* Chọn đoạn ngắn liên quan từ top-k nguồn, tách mệnh đề & ghép cặp xuyên ngữ khử `hubness`.
  3. *Bước 3 · Trụ cột 3 (Conflict Detection, 2 tầng):* Tầng 1 chỉ chạy NLI đa ngữ (`mDeBERTa-v3-xnli`) + so khớp số liệu/niên đại **trên các cặp đã ghép ở Bước 2**; Tầng 2 xác minh có cấu trúc kiểu `Self-Think`.
  4. *Bước 4 · Sinh thuyết minh (Grounded Narration):* Sinh theo `L_t`, gắn trích dẫn `[doc]` cấp câu, cảnh báo minh bạch khi 2 nguồn lệch.
- **Định vị đóng góp cốt lõi:** Kết nối gọn giữa khử `hubness` và phát hiện xung đột 2 tầng cho miền du lịch đa ngữ + kiểm định thực nghiệm hệ thống (gồm ablation & `FPR`) + Demo minh bạch nguồn.
- **Kịch bản nói:**
  > Để tránh lỗi thiết kế quá cồng kềnh khi ghép nhiều kỹ thuật từ các bài báo, em đã chỉnh lại luồng chạy thuận chiều 1 → 2 → 3 → 4 và tách bạch rõ hai tầng: phần MVP chắc chắn xong trong quỹ thời gian 1 sinh viên và phần mở rộng nếu kịp tiến độ. Em xin nhấn mạnh hai điểm kỹ thuật quan trọng: thứ nhất, Trụ cột 2 (Evidence Alignment) đảm nhiệm 2 vai trò khác nhau — ở Bước 2 là ghép cặp mệnh đề giữa các nguồn để phục vụ phát hiện xung đột ở Bước 3, còn ở Bước 4 là gắn trích dẫn cấp câu và hậu kiểm đầu ra; thứ hai, khác với InfoGap khi dùng NLI thuần để tự ghép câu từ hai văn bản dài (dễ nhiễu), ở Bước 3 Tầng 1 mô hình NLI đa ngữ như mDeBERTa-v3-xnli chỉ phân loại mâu thuẫn trên các cặp mệnh đề đã được Bước 2 căn chỉnh sẵn bằng khử hubness.

### Slide 12 — Khung đánh giá tinh gọn & Mô phỏng Demo xuyên ngôn ngữ
- **4 baselines + Ablation:** `B1` Monolingual (`qlang`) · `B2` Standard Cross-lingual RAG · `B3` Translate-to-EN + MiniCheck · `B4` Direct LLM Conflict Prompt · `Abl` Full Pipeline tắt từng bước.
- **Mô phỏng Demo (`Ngôn ngữ đích: ja`):** Đầu ra tiếng Nhật kèm tạm dịch tiếng Việt minh họa, kéo nguồn `[vi-1]`, `[en-1]`, `[wv-1]`. Cả 2 cảnh báo xung đột (**Khúc Phụ `wv-1 ↔ vi-1`** và **năm 1946 vs. 1947 nội tại `[vi-1]`**) đều nằm **100% trong 3 đoạn nguồn truy xuất được**.
- **Kịch bản nói:**
  > Bên trái em rút gọn còn 4 baseline cốt lõi cộng nghiên cứu loại trừ Ablation để hoàn toàn khả thi với 1 sinh viên, đồng thời đo cả độ trễ phản hồi trên mỗi truy vấn. Bên phải là mô phỏng Demo web thể hiện rõ bản chất xuyên ngôn ngữ: du khách hỏi bằng tiếng Nhật (ja), hệ thống truy xuất bằng chứng từ Wikipedia tiếng Việt ([vi-1]), Wikipedia tiếng Anh ([en-1]) và Wikivoyage tiếng Anh ([wv-1]). Mọi mệnh đề và cả 2 cảnh báo mâu thuẫn — gồm khác biệt nhận định về Khúc Phụ giữa [wv-1] và [vi-1], cùng mâu thuẫn niên đại 1946–1947 ngay trong [vi-1] — đều nằm trọn 100% trong kho bằng chứng đã truy xuất.

### Slide 13 — Lộ trình 16 tuần & Quản trị rủi ro
- **Timeline:** Tuần 1 (Chốt Đề cương) → Tuần 2–5 (Dữ liệu & Baselines) → **Tuần 6–7 (Đệm nghỉ Tết Nguyên Đán, Mùng 1: 06/02/2027)** → Tuần 8–11 (3 Trụ cột & Eval) → Tuần 12–16 (Demo & Báo cáo LaTeX).
- **4 rủi ro:** (1) Báo động giả xung đột (>50%), (2) Độ trễ & lan truyền lỗi giữa các bước, (3) Thiên lệch LLM-as-a-Judge & ngôn ngữ ngoài `vi/en` (dùng chỉ số khách quan ở **Trụ cột 1**), (4) Chi phí API & quỹ thời gian ~320 giờ.
- **Kịch bản nói:**
  > Lộ trình 16 tuần em đã chủ động chèn một khoảng đệm nghỉ Tết Nguyên Đán 2027 (Mùng 1 rơi vào ngày 06/02/2027) để không xếp thực nghiệm nặng trùng vào dịp nghỉ. Đồng thời ở phía dưới là 4 rủi ro thực tế nhất — bao gồm cả rủi ro độ trễ và lan truyền lỗi khi nối nhiều bước — kèm phương án kiểm soát ngay từ khâu thiết kế.

### Slide 14 — Nội dung xin ý kiến Cô Nguyễn Thị Hậu
- **3 câu hỏi chuyên môn + 2 đề xuất hành chính** (mẫu Đề cương ~22/12/2026 & lịch họp hàng tuần cố định).
- **Kịch bản nói (nêu rõ đề xuất cá nhân trước khi hỏi):**
  > Trên đây là 3 câu hỏi chuyên môn trọng tâm em rất mong nhận được định hướng của cô. Với từng câu em đều có đề xuất sẵn để cô tiện góp ý: (1) em nghiêng về Gợi ý 1 gồm 7 ngôn ngữ vì cân bằng tốt nhất giữa độ phủ benchmark và thị trường du lịch Việt Nam; (2) với các ngôn ngữ em không thông thạo như ja, ko, zh, em đề xuất kết hợp verifier tự động đã hiệu chuẩn trên nhãn người của MEMERAG/WikiContradict cho cả 7 ngôn ngữ, rà soát thủ công sâu trên vi/en và kiểm tra chéo mẫu nhỏ bằng dịch ngược ở ja/ko/zh; (3) trục chính là pipeline MVP mô-đun gọn nhẹ, tách riêng nhánh mở rộng fine-tune nếu còn thời gian. Kèm theo là 2 việc hành chính về mẫu Đề cương và lịch họp hàng tuần. Em cảm ơn cô đã lắng nghe ạ.

---

## 3. Danh mục Phụ lục `A1–A11` (Mở khi Q&A)

| Phụ lục | Bài báo | Hội nghị · Năm | Biểu đồ chính đã chuẩn hóa |
| :---: | :--- | :--- | :--- |
| **A1** | BGE-M3 (M3-Embedding) | Findings ACL 2024 | Tách 2 trục `nDCG@10` (`MIRACL`, `MLDR`) và `Recall@100` (`MKQA`) |
| **A2** | LAURA | ACL 2026 Main | Khoảng cách reranker vs. Oracle (`14.7–16.5`) & cải thiện `NDCG@5`, `PEER`, `JS Div` |
| **A3** | BordIRLines | Findings ACL 2025 | `Consistency CS` cùng cực & thiên lệch truy xuất / trích dẫn (`nr`, `cr`) |
| **A4** | Attribute First, then Generate | ACL 2024 Main | **Mới ở v4:** tách 2 trục riêng `AIS (%) ↑` và `Thời gian kiểm chứng (giây) ↓` |
| **A5** | MiniCheck | EMNLP 2024 Main | Biểu đồ điểm (dot/lollipop) tránh cắt trục cột & lưu ý Footnote 2 |
| **A6** | STEMF | Findings EACL 2026 | `Δ BAcc` dịch EN − trực tiếp (`-1.5` đến `-5.4%` ở 8/9 cấu hình DE/ES/FR; ngoại lệ `+0.3%` DE) |
| **A7** | WikiContradict | NeurIPS 2024 D&B | **Mới ở v4:** so sánh đối xứng `GPT-4` vs. `Llama-3-70B` trên `P4`, `P5 Explicit`, `P5 Implicit` + `FPR` (`56%`, `52%`) |
| **A8** | InfoGap | EMNLP 2024 Main | `F1` ghép cặp xuyên ngữ & công thức khử `hubness` |
| **A9** | FaithfulRAG | ACL 2025 Main | Pipeline 3 bước & ablation (`Naive CoT` giảm `17.1` pts) |
| **A10** | M4-RAG | CVPR 2026 | Inverse Scaling (`27B–72B`) & mức giảm khi bằng chứng phi-Anh (`-32.4%`) |
| **A11** | SynthTRIPs | SIGIR 2025 | Đánh đổi bám ràng buộc vs. khớp phong cách (`0.76 → 0.04`) & thiên lệch phổ biến `77%` |

---

## 4. Ghi chú bảo vệ & Câu hỏi GVHD dễ hỏi vặn

1. **Hỏi:** *Kho tri thức chỉ có Wikipedia + Wikivoyage thì lấy đâu ra nguồn thứ hai để phát hiện mâu thuẫn mà không cào web bên ngoài?*
   - **Đáp:** Trong chính bộ Wikimedia đã có 2 tầng mâu thuẫn thực tế kiểm chứng được ngay (Slide 3 & Slide 12): (a) **mâu thuẫn liên nguồn xuyên ngôn ngữ** giữa Wikivoyage `en` (`"somewhat similar to Qufu"`) và Wikipedia `vi` (`"giống nhau chỉ là tên gọi"`), và (b) **mâu thuẫn nội tại** trong cùng bài Wikipedia `vi` (Khu Thái Học `1947` vs. Đền Khải Thánh `1946`). Còn với thông tin biến động theo thời gian (giá vé/giờ mở cửa trên Wikivoyage từ `04/2020`), hệ thống xử lý an toàn bằng cách **gắn cảnh báo mốc cập nhật (`lastedit`)** thay vì giả định có nguồn thứ hai ngoài kho.
2. **Hỏi:** *Ở Slide 7 em bảo NLI xuyên ngữ thua cả ngẫu nhiên, sao sang Slide 11 vẫn đặt NLI đa ngữ ở Tầng 1 của Bước 3?*
   - **Đáp:** Khác nhau ở **tác vụ đầu vào**: `InfoGap` thất bại khi dùng `nli-roberta-base` để *tự ghép cặp câu* từ hai văn bản dài chưa căn chỉnh (dễ nhiễu vì nhiều câu nhắc cùng thực thể). Ở kiến trúc dự kiến, Bước 2 đã hoàn thành việc ghép cặp mệnh đề bằng khử `hubness`, nên Tầng 1 của Bước 3 chỉ dùng NLI đa ngữ (`mDeBERTa-v3-xnli`) để *phân loại quan hệ* (entail / neutral / contradict) trên từng cặp đã ghép, kết hợp so khớp số liệu và niên đại.
3. **Hỏi:** *Bước 2 và Bước 4 đều nhắc đến Evidence Alignment — có bị trùng lặp không?*
   - **Đáp:** Không ạ. Trụ cột 2 đóng 2 vai trò tách biệt: ở **Bước 2** là căn chỉnh mệnh đề *giữa các nguồn* (Source-to-Source Alignment) để nuôi đầu vào cho phát hiện xung đột ở Bước 3; còn ở **Bước 4** là gắn trích dẫn và hậu kiểm *giữa câu thuyết minh sinh ra với nguồn* (Claim-to-Source Grounding).
4. **Hỏi:** *Em không biết tiếng Nhật, Hàn, Trung thì đánh giá chất lượng thuyết minh ở các ngôn ngữ đó kiểu gì cho khách quan?*
   - **Đáp:** Kết hợp 3 lớp: (1) dùng bộ chỉ số tự động khách quan cho Trụ cột 1 (`Recall@k`, `nDCG@k`, `PEER`, `nr/cr`); (2) dùng verifier tự động đã được hiệu chuẩn trên nhãn người của `MEMERAG`/`WikiContradict` cho toàn bộ 7 ngôn ngữ; (3) rà soát thủ công sâu trên `vi`/`en` (ngôn ngữ em kiểm soát trực tiếp được) kèm kiểm tra chéo mẫu nhỏ bằng dịch ngược ở `ja`/`ko`/`zh`.
