# Dataset & Language Survey — Khảo sát Dữ liệu, Phạm vi Ngôn ngữ và Kế hoạch Đánh giá

> [!IMPORTANT]
> **Bản cập nhật & kiểm chứng lại mới nhất (`20/12/2026`):** Đã bổ sung kiểm chứng `EVJVQA` (đính chính lỗi tên `"CCSK"`), `BLEnD`, `MultiNativQA`, `VietnamTravel-VQA` và đồng bộ đầy đủ với [`docs/survey_report_extended.md`](survey_report_extended.md) (Bản mở rộng) và [`docs/survey_report_concise.md`](survey_report_concise.md) (Bản giản lược trình bày).

> **Trạng thái kiểm chứng:** Hoàn tất khảo sát ngày **15/12/2026** (Luồng 5 + đối chiếu trực tiếp từ 8 bài toàn văn Tầng 2). Mọi liên kết HuggingFace, GitHub, Wikimedia, giấy phép (license) và danh sách ngôn ngữ đều được xác minh trực tiếp; chi tiết chưa xác nhận được gắn nhãn rõ `[NOT CONFIRMED]`.

---

## 1. Ma trận Tổng hợp Public Datasets, Benchmarks & Open Corpora (16 Nguồn Đã Xác minh)

*Theo dõi độ phủ trên 12 ngôn ngữ ứng viên trọng tâm:* `en, vi, zh, ja, ko, fr, de, es, th, id, ar, ru`.

| # | Tên Dataset / Corpus | Nhóm | Link công khai (HF / GitHub / Web) | License | Danh sách ngôn ngữ (Tổng số & các ngôn ngữ trọng tâm) | Miền dữ liệu (Có du lịch không?) | Có nhãn Alignment / Conflict không? | Khả năng dùng trực tiếp hay cần xây bổ sung |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **MIRACL** [@zhang2023miracl] | Cross-lingual / Multilingual Retrieval | HF: [miracl/miracl](https://huggingface.co/datasets/miracl/miracl) · GH: [project-miracl/miracl](https://github.com/project-miracl/miracl) | **Apache-2.0** (Wikipedia text: **CC BY-SA**) | **18 ngôn ngữ:** `ar, bn, de, en, es, fa, fi, fr, hi, id, ja, ko, ru, sw, te, th, yo, zh` (**KHÔNG có `vi`**) | Wikipedia tổng quát (*Một phần*: có địa danh, di sản) | Chỉ có nhãn liên quan truy xuất (`qrels`); **không** có nhãn alignment/conflict | **Dùng tham chiếu** cho retrieval đa ngữ đơn chiều (lưu ý: truy vấn & tài liệu cùng ngôn ngữ, thiếu `vi`). |
| **2** | **NoMIRACL** [@thakur2024nomiracl] | Multilingual RAG Robustness | HF: [miracl/nomiracl](https://huggingface.co/datasets/miracl/nomiracl) · GH: [project-miracl/nomiracl](https://github.com/project-miracl/nomiracl) | **Apache-2.0** | **18 ngôn ngữ** (giống MIRACL; **KHÔNG có `vi`**) | Wikipedia tổng quát (*Một phần*) | **Có nhãn Abstention / Hallucination** (tập có đoạn liên quan vs. tập không có đoạn liên quan) | **Dùng trực tiếp** làm public benchmark 2024 đo tỷ lệ ảo giác / biết từ chối khi thiếu bằng chứng. |
| **3** | **MKQA** [@longpre2021mkqa] | Cross-lingual Retrieval / QA | HF: [apple/mkqa](https://huggingface.co/datasets/apple/mkqa) | **CC BY-SA 3.0** | **26 ngôn ngữ:** **CÓ `vi`**, `en, zh_cn/hk/tw, ja, ko, fr, de, es, th, ar, ru, it, pt, nl, ...` (**KHÔNG có `id`**) | Open-domain QA (10K câu hỏi song song; *Một phần* địa lý/di tích) | **Không** (chỉ có câu trả lời song song, không có nhãn citation/conflict) | **Dùng trực tiếp** (lọc tập giao KILT như `LAURA` [@wang2026laura]) để đo retrieval/reranking xuyên ngữ có `vi`. |
| **4** | **XRAG** [@liu2025xrag] | Cross-lingual RAG | HF: [AmazonScience/XRAG](https://huggingface.co/datasets/AmazonScience/XRAG) · GH: [amazon-science/XRAG](https://github.com/amazon-science/XRAG) | Open research (HF card / Amazon Science) | **5 ngôn ngữ:** `en, ar, zh, de, es` (**KHÔNG có `vi`**) | Tin tức & Wikipedia 2024 (*Không chuyên du lịch*) | Có nhãn **passage relevance** + đo lệch ngôn ngữ đầu ra; **không** có nhãn conflict | **Dùng trực tiếp** để kiểm định pipeline `BGE-M3` + chống trôi tiếng Anh trên dữ liệu mới chống rò rỉ. |
| **5** | **BordIRLines** [@li2025bordirlines] | Cross-lingual RAG + Conflict | HF: [borderlines/bordirlines](https://huggingface.co/datasets/borderlines/bordirlines) · GH: [manestay/bordIRlines](https://github.com/manestay/bordIRlines) | **MIT** | **49 ngôn ngữ:** **CÓ `vi`** (40 đoạn/3 thực thể), `en, zhs, zht, ja, ko, fr, es, th, id, ar, ru` (`de`: `[NOT CONFIRMED]` config riêng) | Địa lý–chính trị (251 lãnh thổ tranh chấp, 7.436 đoạn Wikipedia; *Một phần địa danh*) | **Có:** nhãn `relevance`, `viewpoint` (xung đột quan điểm xuyên ngữ) và tỷ lệ trích dẫn `cr/nr` | **Dùng trực tiếp (Ưu tiên cao!)** — public benchmark 2025 gần nhất nối cả 3 trụ cột (có `vi`, code `BGE-M3`+Faiss sẵn). |
| **6** | **ALCE** [@gao2023alce] | Evidence Alignment / Citation | HF: [princeton-nlp/ALCE-data](https://huggingface.co/datasets/princeton-nlp/ALCE-data) · GH: [princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE) | **MIT** | **1 ngôn ngữ:** Chỉ `en` (ASQA, QAMPARI, ELI5) | QA sinh văn bản dài (*Một phần*) | **Có (Alignment/Citation):** bộ khung đo Citation Recall & Precision | **Tái sử dụng giao thức & metric** (chuyển đổi sang đa ngữ + verifier nhẹ thay `TRUE-11B`). |
| **7** | **LLM-AggreFact (`MiniCheck`)** [@tang2024minicheck] | Evidence Alignment / Grounding | HF: [lytang/LLM-AggreFact](https://huggingface.co/datasets/lytang/LLM-AggreFact) · GH: [Liyan06/MiniCheck](https://github.com/Liyan06/MiniCheck) | **MIT** / Tổng hợp 10 tập mở | **1 ngôn ngữ:** Chỉ `en` (13K mẫu test gán nhãn người cấp câu) | Tin tức, hội thoại, QA, Wikipedia (*Không chuyên du lịch*) | **Có (Alignment nhị phân):** `Supported` vs. `Unsupported` (**không** tách riêng `Contradiction`) | **Dùng trực tiếp** để hiệu chuẩn verifier cục bộ tiếng Anh; cần xây thêm phần đa ngữ & xung đột. |
| **8** | **RAGTruth** [@niu2024ragtruth] | RAG Faithfulness / Hallucination | GH: [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth) | **MIT** | **1 ngôn ngữ:** Chỉ `en` (~18.000 phản hồi RAG) | QA, Data-to-Text, News (*Không chuyên du lịch*) | **Có (Alignment + Conflict nội tại):** nhãn ảo giác cấp đoạn văn & từ/span (gồm *subtle/evident conflict*) | **Dùng trực tiếp** để kiểm định verifier trên tiếng Anh; cần thích ứng sang đa ngữ du lịch. |
| **9** | **AttrScore** [@yue2023attrscore] | Evidence Alignment + Conflict | HF: [osunlp/AttrScore](https://huggingface.co/datasets/osunlp/AttrScore) · GH: [OSU-NLP-Group/AttrScore](https://github.com/OSU-NLP-Group/AttrScore) | **MIT** | **1 ngôn ngữ:** Chỉ `en` (12 miền tìm kiếm + NLI/QA) | Tìm kiếm tổng quát (*Không chuyên du lịch*) | **Có (3 nhãn nối Trụ cột 2 & 3):** `Attributable`, `Extrapolatory`, `Contradictory` | **Học thẳng sơ đồ 3 nhãn** (rất hợp bài toán tách biệt *chưa đủ bằng chứng* vs. *mâu thuẫn bằng chứng*). |
| **10** | **MEMERAG** [@cruzblandon2025memerag] | Multilingual RAG Faithfulness | GH: [amazon-science/MEMERAG](https://github.com/amazon-science/MEMERAG) | Open research (chỉ dùng đánh giá, không train) | **5 ngôn ngữ:** `en, fr, de, es, hi` (**KHÔNG có `vi`, CJK, SEA**) | Wikipedia / MIRACL (2.322 câu trả lời RAG) | **Có (Alignment cấp câu):** `Supported` / `Not Supported` / `Challenging` (gán nhãn người bản ngữ) | **Dùng trực tiếp (Ưu tiên cao!)** làm public benchmark ACL 2025 kiểm định verifier đa ngữ Trụ cột 2. |
| **11** | **WikiContradict** [@hou2024wikicontradict] | Knowledge Conflict Detection | HF: [ibm-research/Wikipedia_contradict_benchmark](https://huggingface.co/datasets/ibm-research/Wikipedia_contradict_benchmark) | **MIT** | **1 ngôn ngữ:** Chỉ `en` (253 ca xung đột thực Wikipedia) | Wikipedia (*Một phần*: lịch sử, địa danh, văn hóa) | **Có (Inter-Context Conflict thực):** nhãn `Explicit` (64%) vs. `Implicit` (36%) + câu hỏi đối lập | **Dùng trực tiếp (Ưu tiên cao!)** làm public benchmark NeurIPS 2024 cho Trụ cột 3 + mượn rubric chấm 3 mức. |
| **12** | **FaithEval** [@ming2025faitheval] | Knowledge Conflict & Faithfulness | HF: [Salesforce/FaithEval Collection](https://huggingface.co/collections/Salesforce/faitheval-benchmark-66ff102cda291ca0875212d4) · GH: [SalesforceAIResearch/FaithEval](https://github.com/SalesforceAIResearch/FaithEval) | **Apache-2.0** | **1 ngôn ngữ:** Chỉ `en` (~4.9K mẫu chia 3 tập) | Open-domain QA (*Không chuyên du lịch*) | **Có (Conflict + Abstention):** `unanswerable`, `inconsistent`, `counterfactual` | **Dùng trực tiếp** (tập `inconsistent` & `unanswerable`) làm public benchmark ICLR 2025 so sánh với `FaithfulRAG`. |
| **13** | **RAMDocs** [@wang2025ramdocs] | Multi-doc Conflict + Noise | HF: [HanNight/RAMDocs](https://huggingface.co/datasets/HanNight/RAMDocs) · GH: [HanNight/RAMDocs](https://github.com/HanNight/RAMDocs) | **MIT** | **1 ngôn ngữ:** Chỉ `en` (500 truy vấn, TB 5.53 tài liệu/truy vấn) | AmbigDocs open-domain (*Không chuyên du lịch*) | **Có (Conflict + Noise):** nhãn từng tài liệu `correct`, `misinfo`, `noise` | **Dùng tham khảo / mở rộng** cho kịch bản đa tài liệu vừa nhiễu vừa mâu thuẫn. |
| **14** | **Multilingual Wikipedia + Wikidata** | Open Knowledge Corpus (Backbone) | HF: [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) · [query.wikidata.org](https://query.wikidata.org) | Wikipedia: **CC BY-SA 4.0** · Wikidata: **CC0 1.0** | **300+ ngôn ngữ:** Phủ mạnh **12/12 ngôn ngữ ứng viên** (`en, vi, zh, ja, ko, fr, de, es, th, id, ar, ru`) | **CÓ (100% lọc được Du lịch / Di sản):** Lọc theo QID Di sản UNESCO (`P1435 = Q9259`) & POI du lịch | Không có sẵn nhãn — nhưng tồn tại **xung đột & bất đối xứng xuyên ngữ tự nhiên** giữa các bản ngôn ngữ cùng QID | **Xương sống chính để tự xây Corpus & Tập đánh giá Du lịch 6–8 ngôn ngữ** (tái lập 100%, hợp pháp, miễn phí). |
| **15** | **Wikivoyage** | Open Travel Guide Corpus | Web/Dumps: [dumps.wikimedia.org](https://dumps.wikimedia.org) · [wikivoyage.org](https://www.wikivoyage.org) | **CC BY-SA 4.0** | **28 bản hoạt động:** Có `en, de, fr, es, ru, zh, ja, id, vi, it, pt, nl, pl`; **KHÔNG có bản độc lập cho `ko, th, ar`** | **CÓ (100% Cẩm nang Du lịch)** — giờ mở cửa, di chuyển, mô tả điểm đến | Không có sẵn nhãn — nhưng ghép với Wikipedia tạo **xung đột liên nguồn (cross-source)** tự nhiên! | **Nguồn bổ trợ chất lượng cao** (không dùng độc lập vì `vi/ja/id` quá thưa và thiếu `ko/th/ar`). |
| **16** | **CulturalGround** [@nyandwi2025culturalground] & **SynthTRIPs** [@banerjee2025synthtrips] | Cultural Heritage / Tourism Seeds | HF: [neulab/CulturalGround](https://huggingface.co/datasets/neulab/CulturalGround) · [ashmib/SynthTRIPs](https://huggingface.co/datasets/ashmib/SynthTRIPs) | **Apache-2.0** (CulturalGround) · Open research (SynthTRIPs) | CulturalGround: **39 ngôn ngữ (CÓ `vi`)**; SynthTRIPs: chỉ `en` (200 TP châu Âu từ Wikivoyage) | **CÓ (100% Di sản văn hóa & Du lịch POI)** | Không có nhãn citation/conflict | **Dùng làm hạt giống (seed list)** thực thể di sản/địa danh + tham khảo quy trình trích xuất Wikivoyage. |

*(Các nguồn mở phụ đã xác minh thêm: **ConflictBank** [@su2024conflictbank] NeurIPS 2024 `CC BY-SA 4.0` EN-only; **ClashEval** [@wu2024clasheval] NeurIPS 2024 `MIT` EN-only; **Mu-SHROOM** [@vazquez2025mushroom] SemEval-2025 `CC-BY-4.0` 14 langs không có `vi`; **VISAI-AI Thai Tourism QA** `CC BY 4.0` `en/zh/es` — hẹp địa lý Thái Lan; **MultiLoKo** `CC BY-NC-ND 4.0` 31 langs — hạn chế giấy phép `NC-ND`).*

---

## 2. Kiểm chứng Độ phủ Thực tế: Wikivoyage vs. Wikipedia + Wikidata (12 Ngôn ngữ Ứng viên)

> **Phát hiện thực nghiệm sống còn từ Luồng 5:** Không thể xây kho dữ liệu 6–8 ngôn ngữ chỉ dựa trên Wikivoyage! Thống kê thực tế từ Wikimedia cho thấy:

| Ngôn ngữ | Mã ISO | Hệ chữ viết | Số bài Wikipedia | Số bài Wikivoyage | Độ phủ trong Public Benchmarks (MKQA / MIRACL / NoMIRACL / BordIRLines / MEMERAG) | Đánh giá độ khả thi |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **English** | `en` | Latin | ~7.279.000 | ~35.050 | Có ở **tất cả** (5/5) + toàn bộ bộ conflict/citation EN | **Bắt buộc** (Ngôn ngữ cầu nối / High-resource chuẩn) |
| **German** | `de` | Latin | ~3.172.000 | ~21.040 | MKQA, MIRACL, NoMIRACL, MEMERAG (4/5) | **Rất mạnh** cả Wikipedia lẫn Wikivoyage (#2) |
| **French** | `fr` | Latin | ~2.794.000 | ~10.270 | MKQA, MIRACL, NoMIRACL, BordIRLines, MEMERAG (5/5) | **Rất mạnh** (5/5 benchmarks + du lịch lớn) |
| **Spanish** | `es` | Latin | ~2.156.000 | ~3.890 | MKQA, MIRACL, NoMIRACL, BordIRLines, MEMERAG (5/5) | **Mạnh** (5/5 benchmarks + du lịch toàn cầu) |
| **Russian** | `ru` | Cyrillic | ~2.134.000 | ~7.150 | MKQA, MIRACL, NoMIRACL, BordIRLines (4/5) | **Mạnh** cả Wikipedia & Wikivoyage, khác hệ chữ viết |
| **Chinese** | `zh` | Hanzi (CJK) | ~1.570.000 | ~5.590 | MKQA, MIRACL, NoMIRACL, BordIRLines, XRAG (4/5) | **Rất mạnh** (thị trường du lịch lớn + phi-Latin) |
| **Japanese** | `ja` | Kanji/Kana | ~1.532.000 | **~1.830** *(thưa)* | MKQA, MIRACL, NoMIRACL, BordIRLines (4/5) | **Mạnh trên Wikipedia**, Wikivoyage thưa |
| **Vietnamese** | `vi` | Latin (có dấu) | ~1.306.000 | **~1.590** *(rất thưa)* | MKQA, BordIRLines, CulturalGround (**KHÔNG** có ở MIRACL/NoMIRACL/MEMERAG) | **Bắt buộc** (ngôn ngữ bản địa + dễ tự kiểm chứng chất lượng; phải lấy Wikipedia làm chính) |
| **Indonesian** | `id` | Latin | ~700.000 | **~1.730** *(thưa)* | MIRACL, NoMIRACL, BordIRLines (**KHÔNG** MKQA) | **Khá** trên Wikipedia (ngôn ngữ Đông Nam Á), Wikivoyage thưa |
| **Korean** | `ko` | Hangul | ~690.000 | **0** *(không có)* | MKQA, MIRACL, NoMIRACL, BordIRLines (4/5) | **Tốt trên Wikipedia** (khách du lịch top 1 đến VN), **không có Wikivoyage** |
| **Arabic** | `ar` | Arabic (RTL) | ~1.343.000 | **0** *(chỉ Incubator)* | MKQA, MIRACL, NoMIRACL, BordIRLines, XRAG (4/5) | **Mạnh trên Wikipedia** (chữ viết RTL), **không có Wikivoyage** |
| **Thai** | `th` | Thai (không cách từ) | ~170.000 | **0** *(không có)* | MKQA, MIRACL, NoMIRACL, BordIRLines (4/5) | **Thấp/Trung bình** (thử thách tách từ/low-resource), **không có Wikivoyage** |

**Kết luận kiến trúc dữ liệu:**
- **Phải dùng `Multilingual Wikipedia (CC BY-SA 4.0) + Wikidata QID (CC0 1.0)` làm kho xương sống chính** (vì mọi ngôn ngữ mục tiêu đều có 690K–7.3M bài, hoặc 170K với `th`, và liên kết chính xác cùng 1 địa danh qua Wikidata QID).
- **Lớp bổ trợ `Wikivoyage (CC BY-SA 4.0)`** chồng thêm lên cho các ngôn ngữ có bài (đặc biệt `en, fr, de, es, zh, ru, ja, vi`) nhằm mang lại phong cách thuyết minh du lịch thực tế và tạo **xung đột liên nguồn (Wikipedia vs. Wikivoyage)** một cách tự nhiên!

---

## 3. Tổng hợp Chốt hướng (Chuẩn bị trao đổi với Cô Nguyễn Thị Hậu ngày 18/12)

### (a) Đề xuất 3 Phương án Chọn Tập 6–8 Ngôn ngữ

| Phương án | Danh sách ngôn ngữ | Hệ chữ viết & Phân tầng tài nguyên | Điểm mạnh nổi bật | Nhược điểm / Rủi ro | Khuyến nghị |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Phương án 1: Inbound Tourism & Balanced Benchmark (7 ngôn ngữ)** | **`en, vi, zh, ja, ko, fr, de`** *(có thể thêm `es` thành 8)* | **4 hệ chữ viết:** Latin (`en, vi, fr, de`), Hanzi (`zh`), Kanji/Kana (`ja`), Hangul (`ko`).<br>**Phân tầng:** High (`en, fr, de, zh, ja`) + Mid (`vi, ko`). | - Phản ánh đúng **thị trường khách du lịch quốc tế lớn nhất tới Việt Nam & châu Á–Âu** (`ko, zh, ja, en, fr, de`).<br>- Chồng lấp cực cao với Public Benchmarks: **7/7 có trong MKQA**, **6/7 có trong MIRACL/NoMIRACL**, **3/7 (`en, fr, de`) có trong MEMERAG**.<br>- Tất cả 7 ngôn ngữ đều có ≥690K bài Wikipedia. | `ko` không có Wikivoyage (chỉ dùng Wikipedia+Wikidata); ít đại diện nhóm tài nguyên thấp (*low-resource* thực sự như `th`). | **KHUYẾN NGHỊ SỐ 1** *(Cân bằng nhất giữa tính ứng dụng du lịch Việt Nam, độ phủ dữ liệu và chồng lấp benchmark công khai)* |
| **Phương án 2: High–Mid–Low Typological Stress-Test (8 ngôn ngữ)** | **`en, vi, zh, ja, fr, es, ar, th`** | **6 hệ chữ viết:** Latin (`en, vi, fr, es`), Hanzi (`zh`), Kana/Kanji (`ja`), Arabic RTL (`ar`), Thai không khoảng trắng (`th`).<br>**Phân tầng:** High (`en, fr, es, zh, ja`) + Mid (`vi, ar`) + Low-to-Mid (`th`). | - **Cực mạnh về mặt học thuật NLP** (trả lời xuất sắc câu hỏi hội đồng về đa dạng ngữ hệ, chữ viết RTL & không tách từ như `th`).<br>- **8/8 có trong MKQA & BordIRLines**, **7/8 có trong MIRACL/NoMIRACL**, **3/8 (`en, fr, es`) có trong MEMERAG**, **4/8 (`en, zh, es, ar`) có trong XRAG**. | `ar` và `th` không có Wikivoyage; Wikipedia tiếng Thái (~170K bài) ít bài chi tiết về di sản ngoài Đông Nam Á; khó tự rà lỗi thủ công cho `ar`/`th`. | **KHUYẾN NGHỊ SỐ 2** *(Tốt nhất nếu Cô Hậu ưu tiên chiều sâu nghiên cứu cross-lingual gap giữa high vs. low-resource)* |
| **Phương án 3: 100% Active Wikivoyage Dual-Source (7 ngôn ngữ)** | **`en, vi, zh, ja, fr, de, ru`** *(hoặc thay `ru` bằng `es`/`id`)* | **4 hệ chữ viết:** Latin (`en, vi, fr, de`), Hanzi (`zh`), Kana/Kanji (`ja`), Cyrillic (`ru`). | - **100% ngôn ngữ đều có cả Wikipedia lẫn Wikivoyage hoạt động**, thuận tiện dựng thực nghiệm xung đột liên nguồn (*Wikipedia vs. Wikivoyage*) đồng đều.<br>- `ru` nằm trực tiếp trong `InfoGap` [@samir2024infogap]. | `vi` (~1.590 bài) và `ja` (~1.830 bài) trên Wikivoyage thực tế vẫn quá nhỏ nên vẫn phải lấy Wikipedia làm chính; thiếu `ko`/`th`/`ar`. | *Phương án dự phòng* |

---

### (b) Chiến lược Xây dựng Corpus + Benchmark Khả thi (3–4 Tháng · 1 Người · RTX 5060 + API LLM)

Để đáp ứng **đồng thời** yêu cầu cứng của Cô Nguyễn Thị Hậu (*có so sánh trên Public Datasets* + *có tập du lịch 6–8 ngôn ngữ* + *có Demo sau 3–4 tháng*) trong giới hạn **20 giờ/tuần** và phần cứng **RTX 5060 (8 GB VRAM)**:

#### 1. Chiến lược Đánh giá 2 Tầng (Two-Tier Evaluation)
- **Tầng A — So sánh Chuẩn hóa trên Public Benchmarks (Kiểm định độc lập từng trụ cột, đáp ứng yêu cầu GVHD):**
  - *Trụ cột 1 (Cross-lingual Retrieval & Bias):* **`BordIRLines`** [@li2025bordirlines] (lọc trên tập ngôn ngữ trùng khớp có `vi`) + tập con **`MKQA`** (theo thiết lập `LAURA` [@wang2026laura]) để đo `Recall@k`, `nDCG@k`, `PEER`, `nr/cr`.
  - *Trụ cột 2 (Evidence Alignment & Faithfulness):* **`MEMERAG`** [@cruzblandon2025memerag] (`en, fr, de, es` — 1.800+ câu có nhãn người bản ngữ) để kiểm định bộ verifier đa ngữ local trước khi áp sang dữ liệu du lịch.
  - *Trụ cột 3 (Conflict Detection):* **`WikiContradict`** [@hou2024wikicontradict] (253 ca xung đột thực Wikipedia + cặp *conflict-free* đã đối chứng) để đo `Precision / Recall / Macro-F1` và kiểm soát **False Positive Rate** (vượt qua lỗi báo động giả >50% của LLM trần!).

- **Tầng B — Xây dựng Benchmark Thuyết minh Du lịch Đa ngôn ngữ (`WikiTour-Conflict`, 6–8 ngôn ngữ):**
  - **Bước 1 — Thu thập Corpus sạch có truy vết (Tuần 2–3 sau đề cương):**
    - Truy vấn Wikidata SPARQL lấy **150–250 Điểm đến Du lịch & Di sản nổi bật (POIs)** (ưu tiên Di sản Thế giới UNESCO `P1435 = Q9259` + điểm đến tiêu biểu tại Việt Nam, Đông Á, Đông Nam Á và châu Âu để kích hoạt tự nhiên hiệu ứng *"local heroes"* từ `InfoGap` [@samir2024infogap] — nơi bản ngôn ngữ bản địa có nhiều sự kiện hơn bản tiếng Anh!).
    - Tải toàn văn bài viết tương ứng trên **6–8 bản ngôn ngữ Wikipedia** (qua Wikimedia API / `wikimedia/wikipedia` snapshot) + ghép thêm bài **Wikivoyage** (nếu tồn tại).
    - **Chunking theo cấu trúc đề mục (Heading-aware chunking theo `M4-RAG` [@anugraha2026m4rag] Sec. 2.3):** tách theo từng mục (`Lịch sử`, `Kiến trúc`, `Văn hóa`, `Tham quan`), loại bảng/script, giữ metadata `(poi_qid, lang, source, section_heading, chunk_id)` → ước tính **~15.000–30.000 đoạn văn**, lập chỉ mục `BGE-M3` + Faiss trong **<15 phút trên RTX 5060**!
  - **Bước 2 — Thiết kế Tập Kiểm thử (`pilot` / `dev` / `test`) & Phân loại Xung đột:**
    - Chọn **100 POIs** × 6–8 ngôn ngữ đích (hoặc chia stratified: `pilot` = 15 mẫu, `dev` = 60 mẫu, `test` = 240–320 mẫu thuyết minh — vừa đủ ý nghĩa thống kê, vừa giữ tổng chi phí API LLM rất thấp!).
    - Thiết kế **2 lớp kịch bản kiểm thử xung đột** (bắt buộc có cả ca **không xung đột** để đo False Positive Rate theo bài học `WikiContradict` Sec. 4!):
      1. **Tập Xung đột Có kiểm soát (*Controlled Cross-lingual Conflicts*, ~60% tập conflict):** Tiêm nhiễu có kiểm soát vào 1 nguồn ngôn ngữ $L_s$ dựa trên 4 nhóm du lịch thực tế (kế thừa phân loại `WikiContradict` Type I & `ConflictBank`): *(i) Năm xây dựng / Niên đại (Temporal/Date)*, *(ii) Con số / Kích thước / Giá vé (Numerical)*, *(iii) Nhân vật / Triều đại / Kiến trúc sư (Entity/Attribution)*, và *(iv) Xung đột ẩn cần suy luận (Implicit)*. Có **ground-truth chính xác 100%** để đo `Conflict Precision / Recall / F1`!
      2. **Tập Xung đột Tự nhiên (*Natural Cross-lingual / Cross-source Audit*, ~40%):** Chạy `X-FACTALIGN` (`BGE-M3`/`LaBSE` + hubness correction) tự động dò các cặp chênh lệch thật giữa các bản ngôn ngữ Wikipedia & Wikivoyage (như ngày thành lập, số lượng công trình, giờ mở cửa) rồi **kiểm duyệt thủ công ~40–60 ca trên tiếng Việt & tiếng Anh** làm tập kiểm chứng thực tế!
      3. **Tập Không Xung đột (*Conflict-Free Control Split*):** ~30–40% mẫu hoàn toàn nhất quán để đo tỷ lệ báo động giả (*False Alarm Rate*) và đảm bảo hệ thống không làm giảm chất lượng thuyết minh bình thường (bài học từ `FaithfulRAG` Table 2).

#### 2. Ngân sách Phần cứng (RTX 5060 — 8 GB VRAM) & Chi phí API LLM
- **Chạy 100% Local trên RTX 5060 (Chi phí = \$0):**
  - *Retrieval (Trụ cột 1):* `BAAI/bge-m3` (~568M, ~1.14 GB FP16, MIT) + `BAAI/bge-reranker-v2-m3` (~568M, ~1.14 GB FP16, Apache-2.0) hoặc `Alibaba-NLP/gte-multilingual-base` (~305M, ~0.6 GB FP16).
  - *Alignment / NLI Candidate Filtering (Trụ cột 2 & 3):* `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (~278M, ~0.56 GB FP16, MIT) + `MiniCheck-FT5` (~770M, ~1.5 GB FP16, cho baseline Translate-to-EN).
  - *Tổng VRAM đỉnh:* Nếu nạp tuần tự theo từng giai đoạn pipeline (index → retrieve/rerank → align/NLI), đỉnh VRAM chỉ **~2.0–3.0 GB**, an toàn tuyệt đối trên laptop RTX 5060 8 GB!
- **Dùng API LLM chi phí thấp/miễn phí (Gemini Flash / OpenRouter) có cache JSONL:**
  - Chỉ gọi API cho: (1) sinh thuyết minh có cấu trúc (*Select-Verify-Narrate*), (2) xác minh bậc 2 cho các cặp *ứng viên nghi xung đột* đã qua bộ lọc local (cắt >80% số lần gọi API so với kiểm tra vét cạn), và (3) chấm LLM-as-a-Judge có hiệu chuẩn.
  - *Ước tính tải thực nghiệm toàn khóa luận:* ~300 mẫu `test` × ~5 cấu hình (Baselines + Ablations) × ~2–3 lượt gọi/mẫu ≈ **3.000–4.500 requests** (~3–5 triệu tokens tổng cả vào/ra) → chi phí ước tính **\$0 (free tier Gemini) đến <\$5–\$10** nếu cache đầy đủ!

---

### (c) Đề xuất 3 Câu hỏi Nghiên cứu (Research Questions — RQs) dự kiến để Chốt với GVHD

Ba câu hỏi dưới đây được thiết kế **khớp 1-1 với 3 trụ cột kỹ thuật**, có mốc so sánh rõ ràng trên cả **Public Benchmarks** lẫn **Tập Du lịch 6–8 ngôn ngữ**, và trả lời được trọn vẹn trong 3–4 tháng:

- **RQ1 (Trụ cột 1 — Cross-lingual Retrieval & Language Fairness):**
  > *Trong bài toán thuyết minh du lịch đa ngôn ngữ (nơi tri thức bản địa phân bố bất đối xứng giữa các phiên bản ngôn ngữ), chiến lược truy xuất và xếp hạng lại cân bằng ngôn ngữ (hybrid `BGE-M3` + training-free language-balanced reranking) cải thiện độ phủ bằng chứng xuyên ngữ (`Recall@k`, `nDCG@k`) và giảm thiên lệch ngôn ngữ (`PEER`, `nr/cr`) như thế nào so với truy xuất đơn ngữ (`qlang`), dịch truy vấn (`tRAG`) và reranker tiêu chuẩn trên `BordIRLines` và tập du lịch 6–8 ngôn ngữ?*

- **RQ2 (Trụ cột 2 — Cross-lingual Evidence Alignment & Grounded Narration):**
  > *Việc tích hợp cơ chế căn chỉnh bằng chứng xuyên ngôn ngữ (phân rã mệnh đề + ghép cặp hiệu chỉnh hubness kiểu `X-FACTALIGN` + sinh theo quy trình `Select-Verify-Narrate`) cải thiện độ trung thực (`Faithfulness` / `Balanced Accuracy`) và chất lượng gắn nguồn (`Citation Precision / Recall / F1`) như thế nào so với RAG trích dẫn thông thường và baseline dịch sang tiếng Anh (`Translate-to-EN + MiniCheck`), đặc biệt trên các cặp ngôn ngữ khác hệ chữ viết và nhóm tài nguyên trung bình như tiếng Việt?*

- **RQ3 (Trụ cột 3 — Cross-lingual Conflict Detection & Trustworthy Disclosure):**
  > *Kiến trúc phát hiện xung đột 2 tầng (bộ lọc NLI/căn chỉnh mệnh đề nhẹ chạy cục bộ kết hợp xác minh có cấu trúc kiểu `Self-Think`) có thể phát hiện chính xác xung đột liên nguồn xuyên ngôn ngữ (cả `Explicit` lẫn `Implicit`) và kiểm soát tỷ lệ báo động giả trên ngữ cảnh nhất quán tốt hơn bao nhiêu so với prompting LLM trực tiếp trên `WikiContradict` và tập du lịch 6–8 ngôn ngữ — và việc minh bạch hóa xung đột tác động ra sao đến độ tin cậy của bản thuyết minh cuối cùng?*

---

## 4. Câu hỏi Phản biện Hội đồng cần Chuẩn bị Trước (Defense-Readiness)

1. *"Tại sao em không dịch toàn bộ kho du lịch sang tiếng Anh rồi dùng các công cụ RAG/MiniCheck/WikiContradict tiếng Anh có sẵn cho đơn giản?"*
   - **Gợi ý hướng trả lời bằng chứng cứ Tầng 2:** (i) `CrossRAG` [@ranaldi2026crossrag] chỉ ra `tRAG` mất tri thức chỉ có ở bản bản địa (*local heroes* trong `InfoGap` [@samir2024infogap]); (ii) `STEMF` [@alfano2026stemf] Table 4 chứng minh thực nghiệm dịch sang tiếng Anh làm **tụt `Balanced Accuracy` -1.8% đến -5.4%** trên ngôn ngữ trung/cao tài nguyên; (iii) dịch thuật ngữ văn hóa–di sản làm sai lệch tên riêng và phá vỡ khả năng truy vết nguồn gốc cho khách du lịch. Và chính khóa luận sẽ chạy **baseline Translate-to-EN** để kiểm chứng trực tiếp đánh đổi này bằng số liệu!
2. *"Vì sao em dám khẳng định phương pháp phát hiện xung đột của mình không tự bịa mâu thuẫn khi nguồn vốn nhất quán?"*
   - **Gợi ý hướng trả lời:** Dẫn thẳng phát hiện từ `WikiContradict` [@hou2024wikicontradict] Sec. 4 (GPT-4 báo động giả tới 56% trên cặp nhất quán) → vì vậy thiết kế của em bắt buộc gồm **tầng lọc căn chỉnh mệnh đề cục bộ** trước khi xác minh và **tập đối chứng `conflict-free`** đo riêng *False Positive Rate*!
3. *"Em không thông thạo hết 6–8 ngôn ngữ thì làm sao đảm bảo việc đánh giá chất lượng thuyết minh là đáng tin cậy?"*
   - **Gợi ý hướng trả lời:** Tách 3 lớp kiểm chứng: (i) chấm tự động đa ngữ có hiệu chuẩn trên public gold set `MEMERAG` + `WikiContradict` + `BordIRLines`; (ii) dùng tập xung đột có kiểm soát (*controlled injection*) có ground-truth chính xác 100% trên mọi ngôn ngữ; và (iii) kiểm tra định tính thủ công sâu trên **tiếng Việt (`vi`) và tiếng Anh (`en`)** (kèm back-translation kiểm chứng chéo lỗi cho các ngôn ngữ còn lại).
