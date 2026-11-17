# Outline slide LLMs · Nhóm 4

**Đề tài:** Large Language Models: Kiến trúc Transformer, quá trình huấn luyện và cơ chế sinh văn bản  
**Học phần:** Deep Learning  
**Cấu trúc:** 25 slide chính. Nội dung kỹ thuật bổ sung đặt ở slide dự phòng.

Câu hỏi xuyên suốt là **làm thế nào để đi từ văn bản thô và một mạng chưa học đến checkpoint có thể sinh văn bản từ prompt?** Ví dụ `HELLO` dùng cho lý thuyết. Cấu hình, code và kết quả Tiny Shakespeare nằm trong cụm thực nghiệm.

~~~mermaid
flowchart TD
    A["Corpus · chia train và validation"] --> B["Tokenizer · input và target"]
    B --> C["Decoder-only · logits"]
    C --> D["Loss · gradient · cập nhật"]
    D --> E["Validation · chọn checkpoint"]
    E --> F["Nạp checkpoint · sinh từ prompt"]
    F --> G["Đánh giá văn bản sinh"]
    E --> H["Hậu huấn luyện tùy mục tiêu"]
~~~

## Chuẩn thiết kế chung · Mẫu đã duyệt từ slide 07

### Khung slide, màu và chữ

- Dùng khung 16:9, lề khoảng 5% mỗi cạnh. Tiêu đề và dòng phụ ở trên, nội dung chính ở giữa, chân trang dành cho Nhóm 4 · Deep Learning · 07/25 (đổi số theo slide) và nguồn khi có.
- Nền xanh navy tối chuyển nhẹ từ `#0B1224` sang `#172344`. Các panel dùng `#14203A` để tách nội dung khỏi nền. Chữ chính `#F4F7FF`, chữ phụ `#BFCBE2`. Cyan `#58DCFF` nhấn luồng dữ liệu và tím `#A895FF` nhấn các khối xử lý. Dùng màu cùng nhãn hoặc ký hiệu để phân biệt.
- Dùng **Be Vietnam Pro** cho tiêu đề và nội dung tiếng Việt, **Aptos** làm font thay thế nếu máy thiếu font. Tiêu đề 32–40 pt, tiêu đề panel 22–26 pt, nội dung 18–22 pt, nhãn và nguồn 12–15 pt. Công thức dùng Equation của PowerPoint. Dùng Consolas cho code, tensor shape và token IDs.
- Các khối 3D dùng cùng góc nhìn isometric, ánh sáng từ trên trái và viền sáng nhẹ. Đặt nhãn và mũi tên phẳng để dễ đọc. Ưu tiên bảng và ma trận phẳng khi người xem cần đối chiếu giá trị theo hàng hoặc cột.

### Chọn bố cục theo nội dung

| Bố cục | Khi dùng | Cách dựng |
| --- | --- | --- |
| Sơ đồ làm trung tâm | Slide 07, 08, 16 | Dành vùng giữa cho luồng xử lý. Đặt tên thao tác và shape sát khối tương ứng. Dành chiều sâu 3D cho đối tượng chính. |
| Chữ đi cùng hình | Slide 04, 15, 18, 24 | Chia khoảng 60% cho chữ hoặc bảng và 40% cho hình. Dùng 2–3 nhóm ý có tiêu đề nhỏ. Nếu chữ dài, thu gọn hình để nhường chỗ cho nội dung. |
| Từng bước tính hoặc đối chiếu | Slide 10, 12, 13, 17, 19 | Dùng ma trận, bảng hoặc panel phẳng làm vùng chính. Tô một hàng, cột hoặc bước ở mỗi nhịp trình bày. Giữ các giá trị, công thức và chú thích điều kiện cạnh hình. |
| Bằng chứng thực nghiệm | Slide 20–23 | Dùng bảng cấu hình, đồ thị, code hoặc hộp văn bản đầu ra theo outline. Căn các mẫu đầu ra song song nếu cần so sánh. Gắn nhãn cấu hình và giữ nguyên văn mẫu trích. |

### Quy tắc giữ chữ trên slide nhiều nội dung

- Xem mục **Trên slide** của từng trang là danh sách nội dung cần giữ. Giữ định nghĩa, điều kiện, công thức, đơn vị, nhãn bảng và giới hạn cần thiết để hiểu đúng. Dùng **Lời dẫn** cho phần diễn giải thêm.
- Khi thiếu chỗ, thu gọn phần minh họa, mở rộng panel chữ và ngắt nội dung theo nhóm ý. Có thể cho các nhóm ý hiện lần lượt khi nói và giữ đủ chữ ở trạng thái cuối. Chữ, công thức và bảng nên là đối tượng chỉnh sửa được trong PowerPoint.
- **Mẫu slide 07:** Đặt luồng Token IDs → Embedding + vị trí → Decoder blocks → LayerNorm cuối → Prediction head → Logits ở giữa. Gắn shape đúng vị trí theo outline.
- **Mẫu slide 10:** Đặt ma trận attention ở bên trái, dành panel bên phải cho thứ tự phép tính và ví dụ hàng B. Giữ điểm sau mask, trọng số và đầu ra `10/3` trên slide.
- **Mẫu slide 23:** Dành phần lớn diện tích cho hai mẫu đầu ra và chú thích cách đối chiếu. Dùng nền panel phẳng để giữ nguyên xuống dòng và dễ đọc phần giới hạn.

### Kiểm tra trước khi ghép slide

- So từng trang với mục **Trên slide** và kiểm tra chữ, công thức, nguồn ở chế độ trình chiếu.
- Kiểm tra sự nhất quán của nền, font, lề, màu nhấn, chân trang và phối cảnh 3D.
- Phân biệt rõ ví dụ lý thuyết với code, cấu hình và kết quả thực nghiệm. Giữ rõ nhãn **minh họa** hoặc **thực nghiệm** khi người xem có thể nhầm.

## A. Đặt bài toán và chuẩn bị dữ liệu · Slide 01–06

### 01 · Large Language Models

- **Trên slide:** Tên đề tài, học phần và Nhóm 4.
- **Hình:** Một chuỗi token đang được nối dài, với vị trí kế tiếp để trống.
- **Lời dẫn:** “Nhóm sẽ đi từ văn bản thô đến một mô hình có thể tự sinh văn bản, rồi xem đầu ra đó tốt đến đâu.”

### 02 · LLM học gì từ văn bản?

- **Trên slide:** Mô hình học phân phối xác suất của token tiếp theo dựa trên tiền tố.
- **Hình:** “Trời mưa nên tôi mang…” và ba ứng viên với xác suất minh họa. Ghi chú rằng token tùy tokenizer.
- **Lời dẫn:** “Cùng một ngữ cảnh có thể có nhiều phần tiếp nối. Mô hình chấm điểm tất cả ứng viên.”

### 03 · Chữ “Large” nằm ở đâu?

- **Trên slide:** Ba đại lượng gồm số tham số, lượng dữ liệu và ngân sách tính toán.
- **Hình:** Ba khối có nhãn **Tham số**, **Dữ liệu**, **Compute**, nối vào **Huấn luyện**.
- **Lời dẫn:** “Số tham số chỉ là một trục. Lượng token và compute quyết định mạng nhận được bao nhiêu tín hiệu học.”

### 04 · Vì sao chọn Transformer decoder-only?

- **Trên slide:** RNN/LSTM truyền trạng thái tuần tự. Attention cho phép các vị trí trao đổi thông tin trực tiếp. Định vị ngắn encoder-only, encoder–decoder và decoder-only.
- **Hình:** Bảng ba hàng. Tô nổi decoder-only với **causal self-attention → dự đoán tiếp trên cùng chuỗi**.
- **Lời dẫn:** “Nhóm tập trung vào decoder-only vì cùng một kiến trúc phục vụ dự đoán token trong huấn luyện và sinh tiếp từ prompt.”

### 05 · Từ văn bản đến token IDs

- **Trên slide:** Corpus → chia train/validation → chuẩn bị tokenizer → mã hóa từng tập. Nếu tokenizer cần học vocabulary, dùng phần train.
- **Hình:** Vẽ ranh giới giữa hai tập, rồi phóng to ví dụ tokenizer ký tự `HELLO → [0, 1, 2, 2, 3]`. Đây là ID giả định.
- **Lời dẫn:** “Chia tập trước khi tạo cửa sổ. Sau đó, tokenizer chuyển văn bản của mỗi tập thành dãy số nguyên.”

### 06 · Tạo input và target cho next-token prediction

- **Trên slide:** Cắt cửa sổ T + 1 token nằm trọn trong một tập. Tạo input và target dài T bằng hai lát cắt lệch một vị trí. Batch có hai tensor IDs dạng `[B, T]`.
- **Hình:** Hai hàng `H E L L` và `E L L O` căn theo cột. Tô cột thứ hai và ghi **đọc HE, dự đoán L**.
- **Lời dẫn:** “Dãy target lấy trực tiếp từ văn bản. Mỗi cột xác định token phải dự đoán ở vị trí đó.”

## B. Kiến trúc Transformer decoder-only · Slide 07–11

### 07 · Toàn cảnh decoder-only

- **Trên slide:** Token IDs → token embedding + thông tin vị trí → các block → LayerNorm cuối → prediction head → logits. Custom model bắt đầu với trọng số khởi tạo.
- **Hình:** Gắn shape `[B, T]` ở input, `[B, T, d]` ở embedding và block, `[B, T, V]` ở logits. Khoanh một block để mở ở slide 08.
- **Lời dẫn:** “Kiến trúc xác định cách tính logits. Chất lượng dự đoán thay đổi khi trọng số được huấn luyện.”

### 08 · Bên trong một block Pre-LN

- **Trên slide:** LayerNorm trước attention và trước FFN. Mỗi nhánh cộng residual. Đánh dấu dropout ở đầu ra nhánh trong biến thể đang trình bày.
- **Hình:** Vẽ hai đường đi tắt residual. Đầu vào và đầu ra block cùng shape `[B, T, d]`.
- **Lời dẫn:** “Attention trộn thông tin từ các vị trí hợp lệ. FFN biến đổi đặc trưng tại từng vị trí.”

### 09 · Query, Key và Value làm gì?

- **Trên slide:** Q, K và V là các phép chiếu học được từ biểu diễn đầu vào. Query và Key tạo điểm so khớp. Value là nội dung được trộn.
- **Hình:** Dùng ba vị trí A, B, C. Vẽ query tại B so với ba key, rồi tách đường đi của value.
- **Lời dẫn:** “Điểm so khớp quyết định lấy bao nhiêu thông tin từ từng vị trí.”

### 10 · Causal attention tính từng bước

- **Trên slide:** Tích vô hướng → chia cho căn bậc hai của chiều key → causal mask → Softmax theo hàng → tổng có trọng số của Value.
- **Hình:** Ma trận ba token. Hiện từng bước cho hàng B. Trong ví dụ một chiều, điểm sau mask là `(0, ln 2, −∞)`, trọng số là `(1/3, 2/3, 0)`. Với value `(2, 4, 8)`, đầu ra ở B là `10/3`.
- **Lời dẫn:** “B được dùng A và B. C ở tương lai nên có trọng số bằng 0.”

### 11 · Từ nhiều head đến logits

- **Trên slide:** Ghép kết quả các head rồi chiếu đầu ra. FFN giữ chiều cuối của block là d. Sau các block và LayerNorm cuối, prediction head chiếu d thành V.
- **Hình:** Hai head minh họa hội tụ vào phép ghép. Ở cuối, vẽ bảng embedding và head dùng chung trọng số trong biến thể có weight tying.
- **Lời dẫn:** “Mỗi vị trí cuối cùng có một vector V điểm. Mỗi điểm tương ứng một token ứng viên.”

## C. Huấn luyện, sinh và đánh giá · Slide 12–19

### 12 · Một lượt forward khi train

- **Trên slide:** Teacher forcing dùng tiền tố thật. Causal mask cho mỗi vị trí chỉ đọc chính nó và các vị trí trước.
- **Hình:** Input `HELL`, target `ELLO`. Sau `HE`, giả sử mô hình chấm `R` cao nhất. Cột kế vẫn đọc `HEL` từ input thật.
- **Lời dẫn:** “Dự đoán sai tạo tín hiệu để học. Các vị trí còn lại vẫn nhận văn bản đã nạp từ đầu.”

### 13 · Cross-entropy chấm dự đoán thế nào?

- **Trên slide:** Tại vị trí đọc `HE`, target là `L`. Xác suất 10% cho L tạo NLL khoảng 2,30. Xác suất 50% tạo NLL khoảng 0,69. Loss của batch tổng hợp trên các target hợp lệ.
- **Hình:** Hai thanh xác suất gán cho L với giá trị loss đi kèm. Gắn nhãn **Softmax theo từ vựng** nếu minh họa xác suất từ logits.
- **Lời dẫn:** “Ta nhìn xác suất gán cho đáp án thật, kể cả khi ứng viên đứng đầu là token khác.”

### 14 · Khi nào trọng số thay đổi?

- **Trên slide:** Forward → loss → backward → clip nếu dùng → optimizer step. Validation chạy theo lịch, rồi chọn checkpoint theo tiêu chí.
- **Hình:** Phân biệt **backward tính gradient** với **optimizer cập nhật trọng số**. Vẽ nhánh validation dẫn đến **checkpoint đã học** và vòng quay lại batch kế tiếp.
- **Lời dẫn:** “Gradient cho biết hướng chỉnh. Sau optimizer step, trọng số mới được dùng cho batch kế tiếp.”

### 15 · Hậu huấn luyện là một hướng tùy mục tiêu

- **Trên slide:** Base model có thể dùng để viết tiếp văn bản. Hậu huấn luyện có thể điều chỉnh hành vi làm theo chỉ dẫn bằng SFT và tín hiệu ưu tiên.
- **Hình:** Từ base model rẽ hai nhánh **Viết tiếp trực tiếp** và **Hậu huấn luyện**. Dùng một yêu cầu tóm tắt để phân biệt câu mẫu SFT với cặp phản hồi được xếp hạng.
- **Lời dẫn:** “Tùy mục tiêu, ta có thể dùng base model hoặc huấn luyện thêm với dữ liệu chỉ dẫn.”

### 16 · Nạp checkpoint và sinh từ prompt

- **Trên slide:** Prompt + checkpoint đã nạp → token IDs → logits vị trí cuối → chọn một token → nối vào ngữ cảnh → kiểm tra dừng.
- **Hình:** Từ `HE`, nhánh chọn L tạo `HEL`, nhánh chọn R tạo `HER`. Cả hai quay về tính logits cho ngữ cảnh mới. Ghi `max_new_tokens` và EOS nếu mô hình hỗ trợ.
- **Lời dẫn:** “Lần này token vừa chọn thực sự trở thành input của lượt sau.”

### 17 · Greedy và sampling chọn token ra sao?

- **Trên slide:** Dùng một bộ logits. Greedy lấy argmax. Sampling điều chỉnh temperature, có thể lọc ứng viên rồi lấy mẫu từ phân phối đã chuẩn hóa.
- **Hình:** Phân phối minh họa `0,50 / 0,25 / 0,15 / 0,10`. Top-k với k = 2 giữ hai token. Top-p với p = 0,80 giữ ba token vì tổng tăng từ 0,75 lên 0,90.
- **Lời dẫn:** “Temperature đổi độ tập trung. Top-k và top-p đổi tập ứng viên. Sau đó sampling mới rút token.”

### 18 · Cửa sổ ngữ cảnh và KV cache

- **Trên slide:** Prompt, chỉ dẫn và phần đã sinh đều chiếm ngữ cảnh. Prefill xử lý prompt, decode có thể dùng lại Key/Value đã lưu.
- **Hình:** Một cửa sổ đánh dấu token được dùng. Bên dưới vẽ K/V của các token cũ và K/V của token mới.
- **Lời dẫn:** “Cache giảm tính lại phần cũ và tốn thêm bộ nhớ. Giới hạn ngữ cảnh vẫn do thiết lập của mô hình quyết định.”

### 19 · Đánh giá đầu ra theo hai cách

- **Trên slide:** Forward trả logits. Nhánh đánh giá đối chiếu token thật để tính loss/PPL. Nhánh sinh chọn và giải mã token, rồi đánh giá văn bản theo tiêu chí tác vụ.
- **Hình:** Sơ đồ hai nhánh. Gắn **mạch lạc, mức lặp, bám prompt** vào nhánh văn bản.
- **Lời dẫn:** “Loss và PPL đo dự đoán token. Văn bản sinh cần được xem riêng để đánh giá chất lượng đầu ra.”

## D. Thực nghiệm, giới hạn và kết luận · Slide 20–25

### 20 · Thiết kế thực nghiệm của Nhóm 4

- **Trên slide:** Tiny Shakespeare → chia train/validation → tokenizer ký tự → custom decoder-only → checkpoint → đánh giá và sinh. Cấu hình chính gồm 2 block, 4 head, context 128, 421.632 tham số.
- **Hình:** Pipeline với ba nhãn **Q1 · Quá trình học**, **Q2 · Decoding**, **Q3 · Đối chiếu GPT-2**.
- **Lời dẫn:** “Ba câu hỏi tách việc mô hình học được gì khỏi cách lựa chọn token ảnh hưởng đầu ra.”
- **Nguồn:** Chương 8, `configs/baseline.json`, `data/processed/metadata.json`.

### 21 · Q1 · Mô hình học được gì?

- **Trên slide:** Biểu đồ **train eval loss** và **validation loss** theo optimizer step. Đánh dấu step 900 có validation loss thấp nhất trong 11 mốc. Step 1.000 là mốc cuối. Mỗi mốc validation đo trên 4.096 target token.
- **Hình:** Hai đường loss, highlight step 900 và ghi chú phạm vi đo. Có thể chú thích PPL validation từ 66,06 ở step 0 xuống 11,29 ở step 1.000.
- **Lời dẫn:** “Trên phần validation được đo, mô hình gán xác suất cao hơn cho token thật sau khi huấn luyện.”
- **Nguồn:** `outputs/metrics/training.csv`.

### 22 · Q2 · Cùng checkpoint, đổi cách sinh

- **Trên slide:** Prompt `ROMEO:\n`, cùng custom checkpoint và ngân sách 100 token. Có sáu thiết lập × ba seed sinh. Hiện trích đoạn greedy và sampling, kèm cấu hình và seed.
- **Hình:** Hai cột output thật. Highlight greedy lặp “the”. Bên dưới đặt hai dòng code tương ứng từ `src/generate.py`: `argmax` và `torch.multinomial`.
- **Lời dẫn:** “Khi giữ trọng số cố định, đổi quy tắc chọn token vẫn làm văn bản thay đổi. Ba seed ở đây là ba lượt sinh.”
- **Nguồn:** `outputs/samples/q2_custom.json`, `src/generate.py`.

### 23 · Q3 · Đối chiếu với GPT-2 pretrained

- **Trên slide:** Đặt hai mẫu cùng prompt và seed cạnh nhau. Chú thích những đoạn dễ đọc, lặp hoặc lệch prompt. Nếu đưa mẫu JULIET, ghi rõ đây là Q3 Extended.
- **Hình:** Hai khối văn bản trích nguyên nguồn, ghi tên mô hình và cấu hình. Ghi chú ngân sách cùng số token có thể cho độ dài ký tự khác nhau.
- **Lời dẫn:** “Các hệ thống khác đồng thời về dữ liệu, tokenizer và quy mô. Ta dùng các mẫu để quan sát hành vi trong điều kiện đã chạy.”
- **Nguồn:** `outputs/samples/q3_comparison.json`, `outputs/samples/q3_extended.json`.

### 24 · Quy mô, năng lực và giới hạn

- **Trên slide:** Scaling laws mô tả xu hướng loss trong điều kiện khảo sát. Tác vụ thực tế cần đo riêng. Ngữ cảnh dài và sinh nhiều token ảnh hưởng chi phí. Đầu ra có thể mạch lạc nhưng thiếu căn cứ.
- **Hình:** Ba khối **Chất lượng dự đoán**, **Chi phí suy luận**, **Độ tin cậy theo tác vụ**.
- **Lời dẫn:** “Thực nghiệm quan sát được khác biệt đầu ra giữa hai hệ thống. Muốn tách tác động của quy mô cần kiểm soát các yếu tố còn lại.”

### 25 · Kết luận

- **Trên slide:** Tóm mạch **kiến trúc → huấn luyện → checkpoint → sinh → đánh giá**. Nêu kết quả theo hai lớp: loss validation giảm trên phần đã đo, còn mẫu sinh vẫn có thể lặp hoặc lệch prompt.
- **Hình:** Sơ đồ tổng quan rút gọn, dùng lại ký hiệu và màu của các slide trước.
- **Lời dẫn:** “Từ một mạng khởi tạo, ta đã tạo được pipeline học dự đoán token và sinh từ prompt. Loss và mẫu sinh cho thấy hai mặt khác nhau của kết quả.”

## Slide dự phòng

| Chủ đề | Nội dung |
|---|---|
| Đếm tham số | Công thức mỗi block và tổng mô hình. Đối chiếu 421.632 tham số của custom model. |
| Chi tiết huấn luyện | AdamW, batch/step/epoch, clipping, validation và resume. |
| Hậu huấn luyện | SFT, PPO, DPO và vai trò của LoRA. |
| Decoding mở rộng | Beam search, điểm cấp chuỗi và ví dụ đổi thứ tự top-k/top-p. |
| KV cache | Công thức bộ nhớ và ước tính lý thuyết theo cấu hình. Ghi rõ custom model chưa hiện thực cache. |
| Kiểm chứng và tái lập | Mã nguồn, test, lệnh chạy, cấu hình, CSV và JSON đầy đủ trong Chương 8. |

## Quy trình dựng slide

1. **Dựng mẫu 07, 10 và 16** để chốt cách vẽ tensor, làm nổi từng bước attention và thể hiện vòng lặp sinh.
2. **Dựng theo cụm A → B → C → D.** Giữ ký hiệu nhất quán. Dùng cùng quy ước thị giác cho input, target, vị trí bị mask và token được chọn.
3. **Đưa bằng chứng thực nghiệm vào slide 20–23.** Trích code cạnh kết quả nó tạo ra, gắn nguồn cho mỗi biểu đồ và mẫu sinh.
4. **Rà lần cuối.** Kiểm tra thứ tự chia tập, shape, causal mask, thời điểm cập nhật trọng số, cách nạp checkpoint, điều kiện dừng và phạm vi kết luận của Q1–Q3.
