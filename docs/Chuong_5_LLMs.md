# Chương 5. Huấn luyện và hậu huấn luyện

Mô hình ngôn ngữ tự hồi quy học bằng cách chấm điểm các token ứng viên, đo mức độ khớp với token thật và cập nhật tham số để giảm sai số. **Tiền huấn luyện** xây dựng năng lực mô hình hóa ngôn ngữ. **Hậu huấn luyện** có thể tiếp tục điều chỉnh cách mô hình làm theo yêu cầu và phản hồi người dùng.

## 5.1. Mục tiêu học [LT]

Trong dự đoán token tiếp theo, dữ liệu tự cung cấp target. Với chuỗi ký tự **HELLO**, input là **HELL** và target là **ELLO**. Ở vị trí chứa **E**, mô hình đọc tiền tố **HE** và được yêu cầu dự đoán **L**. Đây là **học tự giám sát** vì target được trích từ chính văn bản.

Gọi N là số vị trí target được tính loss trong batch, yᵢ là token thật tại vị trí thứ i và cᵢ là ngữ cảnh mà mô hình được phép dùng. Với log tự nhiên, **negative log-likelihood (NLL) trung bình** được đo bằng nat trên mỗi token.

$$
\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\ln P_{\theta}(y_i\mid c_i)
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\ln P_{\theta}(y_i\mid c_i)
~~~

Với target là một token đúng duy nhất, cross-entropy tại vị trí đó bằng âm log xác suất mà mô hình gán cho token đúng.

| Xác suất gán cho token đúng | NLL của vị trí |
|---:|---:|
| 0,50 | 0,693 nat |
| 0,10 | 2,303 nat |

Mô hình chịu loss lớn hơn khi gán xác suất thấp hơn cho token thật. Nếu hàm cross-entropy nhận **logits**, truyền điểm số thô cùng target ID vào hàm. Hàm tự thực hiện phép tính tương đương log-softmax rồi lấy âm log xác suất của target. Chiều chuẩn hóa là **từ vựng**.

*Ví dụ tại vị trí đọc E. Target ID xác định phần tử cần lấy trong vector log-xác suất.*

~~~mermaid
flowchart TD
    L["Logits trên từ vựng"] --> S["Log-softmax theo từ vựng"]
    S --> P["Lấy log-xác suất tại ID của L"]
    T["Target ID của L"] --> P
    P --> N["Đổi dấu · NLL của vị trí"]
~~~

## 5.2. Teacher forcing [LT]

Trong huấn luyện dự đoán token, **teacher forcing** cung cấp tiền tố thật từ dữ liệu. Ví dụ, khi học dự đoán **O** trong **HELLO**, mô hình nhận **HELL** dù dự đoán của nó ở một vị trí trước đó có thể sai. Với causal mask, mô hình có thể tính các dự đoán cho nhiều vị trí trong một lượt forward mà mỗi vị trí chỉ dùng tiền tố hợp lệ.

Khi sinh, nếu mô hình nhận **HE** rồi chọn **R**, dự đoán sau dựa trên **HER**. Khác biệt về ngữ cảnh giải thích vì sao loss thấp trên tiền tố thật vẫn có thể đi kèm hiện tượng lặp hoặc lệch hướng khi mô hình tự sinh một chuỗi dài. Đây là một cơ chế có thể góp phần tạo ra hiện tượng đó.

*Hai chế độ dùng cùng quy tắc dự đoán token tiếp theo. Nguồn cung cấp token để nối vào tiền tố khác nhau.*

~~~mermaid
flowchart TD
    H["Tiền tố minh họa · HE"] --> T["Huấn luyện · token thật L"]
    H --> G["Sinh văn bản · giả sử chọn R"]
    T --> X["Tiền tố thật tiếp theo · HEL"]
    G --> Y["Tiền tố tự sinh tiếp theo · HER"]
~~~

## 5.3. Chu trình cập nhật [LT]

Một lượt forward tạo logits ở nhiều vị trí trong batch. Cross-entropy gộp sai số tại các target hợp lệ thành một loss trung bình. Backward truyền tín hiệu từ loss này về các tham số. Optimizer dùng gradient để cập nhật trọng số.

~~~mermaid
flowchart TD
    A["Lấy batch input và target"] --> Z["Xóa gradient cũ"]
    Z --> F["Forward và tính loss"]
    F --> B["Backward và clip nếu dùng"]
    B --> U["Optimizer cập nhật tham số"]
    U --> E{"Đến mốc đánh giá?"}
    E -->|Có| V["Tính validation loss"]
    V --> K["Lưu checkpoint theo tiêu chí"]
    K --> D{"Đã đến điều kiện dừng?"}
    E -->|Chưa| D
    D -->|Chưa| A
    D -->|Rồi| S["Kết thúc huấn luyện"]
~~~

Sơ đồ minh họa vòng lặp dùng một batch cho mỗi lần cập nhật. Validation chạy sau optimizer step tại các mốc đã định. Kết quả đánh giá có thể dùng để cập nhật checkpoint tốt nhất. Nếu còn bước huấn luyện, mô hình trở lại chế độ train trước batch kế tiếp.

| Bước | Điều xảy ra |
|---|---|
| **zero_grad** | Xóa gradient còn lại từ lần cập nhật trước. |
| **Forward** | Dùng tham số hiện tại để tính logits. |
| **Loss** | Đo sai số dự đoán trên các target hợp lệ. |
| **Backward** | Tính gradient của loss theo tham số. Trọng số vẫn giữ giá trị cũ tại thời điểm này. |
| **Gradient clipping** | Nếu dùng clipping theo norm và norm vượt ngưỡng, co các gradient để giới hạn norm chung trước khi cập nhật. |
| **Optimizer step** | Dùng gradient và trạng thái của optimizer để cập nhật các tham số được phép học. |

Quy tắc gradient descent đơn giản minh họa hướng cập nhật. Ở đây θ là tham số, s là chỉ số lần cập nhật, η là learning rate và gradient được tính tại θₛ.

$$
\theta_{s+1}=\theta_s-\eta\nabla_{\theta}\mathcal{L}(\theta_s)
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
\theta_{s+1}=\theta_s-\eta\nabla_{\theta}\mathcal{L}(\theta_s)
~~~

**AdamW** dùng trung bình động của gradient và bình phương gradient để điều chỉnh bước cập nhật, đồng thời áp dụng weight decay tách khỏi phần cập nhật thích nghi theo gradient. Gradient clipping giới hạn độ lớn gradient đầu vào của optimizer. Learning rate điều khiển quy mô bước cập nhật. [22][adamw]

**Ví dụ một lần cập nhật.** Giả sử hai tham số hiện là **(2, −1)** và backward tính gradient **(3, 4)**. Norm L2 chung bằng **√(3² + 4²) = 5**. Nếu ngưỡng clipping là **2**, cả vector gradient được nhân với **2/5**, thành **(1.2, 1.6)**. Với gradient descent và learning rate **0,1**, optimizer trừ **0,1** lần gradient đã clip, cho tham số mới **(1.88, −1.16)**. Gradient đổi ở bước clipping, còn trọng số chỉ đổi ở bước optimizer. Đây là phép tính minh họa cho gradient descent. AdamW dùng thêm các moment tích lũy để xác định bước đi cho từng tham số.

## 5.4. Batch, step và epoch [LT]

| Khái niệm | Ý nghĩa |
|---|---|
| **Batch** | Nhóm các mẫu được xử lý cùng nhau. |
| **Optimizer step** | Một lần optimizer cập nhật tham số. Nếu tích lũy gradient qua nhiều batch nhỏ, nhiều lượt forward và backward có thể dẫn đến một lần cập nhật. |
| **Epoch** | Một lượt duyệt qua toàn bộ tập mẫu huấn luyện đã xác định. |

Nếu lấy cửa sổ ngẫu nhiên có hoàn lại, một cửa sổ có thể được chọn nhiều lần và cửa sổ khác có thể chưa được chọn. Trong thiết lập đó, số **optimizer steps** và số **token đã xử lý** mô tả tiến độ trực tiếp hơn một số epoch quy đổi tùy ý.

**Learning rate scheduler** điều chỉnh learning rate trong quá trình huấn luyện. **Warmup** là giai đoạn tăng dần learning rate từ giá trị ban đầu thấp hơn đến mức đặt trước. Cả hai là lựa chọn thiết kế của lịch huấn luyện.

**Ví dụ phân biệt batch và step.** Giả sử một epoch có **96 cửa sổ**, mỗi cửa sổ có **32 token đích hợp lệ**. Mỗi microbatch chứa **8 cửa sổ** và mô hình tích lũy gradient qua **3 microbatch** trước khi cập nhật.

| Đại lượng | Kết quả |
|---|---:|
| Số lượt forward và backward trong một epoch | 96 / 8 = **12** |
| Số lần cập nhật optimizer | 12 / 3 = **4** |
| Số token đóng góp vào mỗi lần cập nhật | 8 × 3 × 32 = **768** |
| Số token đích được xử lý trong một epoch | 96 × 32 = **3.072** |

Với ba microbatch có cùng số token hợp lệ, chia loss trung bình của mỗi microbatch cho **3** trước backward để gradient tích lũy bằng gradient trung bình trên cả nhóm. Nếu số token hợp lệ khác nhau, phải tính trung bình theo tổng số token hợp lệ. Khi lịch learning rate được định nghĩa theo **optimizer step**, lịch tiến một nhịp sau mỗi lần cập nhật thực sự, tức **4 nhịp** trong ví dụ này.

Một vòng lặp cơ bản có thể dùng một batch cho mỗi optimizer step và learning rate cố định. Gradient accumulation, scheduler và warmup là các lựa chọn tùy cấu hình.

## 5.5. Khả năng tổng quát hóa [LT]

Train loss đo mức độ khớp trên dữ liệu dùng để cập nhật tham số. Validation loss cho biết mô hình dự đoán ra sao trên dữ liệu giữ riêng. Nếu train loss tiếp tục giảm trong khi validation loss tăng qua nhiều lần đo, đó có thể là dấu hiệu overfitting.

**Dropout** ngẫu nhiên đưa một phần kích hoạt về 0 trong huấn luyện. **Weight decay** tạo xu hướng làm nhỏ các trọng số được áp dụng decay. Khi đo validation loss, mô hình chạy ở chế độ đánh giá để tắt dropout và phép tính chạy ngoài cơ chế theo dõi gradient. Hai thao tác này phục vụ hai mục đích riêng.

**Ví dụ đọc validation loss.** Các số dưới đây là giả định, cùng tính theo NLL trung bình trên mỗi token.

| Optimizer step | Train loss | Validation loss |
|---:|---:|---:|
| 100 | 2,10 | 2,25 |
| 200 | 1,70 | **1,95** |
| 300 | 1,45 | 2,08 |

Nếu tiêu chí chọn checkpoint là validation loss thấp nhất, chọn **step 200** trong ba mốc đã đo. Để so sánh công bằng, dùng cùng tập validation, tokenizer, quy tắc tạo cửa sổ và mask. Khi các batch validation có số token hợp lệ khác nhau, cộng NLL của các token hợp lệ rồi chia cho tổng số token hợp lệ. Cách này tránh cho batch ngắn và batch dài có trọng số bằng nhau khi lấy trung bình.

Checkpoint tốt nhất theo validation loss lưu mô hình đạt loss thấp nhất trong các mốc đã đo. Checkpoint mới nhất phục vụ việc tiếp tục từ mốc được lưu gần nhất.

## 5.6. Checkpoint và tiếp tục huấn luyện [LT]

| Mục đích | Trạng thái cần giữ |
|---|---|
| **Chạy suy luận** | Trọng số, cấu hình kiến trúc và tokenizer tương ứng. |
| **Tiếp tục huấn luyện** | Thêm trạng thái optimizer, vị trí trong tiến trình, trạng thái ngẫu nhiên và trạng thái scheduler hoặc bộ lấy mẫu nếu có. |

Ví dụ, chỉ nạp lại trọng số rồi khởi tạo AdamW mới sẽ làm mất các trung bình động đã tích lũy. Để kiểm tra khả năng resume, so sánh một lượt chạy liên tục với một lượt dừng ở cùng mốc rồi nạp checkpoint, trong cùng điều kiện và thiết lập xác định. Kiểm tra batch kế tiếp, learning rate và diễn biến loss để phát hiện trạng thái còn thiếu.

**Ví dụ kiểm tra resume.** Lưu checkpoint ngay sau lần cập nhật **200** và trước khi lấy batch kế tiếp. Khi nạp lại, khôi phục moment của AdamW, vị trí của scheduler, trạng thái ngẫu nhiên và vị trí lấy mẫu để tái tạo lần cập nhật **201**. Trong một lần chạy đối chứng liên tục, ghi lại batch kế tiếp, learning rate, loss và trọng số sau cập nhật. So sánh các giá trị đó với lượt resume trong cùng thiết lập. Sai khác ở batch hoặc learning rate giúp khoanh vùng phần trạng thái cần kiểm tra.

**Ranh giới lưu checkpoint.** Lưu sau khi hoàn tất một optimizer step giúp tránh phải lưu gradient đang tích lũy. Nếu lưu giữa một chu kỳ tích lũy gradient và muốn tiếp tục chính xác, cần giữ cả gradient đã tích lũy và số microbatch đã xử lý.

## 5.7. Hậu huấn luyện để mô hình làm theo chỉ dẫn [LT]

**Mô hình nền (base model)** là mô hình sau tiền huấn luyện. Với mô hình tự hồi quy, tiền huấn luyện dạy mạng dự đoán token tiếp theo từ phần văn bản đã có. Khi gặp một yêu cầu, mô hình nền có thể trả lời, viết tiếp theo kiểu tài liệu hoặc sinh một câu hỏi khác. **Hậu huấn luyện** điều chỉnh cách mô hình phản hồi bằng dữ liệu và tín hiệu phù hợp với hành vi mong muốn.

Dùng cùng một yêu cầu để theo dõi từng cách học:

> **Yêu cầu:** Tóm tắt trong một câu. “Thư viện đóng cửa lúc 17 giờ vào thứ Sáu. Từ thứ Bảy, thư viện trở lại lịch bình thường.”

### Tinh chỉnh có giám sát (SFT)

Một mẫu SFT gồm **yêu cầu, ngữ cảnh và phản hồi mẫu**. Với yêu cầu trên, phản hồi mẫu có thể là “Thư viện đóng lúc 17 giờ thứ Sáu và trở lại lịch bình thường từ thứ Bảy.”

Khi huấn luyện, mô hình đọc yêu cầu và phần phản hồi mẫu đứng trước vị trí đang dự đoán. Trong cách tính loss chỉ trên phản hồi, các token của yêu cầu vẫn cung cấp ngữ cảnh, còn các token phản hồi đóng vai trò target được tính loss. Chẳng hạn, khi đã đọc phần đầu câu mẫu đến “17 giờ”, mô hình học dự đoán token tiếp theo của câu mẫu. Việc lặp lại trên nhiều ví dụ giúp mô hình học quan hệ giữa **chỉ dẫn** và **kiểu đầu ra mong đợi**, chẳng hạn trả lời bằng một câu. [7][rlhf]

SFT có thể dùng lại vòng **forward → loss → backward → update**. Thay đổi nằm ở dữ liệu chỉ dẫn và các vị trí target được đưa vào loss.

### Tối ưu theo ưu tiên (Preference optimization)

Tối ưu theo ưu tiên thay đổi tín hiệu học. Cùng một yêu cầu có thể có nhiều câu trả lời hợp lệ. Dữ liệu ưu tiên cho biết **câu nào được đánh giá tốt hơn**, dựa trên tiêu chí cụ thể.

| Phản hồi minh họa | Lý do xếp hạng |
|---|---|
| **A.** Thư viện đóng lúc 17 giờ thứ Sáu và trở lại lịch bình thường từ thứ Bảy. | Được ưu tiên vì giữ đủ hai thông tin và đáp ứng yêu cầu một câu. |
| **B.** Thư viện đóng cửa lúc 17 giờ thứ Sáu. | Kém ưu tiên hơn vì bỏ thông tin về lịch từ thứ Bảy. |

- **RLHF dùng PPO trong InstructGPT.** Người đánh giá xếp hạng các phản hồi cho cùng một yêu cầu. Các xếp hạng dùng để huấn luyện **reward model**, tức mô hình học cách chấm điểm phản hồi. Sau đó, mô hình ngôn ngữ sinh phản hồi để nhận điểm thưởng. **PPO** dùng tín hiệu đó để cập nhật mô hình ngôn ngữ, với một thành phần kiểm soát mức lệch so với mô hình tham chiếu. [7][rlhf]
- **DPO (Direct Preference Optimization).** DPO nhận trực tiếp cặp A và B. Mục tiêu học làm tăng mức ưu tiên tương đối của A so với B, có đối chiếu với một mô hình tham chiếu cố định. Cách này dùng trực tiếp dữ liệu cặp và không cần huấn luyện reward model riêng hay chạy vòng lặp PPO. [8][dpo]

~~~mermaid
flowchart TD
    S["Mô hình sau SFT"] --> P["Tối ưu theo ưu tiên"]
    R["Phản hồi được xếp hạng"] --> P
    P -->|InstructGPT| W["Huấn luyện reward model"]
    W --> O["Cập nhật mô hình bằng PPO"]
    P -->|DPO| D["Cập nhật trực tiếp từ cặp ưu tiên"]
~~~

### Prompting và LoRA nằm ở đâu?

**Prompting** là cách đưa yêu cầu vào đầu vào khi dùng mô hình. Nếu người dùng thêm “trong một câu” vào prompt, họ thay đổi điều kiện mà mô hình dựa vào để sinh phản hồi. Trong suy luận thông thường, thao tác đó không cập nhật trọng số.

**LoRA** là kỹ thuật xác định **phần tham số nào được học khi tinh chỉnh**. Với những lớp áp dụng LoRA, trọng số gốc được giữ cố định và mô hình học thêm các cập nhật hạng thấp. Nếu dùng LoRA cho SFT, tín hiệu học vẫn đến từ phản hồi mẫu. [23][lora]

| Hoạt động | Tín hiệu hoặc đầu vào | Vai trò |
|---|---|---|
| **Tiền huấn luyện** | Token tiếp theo trong văn bản | Xây dựng năng lực mô hình hóa ngôn ngữ. |
| **SFT theo chỉ dẫn** | Phản hồi mẫu cho yêu cầu | Dạy kiểu phản hồi mong đợi. |
| **Tối ưu theo ưu tiên** | Thứ hạng hoặc cặp phản hồi | Điều chỉnh hành vi theo tiêu chí đánh giá. |
| **Prompting** | Yêu cầu và ngữ cảnh tại suy luận | Điều kiện hóa phản hồi với trọng số cố định. |

Các quy trình hậu huấn luyện có thể kết hợp nhiều bước tùy mục tiêu. Chất lượng phản hồi còn phụ thuộc vào ví dụ mẫu và tiêu chí ưu tiên, nên độ chính xác và thiên lệch cần được đánh giá riêng. [7][rlhf]

[rlhf]: https://arxiv.org/abs/2203.02155
[dpo]: https://arxiv.org/abs/2305.18290
[adamw]: https://arxiv.org/abs/1711.05101
[lora]: https://arxiv.org/abs/2106.09685
