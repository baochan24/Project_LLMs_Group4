# Chương 7. Đánh giá mô hình

Trong pipeline của LLM **decoder-only sinh văn bản**, cần phân biệt đầu ra trực tiếp của mạng, kết quả trả về khi sinh và kết quả do bộ đánh giá tính.

| Lớp đầu ra | Kết quả | Cách sử dụng |
|---|---|---|
| **Forward của mô hình** | Tensor logits **[B, T, V]** trong một lượt forward đầy đủ, với B là kích thước batch, T là số vị trí và V là kích thước từ vựng. | Mỗi vector logits chấm điểm các token ứng viên cho vị trí tiếp theo. |
| **Pipeline sinh văn bản** | Dãy ID token mới và phần văn bản được giải mã từ dãy đó (*completion*). | Ở mỗi lượt, decoding dùng logits của token thực cuối cùng để chọn một ID. Chuỗi đầy đủ gồm prompt và completion. |
| **Pipeline đánh giá** | Validation loss, perplexity hoặc nhận xét định tính. | Loss và perplexity được tính từ logits và target thật. Nhận xét định tính được rút ra khi đọc văn bản sinh theo tiêu chí của tác vụ. |

~~~mermaid
flowchart TD
    A["Forward · logits"] --> B["Decoding · chọn token"]
    B --> C["Giải mã token đã sinh · completion"]
    A --> D["Đối chiếu target thật"]
    D --> E["Loss và perplexity"]
    C --> F["Đánh giá theo tiêu chí tác vụ"]
~~~

Hai nhánh minh họa hai cách sử dụng cùng loại đầu ra logits. Nhánh sinh dựa trên prompt và các token vừa chọn. Nhánh tính loss dựa trên tiền tố thật của dữ liệu đánh giá và có target tương ứng.

## 7.1. Loss và perplexity [LT]

Gọi N là số token đích được đánh giá, yᵢ là token thật và cᵢ là ngữ cảnh hợp lệ của token đó. Loss là NLL trung bình với log tự nhiên. Perplexity (PPL) là hàm mũ của loss.

$$
\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_{i=1}^{N}\ln p_\theta(y_i\mid c_i)\right)=\exp(\mathcal{L})
$$

**LaTeX để dán vào Word**

~~~latex
\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_{i=1}^{N}\ln p_\theta(y_i\mid c_i)\right)=\exp(\mathcal{L})
~~~

Nếu mô hình luôn gán xác suất 1/4 cho token đúng, loss bằng ln(4) và PPL bằng 4. Trong trường hợp tổng quát, PPL là nghịch đảo của **trung bình nhân** các xác suất mô hình gán cho token đúng. PPL thấp hơn nghĩa là mô hình gán xác suất cao hơn cho token thật theo cách tổng hợp này. **PPL không phải tỷ lệ dự đoán đúng** và không thể đổi trực tiếp sang phần trăm accuracy.

Khi các batch hoặc đoạn đánh giá có số token khác nhau, cộng NLL rồi chia cho tổng số token. Ví dụ, đoạn 2 token có NLL trung bình 3 và đoạn 8 token có NLL trung bình 1. Loss chung là **(2 × 3 + 8 × 1) / 10 = 1,4**. Trung bình cộng hai loss của đoạn sẽ cho 2 vì nó đặt trọng số bằng nhau cho hai đoạn. Chỉ so sánh PPL trực tiếp khi cùng tokenizer, dữ liệu và quy trình ngữ cảnh. [11][ppl]

## 7.2. Đánh giá theo tác vụ và định tính [LT]

Với hỏi đáp, kiểm tra tính đúng và phù hợp. Với tóm tắt, kiểm tra độ bao phủ ý chính và mức trung thành với nguồn. Với viết tiếp văn bản, đọc **độ mạch lạc, mức lặp và mức bám prompt**. Khi so sánh các cách sinh trên cùng mô hình, cần giữ rõ prompt, checkpoint, giới hạn sinh và seed. Nên đọc nhiều mẫu theo cùng tiêu chí để thấy cả trường hợp tốt lẫn trường hợp lỗi.

## 7.3. Tái lập và phạm vi kết luận [LT]

Để đọc lại một kết quả, lưu phiên bản code, cấu hình, dữ liệu và checksum, tokenizer, checkpoint, môi trường, seed train, seed sinh, prompt và toàn bộ output. Với phép đo định lượng, cần lưu cả split, số target thực tế và cách cấp ngữ cảnh.

| Bằng chứng | Dùng để xác nhận |
|---|---|
| Unit test về shifting, causal mask hoặc checkpoint | Các thuộc tính của mã nguồn trong điều kiện test. |
| Validation loss theo step | Chọn checkpoint theo tiêu chí validation. |
| Mẫu văn bản sinh | Quan sát hành vi sinh với prompt và cấu hình cụ thể. |

Validation đã tham gia chọn checkpoint. Đánh giá cuối trên dữ liệu độc lập cần một tập test giữ riêng.

## 7.4. Giới hạn của từng cách đo [LT]

| Cách đo | Kết luận phù hợp | Giới hạn |
|---|---|---|
| **Loss và PPL** | Khả năng gán xác suất cho token thật trên dữ liệu và ngữ cảnh đã chọn. | Không trực tiếp đo sự mạch lạc của đoạn dài, khả năng làm theo chỉ dẫn hoặc độ đúng thông tin. |
| **Đọc mẫu sinh** | Có thể phát hiện lặp, chuyển chủ đề và lệch prompt trong các mẫu đã xem. | Kết luận phụ thuộc prompt, seed, cấu hình, số mẫu và tiêu chí của người đọc. |

Loss và PPL chấm token thật theo ngữ cảnh của dữ liệu. Khi tự sinh, mô hình dùng các token vừa chọn làm ngữ cảnh. Vì thế, hai cách đánh giá cần được đọc cùng nhau để biết mô hình dự đoán token thật tốt đến đâu và tạo văn bản có chất lượng ra sao.

[ppl]: https://huggingface.co/docs/transformers/en/perplexity
