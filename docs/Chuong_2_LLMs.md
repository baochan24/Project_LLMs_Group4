# Chương 2. Từ RNN và attention đến Transformer

RNN truyền thông tin dọc theo chuỗi bằng trạng thái ẩn. Attention cho phép một vị trí lấy thông tin trực tiếp từ các vị trí liên quan. Sự khác biệt này giải thích vì sao Transformer có thể tính biểu diễn cho nhiều vị trí song song trong huấn luyện, và vì sao biến thể decoder-only phù hợp với bài toán mô hình hóa và sinh văn bản tự hồi quy.

## 2.1. Biểu diễn ngôn ngữ [LT]

Sau tokenization, mỗi token có một ID trong từ vựng. Mạng cần ánh xạ ID đó thành vector để thực hiện các phép tính. Có hai cách biểu diễn cần phân biệt.

| Biểu diễn | Cách tạo vector | Ý nghĩa |
|---|---|---|
| **One-hot** | Với từ vựng có **V** token, tạo vector **V** chiều, đặt 1 tại vị trí ứng với ID và 0 ở các vị trí còn lại. | Định danh token. Hai token khác nhau có hai vector one-hot trực giao. |
| **Embedding học được** | Dùng ID để tra một hàng trong bảng embedding. Bảng có **V** hàng, mỗi hàng chứa một vector **d** chiều. | Các thành phần của vector là tham số được điều chỉnh theo mục tiêu huấn luyện. |

Ví dụ, với ID bắt đầu từ 0 và từ vựng có bốn token, ID 2 có one-hot `[0, 0, 1, 0]`. Nhân vector hàng này với bảng embedding sẽ lấy hàng có chỉ số 2. Trong triển khai, có thể tra thẳng hàng đó. Vector tra được là biểu diễn ban đầu của token. Các tầng xử lý chuỗi sau đó tạo biểu diễn phụ thuộc vào ngữ cảnh. [1][ref1]

## 2.2. RNN và LSTM [LT]

**RNN** đọc chuỗi theo từng bước. Ở mỗi bước, mạng kết hợp vector của token hiện tại với trạng thái ẩn của bước trước để tạo trạng thái mới. Chẳng hạn, để tính trạng thái sau khi đọc “sách” trong “Nam đọc sách”, mạng cần trạng thái đã được cập nhật sau “đọc”. Các chuỗi khác nhau trong một batch có thể được xử lý song song, còn các bước bên trong một chuỗi có quan hệ phụ thuộc tuần tự.

Cơ chế này tạo ra hai khó khăn khi xử lý chuỗi dài. Thứ nhất, trạng thái ở bước sau phải đợi kết quả của bước trước. Thứ hai, trong RNN cơ bản, gradient đi ngược qua nhiều bước có thể suy giảm, khiến mô hình khó học liên hệ giữa các vị trí cách xa nhau. [2][ref2] [14][ref14]

**LSTM** bổ sung trạng thái bộ nhớ và các cổng học được để điều tiết luồng thông tin. Thiết kế này giúp duy trì thông tin và tín hiệu học qua nhiều bước hơn. Các bước của LSTM vẫn được tính tuần tự vì mỗi bước nhận trạng thái từ bước trước. [14][ref14]

## 2.3. Encoder–decoder và attention [LT]

Trong dịch máy, **encoder** biểu diễn câu nguồn. Khi sinh câu đích, **decoder** dùng các token đích đã sinh và thông tin từ câu nguồn để dự đoán token tiếp theo.

Một thiết kế dùng vector cố định phải nén toàn bộ câu nguồn vào cùng một vector. Bahdanau và cộng sự cho decoder truy cập biểu diễn ở từng vị trí nguồn. Tại mỗi bước sinh, decoder tính một bộ trọng số mới và lấy tổng có trọng số của các biểu diễn nguồn. Ví dụ, khi sinh “sách”, decoder có thể đặt trọng số cao lên vị trí “books”. Đây là ví dụ minh họa. [15][ref15]

Attention trong ví dụ trên truy xuất thông tin từ **chuỗi nguồn**. Với **self-attention**, các vị trí trao đổi thông tin trong **cùng một chuỗi**.

## 2.4. Động lực của Transformer [LT]

Transformer dùng **self-attention** để trao đổi thông tin giữa các vị trí trong cùng một tầng. Một vị trí có thể kết hợp trực tiếp biểu diễn của những vị trí được phép ở đầu vào tầng đó. Khi chuỗi đầu vào đã có sẵn, các vị trí có thể được tính song song trong cùng một lượt forward. Trong decoder tự hồi quy, *causal mask* giữ giới hạn thông tin ở từng vị trí. Khi sinh văn bản, các bước vẫn diễn ra tuần tự vì token vừa chọn được đưa vào ngữ cảnh cho bước kế tiếp. [2][ref2]

Transformer gốc dùng encoder–decoder. Sơ đồ một tầng decoder dưới đây giữ ba thành phần cần nhận diện. Masked self-attention xử lý chuỗi đích đã dịch phải, cross-attention lấy thông tin từ đầu ra encoder, còn FFN biến đổi vector tại từng vị trí. [2][ref2]

```mermaid
flowchart TD
    I["Biểu diễn chuỗi đích đã dịch phải"] --> A["Masked self-attention"]
    A --> N1["Cộng residual rồi LayerNorm"]
    N1 --> B["Cross-attention"]
    E["Đầu ra encoder"] -->|Khóa và giá trị| B
    B --> N2["Cộng residual rồi LayerNorm"]
    N2 --> C["FFN theo vị trí"]
    C --> N3["Cộng residual rồi LayerNorm"]
```

*Sơ đồ một tầng decoder của Transformer gốc. Tại mỗi bước cộng residual, đầu vào của chính sub-layer được cộng với đầu ra của sub-layer đó. LayerNorm được thực hiện sau phép cộng, theo cách bố trí Post-LN.*

$$
y=\mathrm{LayerNorm}(x+\mathrm{Sublayer}(x))
$$

Ở đây, **x** là đầu vào của một sub-layer và **y** là đầu ra sau cộng residual và chuẩn hóa. Với cross-attention, biểu thức viết gọn phần đầu vào decoder. Sub-layer này còn nhận đầu ra encoder. [2][ref2]



## 2.5. Ba họ kiến trúc và lý do chọn decoder-only [LT]

| Họ kiến trúc | Cách dùng ngữ cảnh | Ví dụ |
|---|---|---|
| **Encoder-only** | Có thể dùng ngữ cảnh hai chiều để tạo biểu diễn đầu vào. | BERT, dùng cho các tác vụ hiểu văn bản. [16][ref16] |
| **Encoder–decoder** | Encoder đọc chuỗi nguồn. Decoder sinh chuỗi đích và truy cập biểu diễn nguồn. | T5, dùng cho các tác vụ văn bản sang văn bản như dịch hoặc tóm tắt. [17][ref17] |
| **Decoder-only tự hồi quy** | Mỗi vị trí dùng thông tin từ chính nó và các vị trí trước. | GPT-2, dùng để sinh tiếp văn bản. [3][ref3] |

**Ưu thế của decoder-only là dùng cùng một cơ chế để học từ văn bản và sinh tiếp văn bản.** Khi huấn luyện, chuỗi đã có sẵn nên mô hình có thể tính dự đoán ở nhiều vị trí trong một lượt forward. Causal mask giới hạn mỗi vị trí ở phần tiền tố được phép, còn token ngay sau vị trí đó cung cấp target trực tiếp từ dữ liệu. Khi suy luận, prompt và các token đã sinh tạo thành một chuỗi duy nhất. Mô hình dùng cùng ngăn xếp decoder để dự đoán token tiếp theo. Cách tổ chức này cho phép dùng cùng một giao diện cho nhiều yêu cầu, từ viết tiếp đoạn văn đến trả lời câu hỏi, bằng cách biểu diễn yêu cầu dưới dạng tiền tố. Kiến trúc dùng một ngăn xếp Transformer, không cần encoder riêng hay cross-attention giữa hai chuỗi. [2][ref2] [3][ref3]

**Decoder-only phổ biến trong các LLM sinh văn bản.** GPT và LLaMA là những ví dụ đại diện cho hướng này. Đó là lý do phù hợp để chọn decoder-only làm trọng tâm khi giải thích cách LLM học và sinh văn bản tự hồi quy. Mức độ phổ biến không phải thước đo chất lượng cho từng tác vụ. Encoder-only hai chiều như BERT phù hợp khi cần tạo biểu diễn từ toàn bộ đầu vào. Encoder–decoder như T5 cũng có thể sinh tự hồi quy, đồng thời cho decoder truy cập một biểu diễn riêng của chuỗi nguồn. [16][ref16] [17][ref17] [Tổng quan kiến trúc][refsurvey]

[ref1]: https://jmlr.csail.mit.edu/papers/v3/bengio03a
[ref2]: https://arxiv.org/html/1706.03762
[ref3]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[ref14]: https://doi.org/10.1162/neco.1997.9.8.1735
[ref15]: https://arxiv.org/abs/1409.0473
[ref16]: https://arxiv.org/abs/1810.04805
[ref17]: https://arxiv.org/abs/1910.10683
[refsurvey]: https://link.springer.com/article/10.1007/s11831-026-10720-6
