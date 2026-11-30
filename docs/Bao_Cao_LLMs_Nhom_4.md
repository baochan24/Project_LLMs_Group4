# BÁO CÁO MÔ HÌNH NGÔN NGỮ LỚN (LLMs)

**Nhóm thực hiện: Nhóm 4**  
**Học phần: Deep Learning**

*Từ cơ sở mô hình ngôn ngữ và kiến trúc Transformer đến huấn luyện, sinh văn bản và thực nghiệm của nhóm.*

Báo cáo tổng hợp nguyên nội dung Chương 1 đến Chương 9 trong bộ tài liệu của nhóm, bao gồm công thức, bảng biểu, mã nguồn, kết quả thực nghiệm và các nguồn tham khảo đi kèm. Các phần mã nguồn và output chi tiết được giữ nguyên tại mục 8.A và 8.B.

## Mục lục

1. [Chương 1. Tổng quan, nguồn gốc và ý nghĩa của quy mô](#chuong-1)
2. [Chương 2. Từ RNN và attention đến Transformer](#chuong-2)
3. [Chương 3. Dữ liệu, tokenizer và tensor đầu vào](#chuong-3)
4. [Chương 4. Cơ chế bên trong Transformer decoder-only](#chuong-4)
5. [Chương 5. Huấn luyện và hậu huấn luyện](#chuong-5)
6. [Chương 6. Cơ chế sinh văn bản, ngữ cảnh và prompting](#chuong-6)
7. [Chương 7. Đánh giá mô hình](#chuong-7)
8. [Chương 8. Thực nghiệm của nhóm](#chuong-8)
9. [Chương 9. Quy mô, năng lực và hạn chế](#chuong-9)

---

<a id="chuong-1"></a>

# Chương 1. Tổng quan, nguồn gốc và ý nghĩa của quy mô

Một mô hình ngôn ngữ học cách gán xác suất cho các chuỗi token. Trong mô hình tự hồi quy mà báo cáo tập trung nghiên cứu, bài toán này được triển khai bằng cách **dự đoán token tiếp theo dựa trên ngữ cảnh đã có**. Chương này trình bày bài toán dự đoán, ý nghĩa của quy mô và những hướng phát triển dẫn đến mô hình ngôn ngữ dựa trên Transformer.

## 1.1. Bài toán ngôn ngữ [LT]

Hai câu “Nam giúp Minh” và “Minh giúp Nam” chứa cùng các từ, nhưng thứ tự của chúng xác định ai là người thực hiện hành động. Khi xử lý văn bản, mô hình cần khai thác cả đơn vị ngôn ngữ xuất hiện lẫn cách chúng được sắp xếp trong ngữ cảnh.

Ngữ cảnh cũng ảnh hưởng đến những gì có thể xuất hiện tiếp theo. Sau cụm “Sinh viên đến thư viện để…”, các phần tiếp tục như “đọc sách”, “học bài” và “tìm tài liệu” đều hợp lý. Nếu thay “thư viện” bằng “sân bóng”, mức độ phù hợp của từng phần tiếp tục sẽ thay đổi. Những cụm từ trên minh họa ở mức văn bản. Khi tính toán, mô hình làm việc với các token do tokenizer xác định.

Vì một ngữ cảnh có thể có nhiều phần tiếp tục, mô hình biểu diễn dự đoán bằng **một phân phối xác suất**. Trong huấn luyện, văn bản cung cấp các ví dụ về token thực sự xuất hiện sau từng ngữ cảnh. Mô hình dùng các ví dụ đó để học cách phân bổ xác suất cho những khả năng tiếp theo.

## 1.2. Mô hình ngôn ngữ [LT]

**Mô hình ngôn ngữ** (*language model*, LM) là mô hình xác suất cho các chuỗi đơn vị ngôn ngữ. Trong pipeline của báo cáo, tokenizer chuyển văn bản thành một chuỗi **token**. Tùy phương pháp tokenization, token có thể là ký tự, một phần từ hoặc một từ. Mỗi token được ánh xạ sang một ID trong từ vựng (*vocabulary*). ID dùng để định danh và tra cứu. Quan hệ số học giữa ID `20` và ID `10` không biểu thị quan hệ ngữ nghĩa giữa hai token.

Xét một chuỗi gồm **T** token. Ký hiệu **xₜ** chỉ token ở vị trí **t**. Theo quy tắc dây chuyền của xác suất,

$$
P(x_{1:T})=P(x_1)P(x_2\mid x_1)\cdots P(x_T\mid x_{1:T-1})=\prod_{t=1}^{T}P(x_t\mid x_{<t})
$$

Trong công thức, `x_{1:T}` là toàn bộ chuỗi và `x_{<t}` là phần chuỗi đứng trước vị trí **t**.

**LaTeX để dán vào ô Equation của Word**

```latex
P(x_{1:T})=P(x_1)P(x_2\mid x_1)\cdots P(x_T\mid x_{1:T-1})=\prod_{t=1}^{T}P(x_t\mid x_{<t})
```

Khi **t = 1**, phần đứng trước là rỗng nên thừa số đầu tiên được viết là **P(x₁)**.

**Quy tắc dây chuyền là một đẳng thức xác suất.** Phần mà mô hình học là các phân phối có điều kiện `Pθ(· | x_{<t})`, với θ là tập tham số của mạng. Trong triển khai có cửa sổ ngữ cảnh hữu hạn, mô hình dựa trên phần ngữ cảnh được đưa vào cửa sổ đó. Khi demo sinh văn bản, mô hình bắt đầu từ một prompt đã có token và dự đoán token tiếp theo dựa trên prompt.

Giả sử vocabulary chỉ có ba token A, B và C. Với ngữ cảnh gồm một token A, một phân phối dự đoán minh họa có thể là:

| Token tiếp theo | Xác suất giả định |
|---|---:|
| A | 0,10 |
| B | 0,70 |
| C | 0,20 |

Ba giá trị có tổng bằng 1. Nếu B là token thực sự xuất hiện sau A trong dữ liệu, mô hình đã gán xác suất 0,70 cho target của ví dụ này. Chương 5 sẽ dùng xác suất gán cho target để giải thích Cross-Entropy.

Khi sinh văn bản, thuật toán *decoding* chọn một token từ đầu ra của mô hình. Nếu chọn B, chuỗi đang có trở thành (A, B). Mô hình tiếp tục dự đoán theo phân phối `Pθ(· | A, B)`. Việc nối token vừa chọn vào chuỗi để làm điều kiện cho lần dự đoán kế tiếp là cơ chế **sinh tự hồi quy** (*autoregressive generation*).

Hai quá trình gặp nhau tại **logits**, tức các điểm số đầu ra mà mạng tính cho từng token trong vocabulary.

| Giai đoạn | Cách sử dụng logits |
|---|---|
| **Huấn luyện** | Tính Cross-Entropy từ logits và token thật trong dữ liệu, sau đó lan truyền ngược để tính gradient và cập nhật tham số. |
| **Sinh văn bản** | Dùng logits ở vị trí cuối của ngữ cảnh để chọn token kế tiếp. Greedy chọn token có logit lớn nhất. Sampling lấy mẫu từ phân phối xác suất được tính theo cấu hình sinh. |

## 1.3. Mô hình ngôn ngữ lớn [LT]

**Mô hình ngôn ngữ lớn** (*large language model*, LLM) là mô hình ngôn ngữ nơ-ron được xây dựng và huấn luyện ở quy mô lớn. Chữ *large* được hiểu theo bối cảnh. Một ngưỡng số tham số duy nhất khó mô tả đầy đủ quy mô của mọi mô hình. Ba đại lượng thường được xem xét cùng nhau là số tham số, lượng dữ liệu và ngân sách tính toán. [5][ref5], [6][ref6]

| Trục quy mô | Ý nghĩa |
|---|---|
| **Số tham số** | Mô tả kích thước của mạng thông qua số giá trị có thể học, chẳng hạn trọng số của bảng embedding và các tầng xử lý. |
| **Lượng dữ liệu** | Mô tả quy mô văn bản dùng để học, thường đo theo số token. Khi so sánh các lần huấn luyện, cần phân biệt lượng dữ liệu của tập huấn luyện với tổng số token được xử lý qua các lượt đọc dữ liệu. |
| **Ngân sách tính toán** | Mô tả nguồn lực dành cho quá trình huấn luyện, gồm các phép tính forward, backward và cập nhật tham số trên nhiều batch. |

Chất lượng, độ đa dạng và mức trùng lặp của văn bản ảnh hưởng đến tín hiệu học. Chẳng hạn, đọc lại cùng một tập dữ liệu làm tăng số token được xử lý trong huấn luyện, trong khi bổ sung văn bản mới có thể mở rộng tập ngữ cảnh mà mô hình được tiếp xúc.

Trong mạng nơ-ron, thông tin được biểu diễn **phân tán**. Ngay ở tầng embedding, một token được biểu diễn bằng nhiều thành phần của một vector. Qua các tầng xử lý, dự đoán tiếp tục phụ thuộc vào nhiều phép biến đổi có tham số. Vì vậy, để giải thích một dự đoán, cần xét cách các thành phần phối hợp trên ngữ cảnh cụ thể. [1][ref1]

Các nghiên cứu về *scaling laws* khảo sát mối quan hệ thực nghiệm giữa loss, kích thước mô hình, lượng dữ liệu và compute. Câu hỏi kỹ thuật là cách phân bổ ngân sách giữa kích thước mạng và số token huấn luyện để đạt kết quả tốt hơn trong điều kiện đã cho. Quy mô ảnh hưởng đến năng lực cùng với dữ liệu, kiến trúc và cách huấn luyện. Khi đọc văn bản sinh ra, cần đánh giá riêng **độ trôi chảy** và **tính đúng đắn**. Một câu có thể đúng ngữ pháp nhưng chứa thông tin sai. Chương 9 sẽ đặt các nhận định về quy mô vào phạm vi của những nghiên cứu được trích dẫn. [5][ref5], [6][ref6]

## 1.4. Các mốc phát triển [LT]

Bảng dưới đây nhóm các hướng theo cách chúng biểu diễn và xử lý ngữ cảnh. Các mốc được chọn vì liên quan trực tiếp đến mô hình ngôn ngữ trong báo cáo.

| Hướng tiếp cận | Đóng góp liên quan đến mô hình ngôn ngữ |
|---|---|
| **N-gram** | Ước lượng xác suất từ thống kê các cụm xuất hiện trong dữ liệu. Chẳng hạn, trigram dùng hai đơn vị đứng trước để dự đoán đơn vị tiếp theo. Khi tăng độ dài cụm, số tổ hợp tăng và nhiều tổ hợp hiếm khi xuất hiện trong dữ liệu. [1][ref1] |
| **Mô hình ngôn ngữ nơ-ron của Bengio và cộng sự (2003)** | Học đồng thời vector biểu diễn từ và hàm dự đoán xác suất. Các ngữ cảnh có thành phần tương tự có thể chia sẻ thông tin thông qua những vector học được. [1][ref1] |
| **RNN và LSTM (LSTM được công bố năm 1997)** | Truyền trạng thái qua các vị trí để thông tin từ bước trước ảnh hưởng đến bước sau. LSTM dùng các cơ chế cổng để điều chỉnh việc giữ và cập nhật trạng thái. [14][chuong-1-ref14] |
| **Transformer (2017)** | Dùng self-attention để kết hợp thông tin giữa các vị trí trong chuỗi. Thiết kế này cho phép xử lý nhiều vị trí trong cùng một lượt forward khi chuỗi đầu vào đã có sẵn. [2][chuong-1-ref2] |
| **GPT-2 (2019)** | Khảo sát khả năng thực hiện một số tác vụ theo thiết lập *zero-shot* sau khi huấn luyện mô hình ngôn ngữ trên văn bản. [3][ref3] |
| **GPT-3 (2020)** | Khảo sát thiết lập *few-shot*, trong đó mô tả nhiệm vụ và một số ví dụ được đưa vào ngữ cảnh để mô hình thực hiện tác vụ với trọng số giữ nguyên trong lần suy luận đó. [4][ref4] |

**Transformer là kiến trúc của mạng. Next-token prediction là bài toán mà mạng được huấn luyện để giải.** Trong mô hình decoder-only của nhóm, *causal self-attention* cho phép biểu diễn tại mỗi vị trí kết hợp thông tin từ **chính vị trí đó và các vị trí trước nó**. Trong huấn luyện, input và target được dịch một vị trí, nên đầu ra ở vị trí **t** được dùng để dự đoán token ở vị trí **t + 1**. Nhờ causal mask, nhiều vị trí có thể được tính trong cùng một lượt forward mà mỗi vị trí vẫn chỉ sử dụng phần ngữ cảnh được phép. Khi sinh văn bản, token vừa chọn phải được nối vào chuỗi trước khi mô hình dự đoán token kế tiếp. [2][chuong-1-ref2]

**Phân biệt hai bảng lịch sử.** Bảng 1.4 ở trên tóm tắt các mốc **ý tưởng** (từ thống kê N-gram đến nơ-ron). Bảng 2.6 ở Chương 2 sẽ tóm tắt các mốc **kiến trúc** (từ GPT-1 đến LLaMA 3). Hai bảng bổ sung cho nhau: bảng 1.4 trả lời "ý tưởng tiến hóa thế nào", bảng 2.6 trả lời "kiến trúc thay đổi ra sao".

## 1.5. Mô hình và ứng dụng [LT]

**Base language model** là mô hình ngôn ngữ ở giai đoạn sau pretraining. Với mô hình tự hồi quy, khi nhận một prompt, mô hình dự đoán phần văn bản có thể tiếp tục prompt đó. Ví dụ, sau “Câu hỏi: Thủ đô của Pháp là gì?”, một mô hình có thể sinh câu trả lời hoặc tiếp tục theo cấu trúc của một đoạn văn hay đoạn hội thoại. Đầu ra phụ thuộc vào phân phối mô hình đã học, nội dung prompt và cách decoding được cấu hình.

**Instruction tuning** là một bước huấn luyện bổ sung trên các ví dụ được trình bày dưới dạng chỉ dẫn và đầu ra mong đợi. Bước này cập nhật tham số nhằm cải thiện khả năng thực hiện yêu cầu. Khi dùng **prompting** trong suy luận, người dùng thay đổi ngữ cảnh mà mô hình nhận được và trọng số được giữ nguyên. Chương 5 sẽ phân biệt pretraining, instruction tuning và prompting dựa trên dữ liệu sử dụng và việc cập nhật tham số. [4][ref4], [7][ref7]

**Chatbot** là ứng dụng sử dụng mô hình trong một luồng hội thoại. Ứng dụng có thể đưa lịch sử trao đổi, tài liệu truy xuất hoặc kết quả từ công cụ vào ngữ cảnh trước khi mô hình sinh phản hồi. Khi phân tích câu trả lời của chatbot, cần xét cả đầu vào do ứng dụng chuẩn bị và cách mô hình tạo đầu ra.

Trong phạm vi báo cáo, Nhóm 4 dùng mô hình decoder-only tự triển khai trên Tiny Shakespeare để theo dõi quá trình từ biểu diễn dữ liệu, học tham số đến sinh văn bản. GPT-2 pretrained được dùng làm trường hợp đối chiếu khi sinh. **Chương 2 sẽ giải thích vì sao nhóm chọn decoder-only để xử lý ngữ cảnh cho bài toán dự đoán token tiếp theo.**

[ref1]: https://jmlr.csail.mit.edu/papers/v3/bengio03a
[chuong-1-ref2]: https://arxiv.org/abs/1706.03762
[ref3]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[ref4]: https://arxiv.org/abs/2005.14165
[ref5]: https://arxiv.org/abs/2001.08361
[ref6]: https://arxiv.org/abs/2203.15556
[ref7]: https://arxiv.org/abs/2109.01652
[chuong-1-ref14]: https://pubmed.ncbi.nlm.nih.gov/9377276/


---

<a id="chuong-2"></a>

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

Cơ chế này tạo ra hai khó khăn khi xử lý chuỗi dài. Thứ nhất, trạng thái ở bước sau phải đợi kết quả của bước trước. Thứ hai, trong RNN cơ bản, gradient đi ngược qua nhiều bước có thể suy giảm, khiến mô hình khó học liên hệ giữa các vị trí cách xa nhau. [2][chuong-2-ref2] [14][chuong-2-ref14]

**LSTM** bổ sung trạng thái bộ nhớ và các cổng học được để điều tiết luồng thông tin. Thiết kế này giúp duy trì thông tin và tín hiệu học qua nhiều bước hơn. Các bước của LSTM vẫn được tính tuần tự vì mỗi bước nhận trạng thái từ bước trước. [14][chuong-2-ref14]

## 2.3. Encoder–decoder và attention [LT]

Trong dịch máy, **encoder** biểu diễn câu nguồn. Khi sinh câu đích, **decoder** dùng các token đích đã sinh và thông tin từ câu nguồn để dự đoán token tiếp theo.

Một thiết kế dùng vector cố định phải nén toàn bộ câu nguồn vào cùng một vector. Bahdanau và cộng sự cho decoder truy cập biểu diễn ở từng vị trí nguồn. Tại mỗi bước sinh, decoder tính một bộ trọng số mới và lấy tổng có trọng số của các biểu diễn nguồn. Ví dụ, khi sinh “sách”, decoder có thể đặt trọng số cao lên vị trí “books”. Đây là ví dụ minh họa. [15][ref15]

Attention trong ví dụ trên truy xuất thông tin từ **chuỗi nguồn**. Với **self-attention**, các vị trí trao đổi thông tin trong **cùng một chuỗi**.

## 2.4. Động lực của Transformer [LT]

Transformer dùng **self-attention** để trao đổi thông tin giữa các vị trí trong cùng một tầng. Một vị trí có thể kết hợp trực tiếp biểu diễn của những vị trí được phép ở đầu vào tầng đó. Khi chuỗi đầu vào đã có sẵn, các vị trí có thể được tính song song trong cùng một lượt forward. Trong decoder tự hồi quy, *causal mask* giữ giới hạn thông tin ở từng vị trí. Khi sinh văn bản, các bước vẫn diễn ra tuần tự vì token vừa chọn được đưa vào ngữ cảnh cho bước kế tiếp. [2][chuong-2-ref2]

Transformer gốc dùng encoder–decoder. Sơ đồ một tầng decoder dưới đây giữ ba thành phần cần nhận diện. Masked self-attention xử lý chuỗi đích đã dịch phải, cross-attention lấy thông tin từ đầu ra encoder, còn FFN biến đổi vector tại từng vị trí. [2][chuong-2-ref2]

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

Ở đây, **x** là đầu vào của một sub-layer và **y** là đầu ra sau cộng residual và chuẩn hóa. Với cross-attention, biểu thức viết gọn phần đầu vào decoder. Sub-layer này còn nhận đầu ra encoder. [2][chuong-2-ref2]



## 2.5. Ba họ kiến trúc và lý do chọn decoder-only [LT]

| Họ kiến trúc | Cách dùng ngữ cảnh | Ví dụ |
|---|---|---|
| **Encoder-only** | Có thể dùng ngữ cảnh hai chiều để tạo biểu diễn đầu vào. | BERT, dùng cho các tác vụ hiểu văn bản. [16][ref16] |
| **Encoder–decoder** | Encoder đọc chuỗi nguồn. Decoder sinh chuỗi đích và truy cập biểu diễn nguồn. | T5, dùng cho các tác vụ văn bản sang văn bản như dịch hoặc tóm tắt. [17][ref17] |
| **Decoder-only tự hồi quy** | Mỗi vị trí dùng thông tin từ chính nó và các vị trí trước. | GPT-2, dùng để sinh tiếp văn bản. [3][ref3] |

**Ưu thế của decoder-only là dùng cùng một cơ chế để học từ văn bản và sinh tiếp văn bản.** Khi huấn luyện, chuỗi đã có sẵn nên mô hình có thể tính dự đoán ở nhiều vị trí trong một lượt forward. Causal mask giới hạn mỗi vị trí ở phần tiền tố được phép, còn token ngay sau vị trí đó cung cấp target trực tiếp từ dữ liệu. Khi suy luận, prompt và các token đã sinh tạo thành một chuỗi duy nhất. Mô hình dùng cùng ngăn xếp decoder để dự đoán token tiếp theo. Cách tổ chức này cho phép dùng cùng một giao diện cho nhiều yêu cầu, từ viết tiếp đoạn văn đến trả lời câu hỏi, bằng cách biểu diễn yêu cầu dưới dạng tiền tố. Kiến trúc dùng một ngăn xếp Transformer, không cần encoder riêng hay cross-attention giữa hai chuỗi. [2][chuong-2-ref2] [3][ref3]

**Decoder-only phổ biến trong các LLM sinh văn bản.** GPT và LLaMA là những ví dụ đại diện cho hướng này. Đó là lý do phù hợp để chọn decoder-only làm trọng tâm khi giải thích cách LLM học và sinh văn bản tự hồi quy. Mức độ phổ biến không phải thước đo chất lượng cho từng tác vụ. Encoder-only hai chiều như BERT phù hợp khi cần tạo biểu diễn từ toàn bộ đầu vào. Encoder–decoder như T5 cũng có thể sinh tự hồi quy, đồng thời cho decoder truy cập một biểu diễn riêng của chuỗi nguồn. [16][ref16] [17][ref17] [Tổng quan kiến trúc][refsurvey]

Sau khi đã chọn decoder-only làm kiến trúc trọng tâm, mục 2.6 sẽ tổng quan các mô hình decoder-only tiêu biểu — từ GPT-1 (baseline) đến LLaMA 3 (cốt lõi hiện tại) — để thấy rõ xu hướng tiến hóa kiến trúc.

## 2.6. Tổng quan các mô hình LLM tiêu biểu: Từ baseline đến cốt lõi

Bảng dưới đây tóm tắt các mô hình đại diện qua từng thế hệ, tập trung vào **đóng góp kiến trúc** thay vì chỉ liệt kê số tham số. Cột "Đóng góp chính" cho biết mỗi mô hình đã thay đổi điều gì so với thế hệ trước — đây là chìa khóa để hiểu vì sao LLM ngày càng mạnh.

| Thế hệ | Mô hình | Năm | Đóng góp kiến trúc chính | Hạn chế / Điểm cần cải tiến |
|---|---|---|---|---|
| **Nền tảng** | Transformer (Vaswani et al.) | 2017 | Self-attention, encoder-decoder, Post-LN | Chưa tối ưu cho sinh văn bản tự hồi quy |
| **Baseline** | GPT-1 | 2018 | Decoder-only, Pre-LN, generative pre-training | Quy mô nhỏ (117M), chưa có zero-shot |
| **Baseline** | GPT-2 | 2019 | Absolute Positional Embedding, Weight Tying, GELU | Context ngắn (1024 token), LayerNorm tốn kém khi scale |
| **Quy mô** | GPT-3 | 2020 | 175B tham số, few-shot in-context learning | KV Cache phình to, chi phí suy luận cực lớn |
| **Tối ưu** | PaLM | 2022 | **SwiGLU** thay GELU, **RoPE** thay Absolute Position | Chưa giải quyết triệt để KV Cache |
| **Cốt lõi** | LLaMA 1 | 2023 | **RMSNorm**, RoPE, SwiGLU, Untied Embeddings | Chưa có GQA |
| **Cốt lõi** | LLaMA 2 | 2023 | Thêm **GQA** (Grouped-Query Attention) | — |
| **Cốt lõi** | Mistral 7B | 2023 | GQA + **Sliding Window Attention** + **FlashAttention-2** | — |
| **Cốt lõi** | LLaMA 3 / Qwen | 2024 | GQA + context dài (128K) + tối ưu inference | — |

**Đọc bảng này như thế nào?**

Có thể thấy một quy luật rõ ràng: **triết lý decoder-only không đổi từ GPT-1 đến LLaMA 3**, nhưng các thành phần bên trong liên tục được thay thế để tối ưu hiệu năng:

- **Chuẩn hóa:** LayerNorm → **RMSNorm** (bỏ tính mean, nhanh hơn 7–64%).
- **Vị trí:** Absolute Embedding → **RoPE** (xoay Q,K, ngoại suy tốt hơn với chuỗi dài).
- **FFN:** GELU 2 lớp → **SwiGLU** 3 lớp (học đặc trưng phi tuyến phức tạp hơn).
- **Attention:** MHA → **GQA** (giảm KV Cache, tăng tốc sinh).
- **Tối ưu phần cứng:** **FlashAttention** (giảm I/O, cho phép context dài).

**Vì sao chọn LLaMA-style làm đại diện?**

Trong các mô hình trên, **LLaMA-style** (LLaMA 1/2/3, Mistral, Qwen) là đại diện tiêu biểu nhất cho xu hướng hiện tại vì ba lý do:

1. **Mã nguồn mở** — cho phép cộng đồng nghiên cứu và tái tạo.
2. **Tập hợp đầy đủ các cải tiến** — RMSNorm, RoPE, SwiGLU, GQA, FlashAttention đều có mặt.
3. **Được dùng rộng rãi** — nhiều mô hình thương mại và học thuật hiện nay dựa trên kiến trúc này.

Chương 4 sẽ đi sâu vào từng thay đổi kiến trúc này, giải thích **vì sao** chúng giúp LLM huấn luyện và suy luận ở quy mô hàng trăm tỷ tham số.


[ref1]: https://jmlr.csail.mit.edu/papers/v3/bengio03a
[chuong-2-ref2]: https://arxiv.org/html/1706.03762
[ref3]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[chuong-2-ref14]: https://doi.org/10.1162/neco.1997.9.8.1735
[ref15]: https://arxiv.org/abs/1409.0473
[ref16]: https://arxiv.org/abs/1810.04805
[ref17]: https://arxiv.org/abs/1910.10683
[refsurvey]: https://link.springer.com/article/10.1007/s11831-026-10720-6



---

<a id="chuong-3"></a>

# Chương 3. Dữ liệu, tokenizer và tensor đầu vào

Để huấn luyện mô hình dự đoán token tiếp theo, cần biến văn bản thành hai tensor có cùng kích thước. Một tensor chứa các token mô hình được đọc. Tensor còn lại chứa token đúng cần dự đoán tại từng vị trí. Cách chia dữ liệu và chọn tokenizer quyết định những gì xuất hiện trong hai tensor này.

## 3.1. Loại dữ liệu và chất lượng corpus [LT]

Đối với **LLM văn bản tự hồi quy**, dữ liệu phù hợp để học dự đoán token tiếp theo là **các chuỗi văn bản có thứ tự và ngữ cảnh**. Mỗi vị trí trong chuỗi cung cấp một phần văn bản đứng trước và một token tiếp theo đã có sẵn. Vì vậy, có thể tạo cặp input–target trực tiếp từ văn bản mà không cần gán nhãn từng token bằng tay.

| Loại dữ liệu | Mẫu ngôn ngữ hoặc cấu trúc mà dữ liệu cung cấp |
|---|---|
| **Sách và bài viết** | Cách nối câu, phát triển ý và duy trì chủ đề qua nhiều đoạn. |
| **Tài liệu kỹ thuật** | Thuật ngữ chuyên ngành, định nghĩa và các bước trong một quy trình. |
| **Hội thoại** | Cách câu hỏi, câu trả lời và các lượt trao đổi nối tiếp nhau. |
| **Mã nguồn** | Cú pháp, quy ước định danh và cấu trúc của chương trình, khi mục tiêu bao gồm xử lý mã. |

Ví dụ, trong câu **“Hôm nay trời mưa nên tôi mang ô”**, đoạn **“Hôm nay trời mưa nên tôi mang”** là ngữ cảnh cho phần tiếp theo **“ô”**. Sau khi mã hóa, đơn vị dự đoán cụ thể là token tiếp theo theo cách tách của tokenizer. Khi chọn nguồn văn bản, cần xét loại ngữ cảnh mà mô hình cần được tiếp xúc.

**Corpus** là tập văn bản được tập hợp để mô hình học. Khi chuẩn bị corpus, cần xác định nguồn gốc và quyền sử dụng, kiểm tra văn bản lỗi hoặc nhiễu, kiểm soát trùng lặp và xem xét các loại nội dung xuất hiện quá nhiều hoặc quá ít. Văn bản sai vẫn cung cấp tín hiệu huấn luyện nếu được giữ trong corpus.

| Tập dữ liệu | Vai trò |
|---|---|
| **Train** | Cung cấp các ví dụ để tính gradient và cập nhật tham số. |
| **Validation** | Dùng để so sánh cấu hình hoặc chọn checkpoint. Các ví dụ validation không được dùng để cập nhật tham số. |
| **Test** | Dùng để đánh giá độc lập sau khi đã chốt cấu hình và checkpoint. |

**Chia corpus trước khi tạo cửa sổ.** Chẳng hạn, từ đoạn A B C D E F, hai cửa sổ A B C D và B C D E chia sẻ ba token ở cùng các vị trí nguồn. Nếu tạo cửa sổ trước rồi chia ngẫu nhiên, hai cửa sổ gần như giống nhau có thể rơi vào train và validation. Chia văn bản trước và chỉ lấy cửa sổ nằm trọn trong từng tập giúp tránh kiểu rò rỉ do cửa sổ chồng lấn qua ranh giới. Việc kiểm soát các đoạn trùng lặp ở những nơi khác trong corpus là bước riêng.

## 3.2. Tokenizer và vocabulary [LT]

**Tokenizer** tách văn bản thành các đơn vị gọi là token và ánh xạ chúng sang ID. **Vocabulary** là tập các token mà tokenizer có thể biểu diễn. Cùng một đoạn văn có thể cho số token khác nhau tùy tokenizer.

| Cách biểu diễn | Đơn vị token | Đánh đổi |
|---|---|---|
| **Character-level** | Ký tự | Từ vựng thường nhỏ, nhưng một từ gồm nhiều token nên chuỗi thường dài hơn. |
| **Word-level** | Từ | Chuỗi có thể ngắn hơn, nhưng cần xử lý từ hiếm hoặc từ ngoài từ vựng. |
| **Subword** | Đơn vị nhỏ hơn từ hoặc cả từ | Có thể giữ các cụm phổ biến dưới dạng một token và biểu diễn từ hiếm bằng nhiều phần nhỏ. |

**Byte Pair Encoding (BPE)** học các quy tắc gộp cặp đơn vị liền kề thường gặp. Ví dụ, nếu cặp “a” và “n” xuất hiện nhiều, một bước gộp có thể tạo đơn vị “an”. Các bước tiếp theo có thể tiếp tục gộp đơn vị đã tạo. Ví dụ này minh họa nguyên lý, còn quy tắc gộp thực tế phụ thuộc dữ liệu. GPT-2 là một ví dụ sử dụng BPE ở mức byte. [3][ref3] [18][ref18]

Giới hạn ngữ cảnh được tính theo token của tokenizer tương ứng. Một giới hạn 128 token ký tự và một giới hạn 128 token BPE có thể bao phủ lượng văn bản khác nhau. Các token đặc biệt như **BOS** (đầu chuỗi), **EOS** (cuối chuỗi), **PAD** (đệm) và **UNK** (ngoài từ vựng) cũng phụ thuộc vào thiết kế tokenizer.

## 3.3. Input–target shifting [LT]

Với đoạn liên tiếp gồm **T + 1** token, lấy **T** token đầu làm input và **T** token cuối làm target. Mỗi target là token đứng ngay sau input tại vị trí tương ứng.

$$
X=(x_1,\ldots,x_T),\qquad Y=(x_2,\ldots,x_{T+1})
$$

**LaTeX để dán vào ô Equation của Word**



Dùng một từ vựng ký tự giả định gồm bốn ID: **H = 0, E = 1, L = 2, O = 3**. Chuỗi **HELLO** được mã hóa thành **[0, 1, 2, 2, 3]**. Hai lát cắt của dãy ID tạo thành input và target.

```mermaid
flowchart TD
    A["Văn bản HELLO"] -->|Tokenizer ký tự| B["Token IDs 0, 1, 2, 2, 3"]
    B -->|Bốn ID đầu| C["Input HELL · 0, 1, 2, 2"]
    B -->|Bốn ID cuối| D["Target ELLO · 1, 2, 2, 3"]
```

| Vị trí | Token input | Token target | Ngữ cảnh được phép dùng để dự đoán |
|---:|:---:|:---:|---|
| 1 | H | E | H |
| 2 | E | L | HE |
| 3 | L | L | HEL |
| 4 | L | O | HELL |

Ở vị trí 3, input và target đều là **L** vì hai ký tự liên tiếp trong văn bản giống nhau. Chúng vẫn đến từ hai vị trí khác nhau trong corpus. Việc dịch một vị trí xác định token cần dự đoán. Causal mask giới hạn phần input mà mỗi dự đoán được sử dụng.

## 3.4. Embedding và thông tin vị trí [LT]

Trong kiến trúc dùng embedding vị trí học được theo phép cộng, mỗi ID tra một vector trong bảng **token embedding** có kích thước **[V, d]**. Mỗi vị trí trong cửa sổ cũng tra một vector trong bảng **positional embedding học được** có kích thước **[C, d]**. Hai vector có cùng số chiều nên được cộng theo từng thành phần. Mô hình áp dụng dropout lên tổng này trong huấn luyện.

$$
h_t^{(0)}=\mathrm{Dropout}(E[x_t]+P[t])
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
h_t^{(0)}=\mathrm{Dropout}(E[x_t]+P[t])
~~~

Ở đây **E** là bảng embedding token, **P** là bảng embedding vị trí, còn **t** là vị trí trong cửa sổ. Trong công thức, vị trí t đếm từ 1. Với bảng đánh chỉ số từ 0, vị trí t tra hàng t − 1 của bảng P. Hai lần xuất hiện của cùng một token tra cùng vector token, nhưng có thể được cộng với hai vector vị trí khác nhau. Các thành phần của embedding được điều chỉnh theo mục tiêu huấn luyện. Chẳng hạn, hai ký tự **L** trong input **HELL** đều tra hàng có ID **2**. Chúng ở hai vị trí khác nhau nên nhận hai vector vị trí khác nhau. Nếu vector token minh họa là **(1, 2)** và hai vector vị trí là **(0, 1)** và **(1, 0)**, hai tổng trước dropout lần lượt là **(1, 3)** và **(2, 2)**.

## 3.5. Tensor shapes và ký hiệu [LT]

| Ký hiệu | Ý nghĩa |
|---|---|
| **B** | Số cửa sổ trong một batch. |
| **T** | Số token đầu vào trong mỗi cửa sổ. |
| **d** | Số chiều của vector biểu diễn tại mỗi vị trí. |
| **V** | Số token trong vocabulary. |
| **C** | Số vị trí tối đa mô hình hỗ trợ. Mỗi input có T ≤ C. |

| Thành phần | Kích thước | Ý nghĩa |
|---|---|---|
| Input IDs | **[B, T]** | Một ID cho mỗi vị trí đầu vào. |
| Target IDs | **[B, T]** | Một ID đúng cho mỗi dự đoán. |
| Biểu diễn sau embedding | **[B, T, d]** | Một vector **d** chiều cho mỗi vị trí. |
| Logits | **[B, T, V]** | Một điểm số thực chưa chuẩn hóa cho mỗi token ứng viên tại mỗi vị trí. |

Với một cửa sổ **HELL** trong batch và vector minh họa hai chiều, ta có **B = 1**, **T = 4**, **d = 2** và **V = 4**. Input và target cùng có kích thước **[1, 4]**. Mô hình tra embedding cho input để tạo tensor **[1, 4, 2]**. Đầu ra có kích thước **[1, 4, 4]**, tức bốn điểm số ứng với H, E, L và O tại mỗi vị trí. Softmax theo chiều từ vựng chuyển các điểm số tại từng vị trí thành một phân phối xác suất.

```mermaid
flowchart TD
    I["Input IDs · 1 × 4"] --> E["Biểu diễn sau embedding · 1 × 4 × 2"]
    E -->|Mạng và đầu ra dự đoán| L["Logits · 1 × 4 × 4"]
    L --> M["Đối chiếu theo từng vị trí"]
    Y["Target IDs · 1 × 4"] --> M
```

**Target giữ dạng ID** vì mỗi vị trí chỉ cần chỉ ra token đúng. Chẳng hạn, ở vị trí thứ hai, bốn logits được đối chiếu với ID **2** của ký tự **L**. Nếu mọi cửa sổ trong batch đều đầy đủ và không có vị trí đệm, không cần mask cho padding hoặc cho loss tại vị trí đệm. Causal mask vẫn giới hạn các vị trí mà mô hình được dùng khi dự đoán.

[ref3]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[ref18]: https://aclanthology.org/P16-1162/



---

<a id="chuong-4"></a>

# Chương 4. Cơ chế bên trong Transformer decoder-only

Transformer decoder-only biến biểu diễn của mỗi vị trí thành một vector đã kết hợp thông tin từ phần ngữ cảnh được phép. Sau đó, prediction head biến vector ấy thành điểm số trên từ vựng. Hai phép biến đổi chính bên trong block là **attention trộn thông tin giữa các vị trí** và **FFN biến đổi các đặc trưng tại từng vị trí**.

## 4.1. Luồng tổng thể [LT]

**Vai trò của decoder-only trong LLM tự hồi quy.** Decoder-only xử lý prompt và phần văn bản sinh tiếp bằng cùng một ngăn xếp Transformer. Causal self-attention cho phép vị trí **t** dùng thông tin từ chính nó và các vị trí trước để dự đoán token tại vị trí **t + 1**. Khi huấn luyện, chuỗi đầu vào đã có sẵn nên mạng có thể tính dự đoán ở nhiều vị trí trong một lượt forward, trong khi causal mask giữ đúng giới hạn ngữ cảnh ở từng vị trí. Khi sinh văn bản, mô hình dùng logits ở vị trí cuối để chọn token tiếp theo, nối token đó vào chuỗi rồi lặp lại. Sự tương ứng giữa mục tiêu học và cách sinh khiến decoder-only trở thành một kiến trúc nền phổ biến cho LLM sinh văn bản. [2][transformer] [GPT-2][gpt2]

Xét một decoder-only dùng **Pre-LayerNorm (Pre-LN)**. Đầu vào đã có biểu diễn token và thông tin vị trí, dạng **[B, T, d]**, với B là số chuỗi, T là số vị trí và d là chiều biểu diễn. Mỗi block giữ nguyên kích thước này. Sau **L** block, một LayerNorm cuối chuẩn hóa biểu diễn trước khi head chiếu chiều **d** thành chiều từ vựng **V**.

**Luồng toàn mô hình.** Token IDs **[B, T]** được tra embedding. Trong kiến trúc đang xét, mô hình cộng embedding vị trí rồi áp dụng dropout khi huấn luyện. Tensor **[B, T, d]** đi qua **L block**, sau đó qua **LayerNorm cuối** và **prediction head** để tạo logits **[B, T, V]**. Sơ đồ bên dưới mở một block để thấy hai đường residual.

~~~mermaid
flowchart TD
    X["Đầu vào block · B × T × d"] --> N1["LayerNorm"]
    N1 --> A["Causal multi-head self-attention"]
    A --> R1["Cộng residual"]
    X --> R1
    R1 --> N2["LayerNorm"]
    N2 --> F["FFN"]
    F --> R2["Cộng residual"]
    R1 --> R2
    R2 --> Y["Đầu ra block · B × T × d"]
~~~

| Thành phần | Decoder của Transformer gốc | Decoder-only Pre-LN đang xét |
|---|---|---|
| Sub-layer | Masked self-attention, cross-attention, FFN | Causal self-attention, FFN |
| Nguồn ngữ cảnh | Chuỗi đích và biểu diễn riêng từ encoder | Cùng chuỗi đầu vào |
| LayerNorm | Sau mỗi phép cộng residual, tức Post-LN | Trước attention và FFN, thêm LayerNorm cuối trước head |

Pre-LN mô tả vị trí của LayerNorm. *Decoder-only* mô tả cách tổ chức mạng. Hai đặc điểm này là hai lựa chọn kiến trúc riêng. [2][transformer] [20][preln]

## 4.2. Query, Key, Value [LT]

Mỗi head tạo **Query (Q)**, **Key (K)** và **Value (V)** bằng ba phép chiếu học được từ cùng biểu diễn đầu vào. Có thể hiểu query là thông tin vị trí hiện tại dùng để tìm, key là thông tin dùng để so khớp, còn value là nội dung được lấy về và trộn. Query và key quyết định **trọng số**. Value quyết định **nội dung được tổng hợp**.

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
~~~

Ở đây X là ma trận biểu diễn của một chuỗi ở đầu vào nhánh attention. Công thức lược bias để làm rõ phép chiếu. Nếu X có dạng **[T, d]**, Q và K có dạng **[T, dₖ]**. Trong cách chia head đang xét, ma trận value cũng có dạng **[T, dₖ]**. Ký hiệu V trong phép tính attention chỉ *value*, còn V trong kích thước logits chỉ *số token trong từ vựng*.

Cùng một token có thể cho Q, K và value khác nhau tại hai vị trí vì vector đầu vào của nó có thể chứa thông tin vị trí và ngữ cảnh đã tích lũy từ các block trước.

## 4.3. Scaled dot-product attention [LT]

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}+M\right)V
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}+M\right)V
~~~

Với một head, hàng **i** của Q ứng với vị trí đang tìm thông tin. Hàng **j** của K và V ứng với vị trí cung cấp thông tin. Tích **QKᵀ** tạo ma trận **[T, T]** chứa điểm so khớp giữa các cặp vị trí. Sau khi chia cho căn bậc hai của dₖ và cộng mask M, softmax chạy **theo từng hàng**. Nhân ma trận trọng số với ma trận value cho tổng có trọng số tại mỗi vị trí.

Nếu các thành phần của query và key độc lập, có trung bình 0 và phương sai 1, tích vô hướng của hai vector có phương sai dₖ. Chia cho căn bậc hai của dₖ đưa phương sai về 1 dưới giả định đó, giúp hạn chế điểm số quá lớn làm softmax bão hòa. [2][transformer]

Ví dụ riêng về bước scale. Với query **(1, 1, 1, 1)** và key **(1, 1, 1, 1)**, tích vô hướng bằng **4**. Vì **dₖ = 4**, điểm sau scale là **4/√4 = 2**. Ví dụ ba token bên dưới dùng head một chiều để có thể tính toàn bộ softmax bằng tay.

### Ví dụ tính tay với ba token

Chọn một head có **dₖ = 1** để thấy rõ vai trò của mask và softmax. Với ba vị trí A, B, C, lần lượt đặt query là **(1, 1, 1)**, key là **(0, ln 2, ln 4)** và value là **(2, 4, 8)**. Mỗi phần tử trong ba dãy là một vector một chiều. Các số được chọn để tính tay, không biểu thị trọng số học được.

| Vị trí hỏi | Điểm sau mask, theo thứ tự A, B, C | Trọng số sau softmax | Tổng có trọng số |
|---|---|---|---|
| A | 0, −∞, −∞ | 1, 0, 0 | 2 |
| B | 0, ln 2, −∞ | 1/3, 2/3, 0 | 10/3 |
| C | 0, ln 2, ln 4 | 1/7, 2/7, 4/7 | 6 |

Có thể đọc hàng B theo luồng sau. Các phép tính của A và C dùng cùng quy trình với phần ngữ cảnh được phép tương ứng.

~~~mermaid
flowchart TD
    Q["Query tại B"] --> S["So khớp ba key · 0, ln 2, ln 4"]
    S --> M["Causal mask · chặn C"]
    M --> W["Softmax · 1/3, 2/3, 0"]
    W --> Y["Trộn value · đầu ra 10/3"]
    V["Value · 2, 4, 8"] --> Y
~~~

Vì dₖ = 1 nên hệ số chia bằng 1. **Softmax trong attention** chuẩn hóa điểm của các key cho từng query. Gọi sᵢⱼ là điểm đã scale và cộng mask của query i với key j. Trọng số aᵢⱼ là:

$$
a_{ij}=\frac{e^{s_{ij}}}{\sum_{k=1}^{T}e^{s_{ik}}}
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
a_{ij}=\frac{e^{s_{ij}}}{\sum_{k=1}^{T}e^{s_{ik}}}
~~~

Tại B, ba điểm sau mask là **(0, ln 2, −∞)**. Lấy mũ được **(1, 2, 0)**, rồi chia từng giá trị cho tổng **3** để được **(1/3, 2/3, 0)**. Các trọng số không âm và cộng lại bằng 1 trước dropout. Value tại C có trọng số 0, nên đầu ra của B là **(1/3) × 2 + (2/3) × 4 = 10/3**. Tại C, kết quả là **(1 × 2 + 2 × 4 + 4 × 8) / 7 = 6**.

## 4.4. Causal mask [LT]

Causal mask cộng **0** vào các ô mà vị trí hỏi được phép nhìn và **−∞** vào các ô chỉ đến tương lai. Sau softmax, ô bị chặn nhận trọng số 0.

| Vị trí hỏi | A | B | C |
|---|---|---|---|
| A | Cho phép | Chặn | Chặn |
| B | Cho phép | Cho phép | Chặn |
| C | Cho phép | Cho phép | Cho phép |

Mỗi vị trí nhìn được **chính nó và các vị trí trước**. **Causal mask quy định được đọc token nào. Target dịch một vị trí quy định phải dự đoán token nào.** Với input `H E L L` và target `E L L O`, vị trí thứ hai chứa `E`. Nó được dùng `H` và `E` để dự đoán target `L`. Ký tự `L` ở vị trí thứ ba có trong input của cả lượt forward, nhưng bị che đối với dự đoán ở vị trí thứ hai.

Khi đầu vào huấn luyện đã có sẵn, có thể tính tất cả các hàng attention cùng lượt mà đầu ra tại từng vị trí vẫn chỉ phụ thuộc vào tiền tố hợp lệ.

| Loại mask | Kiểm soát điều gì? |
|---|---|
| **Causal mask** | Những vị trí nào được dùng làm ngữ cảnh khi tính attention. |
| **Padding mask** | Các vị trí đệm nào phải được loại khỏi ngữ cảnh attention. |
| **Loss mask** | Các vị trí target nào được tính vào loss. |

## 4.5. Multi-head attention [LT]

Với **h** head bằng nhau, mỗi head có chiều **dₖ = d/h**, với d chia hết cho h. Mỗi head có bộ chiếu riêng và tính trọng số attention riêng. Ghép kết quả các head theo chiều đặc trưng rồi dùng một phép chiếu đầu ra để trộn thông tin giữa các head. Chẳng hạn, **d = 8** và **h = 2** cho hai đầu ra **[T, 4]**, ghép thành **[T, 8]** trước phép chiếu cuối.

Với attention dày đặc trên một chuỗi, tính điểm và tổng có trọng số tốn **O(T²d)** vì có T² cặp vị trí. Các phép chiếu Q, K, V và chiếu đầu ra tốn **O(Td²)**. Đây là hai khoản tính toán riêng. [2][transformer]

## 4.6. Feed-forward network [LT]

FFN dùng chung một mạng cho mọi vị trí. Mỗi vector đi qua hai lớp Linear với kích thước **d → m → d**, có GELU ở giữa để tạo phép biến đổi phi tuyến. Trong cấu hình minh họa, **m = 4d**. Độ rộng **m** và hàm kích hoạt là lựa chọn của kiến trúc. Sau attention đã kết hợp thông tin từ ngữ cảnh, FFN biến đổi các đặc trưng trong từng vector mà không trộn thêm vị trí. [2][transformer] [21][gelu]

## 4.7. Pre-LayerNorm, residual và dropout [LT]

**LayerNorm** tính trung bình và phương sai theo chiều đặc trưng của từng vector vị trí. Nó trừ trung bình, chia cho căn bậc hai của phương sai cộng ε để ổn định số học, rồi áp dụng hệ số scale và bias học được. Với Pre-LN, vector đã chuẩn hóa đi vào nhánh attention hoặc FFN.

$$
U=X+\mathrm{Attention}(\mathrm{LN}_1(X)),\qquad Y=U+\mathrm{FFN}(\mathrm{LN}_2(U))
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
U=X+\mathrm{Attention}(\mathrm{LN}_1(X)),\qquad Y=U+\mathrm{FFN}(\mathrm{LN}_2(U))
~~~

Ở đây X là đầu vào block, U là kết quả sau nhánh attention và Y là đầu ra block. Công thức lược dropout. Hai phép cộng residual giữ đường truyền trực tiếp cho biểu diễn và gradient qua các block. [19][ln] [20][preln]

**Dropout** ngẫu nhiên đưa một phần giá trị về 0 trong huấn luyện để regularize mô hình. Trong cấu hình đang xét, có thể đặt dropout sau phép cộng embedding, trên trọng số attention sau softmax và ở đầu ra hai nhánh trước khi cộng residual. Ở chế độ đánh giá, dropout được tắt.

## 4.8. Prediction head và weight tying [LT]

Prediction head tuyến tính chiếu vector **d** chiều tại mỗi vị trí thành **V** logits. Với head không bias và **weight tying**, ma trận head dùng chung tham số với bảng token embedding E có kích thước **[V, d]**. Viết H là tensor biểu diễn cuối theo quy ước vector hàng:

$$
Z=HE^{\mathsf{T}}
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
Z=HE^{\mathsf{T}}
~~~

Tensor Z có dạng **[B, T, V]**. Tại vị trí **t**, vector logits có **V** điểm số cho các token ứng viên tại vị trí **t + 1**. Khi huấn luyện, mỗi vector logits được đối chiếu với target tương ứng. Khi sinh văn bản, mô hình dùng vector logits ở vị trí cuối của ngữ cảnh hiện có để chọn token kế tiếp.

**Hai trục Softmax cần phân biệt.** Trong attention, Softmax chạy theo **các vị trí key trong chuỗi** để trộn các vector value. Khi cần chuyển logits của prediction head thành xác suất, Softmax chạy theo **các token ứng viên trong từ vựng**.

Một ma trận E được dùng ở hai chỗ và chỉ được tính một lần khi đếm tham số. [Weight tying][tying]

## 4.9. Đếm số tham số [LT]

Xét block có bốn phép chiếu attention dạng **d → d** khi gộp các head, FFN dạng **d → m → d** và hai LayerNorm. Các phép chiếu có bias, LayerNorm có scale và bias.

| Thành phần mỗi block | Trọng số | Bias và tham số chuẩn hóa |
|---|---:|---:|
| Bốn phép chiếu Q, K, V và đầu ra | 4d² | 4d |
| Hai lớp Linear của FFN | 2dm | m + d |
| Hai LayerNorm | 0 | 4d |
| **Tổng** | **4d² + 2dm** | **9d + m** |

$$
P_{\mathrm{block}}=4d^2+2dm+9d+m
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
P_{\mathrm{block}}=4d^2+2dm+9d+m
~~~

Với từ vựng **V**, tối đa **C** vị trí, **L** block, embedding vị trí học được, LayerNorm cuối và head dùng weight tying không bias:

$$
P_{\mathrm{total}}=Vd+Cd+LP_{\mathrm{block}}+2d
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
P_{\mathrm{total}}=Vd+Cd+LP_{\mathrm{block}}+2d
~~~

Các hạng tử lần lượt đếm token embedding, positional embedding, các block và LayerNorm cuối. Số head không xuất hiện trực tiếp trong biểu thức này vì tổng chiều các head được giữ bằng d. Đây là số tham số học được. Batch size và độ dài chuỗi đang xử lý ảnh hưởng đến lượng tính toán, còn kích thước bảng embedding vị trí phụ thuộc vào giới hạn C. Công thức áp dụng cho cấu hình vừa mô tả. Khi đổi cách chiếu hoặc tách trọng số của head khỏi embedding, cần đếm lại các thành phần tương ứng.

[transformer]: https://arxiv.org/html/1706.03762
[ln]: https://arxiv.org/abs/1607.06450
[preln]: https://proceedings.mlr.press/v119/xiong20b.html
[gelu]: https://arxiv.org/abs/1606.08415
[tying]: https://aclanthology.org/E17-2025/
[gpt2]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf


---

<a id="chuong-5"></a>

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


---

<a id="chuong-6"></a>

# Chương 6. Cơ chế sinh văn bản, ngữ cảnh và prompting

Khi nhận prompt, LLM decoder-only tính điểm cho những token có thể đứng tiếp theo. **Decoding** là quy tắc dùng các điểm đó để chọn token. Token được chọn trở thành một phần ngữ cảnh ở lượt sau. Vì vậy, hai cách decoding có thể tạo hai đoạn văn khác nhau dù dùng cùng prompt và cùng trọng số.

## 6.1. Logits, Softmax và temperature [LT]

Ở mỗi bước sinh, lấy vector logits tại **vị trí cuối có token thực** trong chuỗi đang xét. Vector này có V phần tử, mỗi phần tử là một điểm số cho một token trong từ vựng. Trong sampling, chia điểm cho **temperature** τ rồi áp dụng Softmax theo chiều từ vựng.

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_{j=1}^{V}\exp(z_j/\tau)},\qquad \tau>0
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
p_i=\frac{\exp(z_i/\tau)}{\sum_{j=1}^{V}\exp(z_j/\tau)},\qquad \tau>0
~~~

Với cùng hai logits **2 và 1**, ta được:

| Temperature | Xác suất ứng viên thứ nhất | Xác suất ứng viên thứ hai |
|---:|---:|---:|
| 0,5 | 88,1% | 11,9% |
| 1 | 73,1% | 26,9% |
| 2 | 62,2% | 37,8% |

Temperature thấp làm phân phối tập trung hơn vào ứng viên có điểm cao. Temperature cao làm phân phối đều hơn. Với τ dương, phép chia giữ nguyên thứ tự điểm, nên ứng viên có logit lớn nhất vẫn đứng đầu. Công thức trên chỉ áp dụng với τ > 0.

**Phân phối gốc và phân phối lấy mẫu.** Softmax với τ = 1 trên logits chưa lọc cho phân phối dự đoán của mô hình. Temperature và bộ lọc có thể tạo một phân phối khác để chọn token. Ở τ thấp, các ứng viên điểm cao nhận phần lớn khối xác suất, nhưng sampling vẫn có thể chọn token khác nếu xác suất của nó còn dương. Khi hiện thực Softmax, có thể trừ điểm lớn nhất khỏi mọi điểm đã scale trước khi lấy mũ để ổn định số học. Phép trừ chung giữ nguyên phân phối.

**Hai giới hạn của temperature.** Khi τ tiến về 0 từ phía dương, xác suất tập trung vào các token có logit cực đại. Nếu có một cực đại duy nhất, xác suất của token đó tiến tới 1. Nếu nhiều token đồng hạng cực đại, giới hạn chia đều xác suất cho chúng, còn greedy cần quy tắc phá hòa. Khi τ tiến tới vô cùng, phân phối tiến tới đều trên V token nếu mọi logit đều hữu hạn và chưa lọc. Một số API quy ước τ = 0 là greedy. Đây là quy ước giao diện, vì công thức chia logits cho τ chỉ dùng khi τ > 0.

## 6.2. Greedy decoding [LT]

**Greedy** chọn token có logit lớn nhất tại mỗi bước. Có thể lấy argmax trực tiếp từ logits. Với điểm số và quy tắc xử lý trường hợp bằng điểm cố định, lựa chọn này xác định. Đổi seed không tự tạo thêm đa dạng cho greedy.

$$
y_t=\arg\max_{1\le i\le V}z_i
$$

**LaTeX để dán vào Word**

~~~latex
y_t=\arg\max_{1\le i\le V}z_i
~~~

Greedy tối ưu lựa chọn **tại bước hiện tại**. Ví dụ minh họa, chọn A với xác suất 0,6 rồi chọn X với xác suất có điều kiện 0,5 cho xác suất cả nhánh là 0,30. Chọn B với xác suất 0,4 rồi chọn Y với xác suất có điều kiện 0,9 cho xác suất 0,36. Vì vậy, token đứng đầu ở bước đầu chưa bảo đảm tạo chuỗi có xác suất lớn nhất. Greedy cũng có thể dẫn đến văn bản lặp hoặc ít đa dạng. [9][degeneration]

### Beam search và điểm của cả chuỗi

**Beam search** giữ một số hữu hạn tiền tố có điểm cao, gọi là độ rộng beam. Mỗi lượt, nó mở rộng các tiền tố bằng các token ứng viên rồi xếp hạng các chuỗi mới. Với beam rộng 2 trong ví dụ trên, có thể giữ cả A và B ở lượt đầu. Nếu đánh giá hai chuỗi cùng độ dài, nhánh BY có điểm cao hơn AX vì 0,36 > 0,30. Beam search chỉ xét những nhánh còn trong beam nên vẫn có thể bỏ qua chuỗi tối ưu toàn cục.

Với prompt x, chuỗi sinh y gồm n token và log tự nhiên, log-xác suất của chuỗi bằng tổng log-xác suất có điều kiện của từng token. Một cách xếp hạng các chuỗi khác độ dài là chia tổng này cho lũy thừa của n:

$$
\log P(y_{1:n}\mid x)=\sum_{t=1}^{n}\log p(y_t\mid x,y_{<t}),\qquad s=\frac{\log P(y_{1:n}\mid x)}{n^\alpha}
$$

**LaTeX để dán vào Word**

~~~latex
\log P(y_{1:n}\mid x)=\sum_{t=1}^{n}\log p(y_t\mid x,y_{<t}),\qquad s=\frac{\log P(y_{1:n}\mid x)}{n^\alpha}
~~~

Với n > 0 và α = 0, điểm là log-xác suất gốc. Với α > 0, cách chuẩn hóa này giảm thiên hướng ưu tiên chuỗi ngắn do cộng dồn các log-xác suất không dương. Giá trị s là **điểm xếp hạng**, không phải xác suất. Quy ước đếm độ dài, xử lý EOS và chuẩn hóa có thể khác theo triển khai. [Tài liệu decoding][generation]

## 6.3. Sampling [LT]

**Sampling** rút một token theo phân phối xác suất. Ví dụ, với A có xác suất 0,75 và B có xác suất 0,25, có thể hình dung rút một số đều trong khoảng từ 0 đến 1. Nếu số nhỏ hơn 0,75 thì chọn A, còn lại chọn B. Một lượt rút hoàn toàn có thể chọn B dù A có điểm cao hơn.

Seed giúp kiểm soát chuỗi số giả ngẫu nhiên trong cùng điều kiện thực thi. Khả năng lặp lại còn phụ thuộc môi trường, cấu hình và cách triển khai. Temperature điều chỉnh mức tập trung của phân phối. Độ đúng của nội dung và chất lượng của sự đa dạng vẫn cần đánh giá riêng.

## 6.4. Top-k và top-p [LT]

Hai bộ lọc dưới đây giới hạn tập ứng viên trước khi lấy mẫu.

| Bộ lọc | Cách chọn ứng viên |
|---|---|
| **Top-k** | Giữ k token có điểm cao nhất rồi chuẩn hóa xác suất trên tập giữ lại. |
| **Top-p (nucleus)** | Xếp token theo xác suất giảm dần, giữ tiền tố ngắn nhất có tổng xác suất đạt ít nhất p, rồi chuẩn hóa lại. Số token được giữ thay đổi theo phân phối tại mỗi bước. [9][degeneration] |

Gọi π là thứ tự chỉ số sau khi sắp xếp xác suất giảm dần, với quy tắc phá hòa cố định. Top-k lấy k chỉ số đầu. Top-p tìm điểm cắt m nhỏ nhất đạt ngưỡng. Với tập ứng viên S đã chọn, xác suất của các token trong S được chuẩn hóa lại trước khi lấy mẫu.

$$
S_k=\{\pi_1,\ldots,\pi_k\},\qquad m=\min\left\{r:\sum_{j=1}^{r}p_{\pi_j}\ge p\right\},\qquad S_p=\{\pi_1,\ldots,\pi_m\}
$$

**LaTeX để dán vào Word**

~~~latex
S_k=\{\pi_1,\ldots,\pi_k\},\qquad m=\min\left\{r:\sum_{j=1}^{r}p_{\pi_j}\ge p\right\},\qquad S_p=\{\pi_1,\ldots,\pi_m\}
~~~

$$
\tilde p_i=\frac{p_i}{\sum_{j\in S}p_j}\quad(i\in S),\qquad \tilde p_i=0\quad(i\notin S),\qquad y_t\sim\operatorname{Categorical}(\tilde p)
$$

**LaTeX để dán vào Word**

~~~latex
\tilde p_i=\frac{p_i}{\sum_{j\in S}p_j}\quad(i\in S),\qquad \tilde p_i=0\quad(i\notin S),\qquad y_t\sim\operatorname{Categorical}(\tilde p)
~~~

Ví dụ với phân phối sau temperature:

| Ứng viên | Xác suất | Tổng tích lũy |
|---|---:|---:|
| A | 0,50 | 0,50 |
| B | 0,25 | 0,75 |
| C | 0,15 | 0,90 |
| D | 0,10 | 1,00 |

- **Top-k với k = 2** giữ A, B. Chia cho tổng 0,75, ta được xác suất xấp xỉ **0,667 và 0,333**.
- **Top-p với p = 0,80** giữ A, B, C. Sau A và B, tổng mới là 0,75 nên phải giữ thêm C. Chia cho tổng 0,90, ta được xác suất xấp xỉ **0,556, 0,278 và 0,167**.

Token đã bị lọc có xác suất lấy mẫu bằng 0. Các giá trị sau chuẩn hóa được làm tròn riêng.

**Khi bật cả hai bộ lọc, thứ tự có thể ảnh hưởng kết quả.** Với phân phối trên, nếu áp dụng top-k = 2 trước, phân phối còn lại là khoảng 0,667 và 0,333. Top-p = 0,60 khi đó chỉ giữ A. Nếu áp dụng top-p = 0,60 trước, phải giữ cả A và B để vượt ngưỡng, rồi top-k = 2 vẫn giữ cả hai. Do đó, cần nói rõ top-p đang cộng dồn trên phân phối nào. Một cách thực hiện là đặt logits của các token bị loại thành −∞ rồi dùng Softmax trên tập còn lại để lấy mẫu.

### Điều chỉnh lặp và lọc ứng viên

| Kỹ thuật | Tác động |
|---|---|
| **Repetition penalty** | Giảm sức cạnh tranh của token đã xuất hiện. Công thức và phạm vi lịch sử tùy triển khai. |
| **Presence / frequency penalty** | Presence phạt dựa trên việc token đã xuất hiện hay chưa. Frequency tăng mức phạt theo số lần xuất hiện. |
| **No-repeat n-gram** | Chặn ứng viên nếu việc nối nó sẽ tạo lại một n-gram đã xuất hiện trong phạm vi kiểm tra. |
| **Min-p** | Giữ token có xác suất ít nhất bằng một tỷ lệ của xác suất lớn nhất ở bước đó. Đây là bộ lọc theo xác suất, nên có thể giữ cả token lặp nếu token đó đủ điểm. |

Các biện pháp chống lặp có thể ảnh hưởng đến những chỗ cần lặp hợp lệ như tên riêng hoặc cấu trúc mã nguồn. [Tài liệu decoding][generation]

## 6.5. Vòng lặp và điều kiện dừng [LT]

Ví dụ bên dưới dùng tokenizer ký tự và prompt **HE**. Trong bộ logits minh họa, **L** đứng đầu nên greedy chọn L và ngữ cảnh trở thành **HEL**. Nếu dùng sampling trên cùng logits và **R** còn trong tập ứng viên, R vẫn có thể được chọn. Khi đó ngữ cảnh trở thành **HER**.

~~~mermaid
flowchart TD
    A["Prompt và cấu hình sinh"] --> B["Tokenizer tạo token IDs"]
    B --> W["Xác định ngữ cảnh được dùng"]
    W --> F["Forward · có thể dùng KV cache"]
    F --> L["Lấy logits ở vị trí token thực cuối"]
    L --> D{"Quy tắc decoding"}
    D -->|Greedy| G["Argmax trên logits"]
    D -->|Sampling| S["Temperature · lọc nếu bật · chuẩn hóa · lấy mẫu"]
    G --> J["Nối token ID và tăng bộ đếm"]
    S --> J
    J --> Q{"EOS, chuỗi dừng hoặc chạm giới hạn?"}
    Q -->|Tiếp tục| W
    Q -->|Dừng| O["Giải mã các ID đã sinh"]
~~~

**Theo dõi hai lượt sinh.** Giả sử vocabulary minh họa có H, E, L, O và R. Bảng dùng greedy và logits giả định để làm rõ thứ tự tính.

| Lượt | Ngữ cảnh mô hình đọc | Logits theo thứ tự H, E, L, O, R | Token chọn | Chuỗi sau khi nối |
|---:|---|---|---|---|
| 1 | HE | −2, −1, 3, 0, 2 | L | HEL |
| 2 | HEL | −1, 0, 4, 2, −2 | L | HELL |

Nếu giới hạn là **hai token mới**, phần sinh trả về là **LL** khi hệ thống chỉ trả completion. **HELL** là chuỗi đầy đủ gồm prompt và completion. Ở lượt 2, vector logits được tính từ **HEL**. Nó không phải vector của lượt 1 được dùng lại. Nếu lượt 1 lấy mẫu ra R, lượt 2 sẽ tính logits từ **HER**.

Vòng lặp làm việc với **token ID**. Khi cần trả văn bản, tokenizer giải mã các ID. Streaming có thể giải mã và gửi dần phần đã sinh trong lúc vòng lặp tiếp tục.

Các điều kiện dừng thường gồm **EOS** nếu mô hình hỗ trợ, giới hạn **max_new_tokens** tính trên số token mới, hoặc quy tắc của hệ thống như gặp chuỗi dừng. Ví dụ, prompt có 12 token và giới hạn sinh là 4 thì mô hình sinh tối đa 4 token mới, có thể dừng sớm nếu gặp điều kiện khác.

**EOS và chuỗi dừng là hai cơ chế riêng.** EOS thường là một token đặc biệt được kiểm tra qua ID. Chuỗi dừng do ứng dụng quy định có thể trải qua nhiều token và cần được phát hiện trên phần văn bản đã giải mã hoặc bằng cơ chế tương đương. Cách trả về có thể loại EOS hoặc phần chuỗi dừng tùy giao diện. Nếu ngân sách token mới bằng 0, vòng lặp kết thúc ngay.

## 6.6. Cửa sổ ngữ cảnh [LT]

Cửa sổ ngữ cảnh giới hạn số token mô hình có thể dùng trong một lần xử lý theo thiết lập đang xét. Chỉ dẫn, lịch sử hội thoại, tài liệu, ví dụ và phần đã sinh đều có thể chiếm chỗ trong cửa sổ.

Một cách triển khai đơn giản là **chỉ giữ C token cuối** khi chuỗi vượt giới hạn. Ví dụ, với C = 4 và chuỗi **A B C D E**, lượt forward tiếp theo chỉ nhận **B C D E**. Nếu hệ thống dùng embedding vị trí tuyệt đối và đánh lại vị trí trong mỗi cửa sổ, B sẽ nhận vị trí đầu tiên trong cửa sổ mới. Đây là một chính sách triển khai. Các hệ thống khác có thể giới hạn, cắt bớt hoặc quản lý ngữ cảnh theo cách khác.

Nằm trong cửa sổ giúp thông tin có thể được truy cập. Mức độ mô hình thực sự sử dụng thông tin còn phụ thuộc vào vị trí và tác vụ. Nghiên cứu *Lost in the Middle* ghi nhận hiệu năng có thể giảm khi thông tin liên quan nằm giữa đầu vào dài trong các tác vụ được khảo sát. [10][middle]

## 6.7. KV cache [LT]

**KV cache** giữ lại các tensor Key và Value đã tính ở từng lớp attention. Sau khi xử lý prompt, ở lượt giải mã tiếp theo, mô hình tính phần mới cho token vừa thêm và dùng query mới để truy cập cả K/V đã lưu lẫn K/V mới. Trong causal attention chuẩn, token mới xuất hiện phía sau nên không làm thay đổi biểu diễn của các vị trí trước đó nếu ngữ cảnh và vị trí cũ được giữ nguyên.

| Cách xử lý | Công việc ở lượt kế tiếp |
|---|---|
| Tính lại toàn bộ tiền tố | Chạy lại trên cả các vị trí đã xử lý và token mới. |
| Dùng KV cache | Tính phần mới, rồi đọc K/V đã lưu để thực hiện attention. |

Cache giảm tính toán lặp và cần thêm bộ nhớ. Trọng số mô hình giữ nguyên. Giới hạn ngữ cảnh vẫn do kiến trúc và cách triển khai quyết định. Khi chính sách cắt cửa sổ đánh lại vị trí, cần xét lại tính hợp lệ của K/V đã lưu.

**Prefill và decode.** Prefill xử lý các vị trí của prompt và, nếu bật cache, lưu K/V theo từng lớp. Logits tại vị trí cuối của prompt dùng để chọn token sinh đầu tiên. Ở lượt decode tiếp theo, query của token vừa chọn vẫn phải so khớp với các key hợp lệ đã lưu. Do đó, dùng cache giảm việc tính lại biểu diễn cũ, nhưng mỗi bước vẫn có chi phí đọc và chú ý đến ngữ cảnh. Bộ nhớ cache tăng theo số token lưu giữ, số lớp, số đầu K/V, chiều mỗi đầu, số chuỗi và số byte mỗi phần tử.

**Ước tính bộ nhớ KV cache.** Với cache dày đặc, cùng kích thước ở mỗi lớp, hệ số 2 tính cả Key và Value:

$$
M_{\mathrm{KV}}=2BTLh_{\mathrm{kv}}d_hb
$$

**LaTeX để dán vào Word**

~~~latex
M_{\mathrm{KV}}=2BTLh_{\mathrm{kv}}d_hb
~~~

Trong đó B là số chuỗi, T là số token lưu mỗi chuỗi, L là số lớp, hₖᵥ là số head Key/Value, dₕ là chiều mỗi head và b là số byte mỗi phần tử. Ví dụ với **B = 1, L = 2, hₖᵥ = 4, dₕ = 32**, FP32 có **b = 4**, ta cần **2.048 byte mỗi token**. Với **T = 128**, tổng là **262.144 byte = 256 KiB**. Đây là dung lượng lý thuyết của các tensor K/V, chưa tính phần quản lý bộ nhớ. [Tài liệu KV cache][cache]

## 6.8. Prompting và in-context learning [LT]

Một prompt có thể chỉ định **nhiệm vụ, dữ liệu đầu vào, định dạng đầu ra và giới hạn**. Chẳng hạn, với bài toán gắn nhãn phản hồi khách hàng, prompt có thể yêu cầu trả về đúng một nhãn “Tích cực” hoặc “Tiêu cực”.

| Thiết lập | Ví dụ được đưa vào prompt |
|---|---|
| **Zero-shot** | Chỉ nêu nhiệm vụ và phản hồi cần gắn nhãn. |
| **One-shot** | Thêm một cặp phản hồi và nhãn mẫu. |
| **Few-shot** | Thêm vài cặp phản hồi và nhãn mẫu trước trường hợp cần xử lý. |

**In-context learning** mô tả khả năng điều chỉnh đầu ra dựa trên thông tin hoặc ví dụ trong ngữ cảnh. Trọng số giữ nguyên trong lần suy luận đó. Fine-tuning điều chỉnh tham số thông qua tối ưu trên dữ liệu. Khi so sánh hai prompt, giữ cùng mô hình, dữ liệu kiểm tra và cấu hình decoding để thấy rõ tác động của prompt. [4][gpt3]

**Chat template.** Với mô hình hội thoại, hệ thống tuần tự hóa danh sách tin nhắn thành một chuỗi đầu vào theo mẫu của mô hình. Vai trò `system` thường chứa chỉ dẫn chung, `user` chứa yêu cầu, còn `assistant` đánh dấu phản hồi trước đó hoặc lượt sắp sinh. Template có thể chèn token điều khiển để đánh dấu vai trò, kết thúc lượt hoặc bắt đầu phản hồi. Token cụ thể và cách định dạng phụ thuộc mô hình và tokenizer. [Tài liệu chat template][chat]

## 6.9. Training và inference [LT]

| Tiêu chí | Training tự hồi quy | Inference sinh văn bản |
|---|---|---|
| Nguồn tiền tố | Token thật có sẵn trong dữ liệu. | Prompt và các token vừa được chọn. |
| Tính toán theo vị trí | Tính nhiều dự đoán cùng lượt forward với causal mask. | Có thể xử lý các vị trí prompt cùng lượt. Các token mới được sinh tuần tự. |
| Đầu ra được dùng thế nào? | Logits tại các vị trí hợp lệ được đối chiếu với target để tính loss. | Logits tại vị trí cuối của ngữ cảnh được dùng để chọn token tiếp theo. |
| Gradient và tham số | Tính gradient, sau đó optimizer cập nhật tham số. | Thông thường chạy ngoài cơ chế theo dõi gradient, giữ trọng số cố định. |
| Dropout | Bật nếu được cấu hình. | Tắt trong chế độ đánh giá. |

Với **HE** trong dữ liệu **HELLO**, lúc train, dự đoán R vẫn được chấm với target L và phần input tiếp theo đã có sẵn. Lúc sinh, nếu decoding chọn R, mô hình thực sự đọc **HER** ở lượt sau. Việc dùng tiền tố thật trong huấn luyện gọi là **teacher forcing**. Khi suy luận, mô hình phải tiếp tục từ token do chính quy tắc decoding chọn. Sự lệch giữa hai kiểu ngữ cảnh này gọi là **exposure bias**. Một lựa chọn lệch hướng có thể ảnh hưởng các lượt sau, dù điều đó không xảy ra với mọi lỗi. [Nghiên cứu exposure bias][exposure]

**[GH] Phạm vi triển khai của nhóm.** Custom model dùng tokenizer ký tự, không dừng theo EOS và không dùng KV cache. Mỗi lượt forward chỉ nhận tối đa **128 token ký tự cuối**, đánh lại vị trí từ 0 trong cửa sổ. Giới hạn này áp dụng cho ngữ cảnh đưa vào mạng, còn hàm vẫn giữ chuỗi ID đầy đủ để trả kết quả và dừng theo `max_new_tokens`. Số **256 KiB** ở mục 6.7 là ước tính *nếu* bổ sung KV cache với cấu hình baseline, chưa phải số đo của code nhóm.

[gpt3]: https://arxiv.org/abs/2005.14165
[degeneration]: https://arxiv.org/abs/1904.09751
[middle]: https://arxiv.org/abs/2307.03172

[generation]: https://huggingface.co/docs/transformers/en/main_classes/text_generation
[chat]: https://huggingface.co/docs/transformers/en/chat_templating
[cache]: https://huggingface.co/docs/transformers/en/kv_cache
[exposure]: https://arxiv.org/abs/2204.01171


---

<a id="chuong-7"></a>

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

## 7.1. Đánh giá dự đoán ngôn ngữ [LT]

Nhóm sử dụng **Cross-Entropy Loss** và **Perplexity (PPL)** làm các chỉ số đánh giá chính, phù hợp với mục tiêu dự đoán ký tự tiếp theo của mô hình decoder-only tự xây. **Next-token accuracy** được dùng bổ sung để đo tỷ lệ ký tự dự đoán đúng. Bảng kết quả chính so sánh trước và sau huấn luyện bổ sung trên toàn validation được trình bày tại mục **7.7.2**; số liệu trên 4.096 target dùng trong quá trình chọn checkpoint được trình bày riêng, không trộn với kết quả toàn validation.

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

## 7.2. Đánh giá bổ sung theo tác vụ và định tính [LT]

EM, Token-level F1, BLEU và ROUGE được sử dụng như các phép đo bổ sung về mức trùng với tham chiếu viết tiếp. Các điểm này không thay thế Loss/PPL trong đánh giá chính, và không được diễn giải thành điểm benchmark hỏi đáp, dịch máy hoặc tóm tắt.

### 7.2.1. Đánh giá độ đúng và trùng khớp

Các chỉ số dưới đây đối chiếu dự đoán với nhãn đúng hoặc văn bản tham chiếu. Cần chọn chỉ số theo tác vụ và công bố quy tắc chuẩn hóa, tách token, tập đánh giá và cách tổng hợp điểm.

| Chỉ số | Ý nghĩa và cách tính | Tác vụ thường dùng |
|---|---|---|
| **Accuracy** | Tỷ lệ mẫu được chấm đúng trên tổng số mẫu đánh giá. Tiêu chí “đúng” phải được xác định trước, chẳng hạn nhãn lựa chọn trùng nhãn chuẩn. | Phân loại, trắc nghiệm hoặc hỏi đáp có tiêu chí chấm đúng/sai rõ ràng. |
| **Exact Match (EM)** | Tỷ lệ câu trả lời khớp hoàn toàn với một đáp án tham chiếu được chấp nhận, sau bước chuẩn hóa nếu quy trình đánh giá có quy định. | Hỏi đáp ngắn, trích xuất đáp án. |
| **Token-level F1** | Trung bình điều hòa của precision và recall tính từ token trùng giữa câu trả lời và đáp án; ghi nhận mức khớp một phần. Token lặp được tính theo số lần xuất hiện, không chỉ theo tập token duy nhất. | Hỏi đáp, trích xuất đáp án. |
| **BLEU** | Kết hợp precision n-gram có chặn số lần trùng bằng trung bình nhân và hệ số phạt đầu ra quá ngắn; BLEU-4 thường xét n-gram từ 1 đến 4. | Dịch máy; cần nêu rõ chấm theo corpus hay từng câu, cách tokenization và smoothing. |
| **ROUGE-1 / ROUGE-2 / ROUGE-L** | ROUGE-1 đo trùng unigram; ROUGE-2 đo trùng bigram; ROUGE-L dựa trên **chuỗi con chung dài nhất theo thứ tự (LCS), không bắt buộc liên tiếp**. Cần ghi rõ báo cáo precision, recall hay F1. | Tóm tắt văn bản và đối chiếu với bản tóm tắt tham chiếu. |

**Accuracy và EM.** Accuracy bằng số mẫu đúng chia tổng số mẫu; EM là trung bình của điểm 1 khi câu trả lời khớp hoàn toàn và 0 khi không khớp. Hai chỉ số có thể cho cùng giá trị nếu tiêu chí chấm đúng chính là khớp đáp án, nhưng không đồng nghĩa trong mọi tác vụ. Trong đánh giá SQuAD, EM và F1 áp dụng chuẩn hóa chữ thường, dấu câu, mạo từ tiếng Anh và khoảng trắng; khi có nhiều đáp án hợp lệ, lấy điểm tốt nhất trên các đáp án của mỗi câu hỏi. Không tự động áp dụng bước bỏ mạo từ tiếng Anh cho mọi ngôn ngữ. [Mã đánh giá SQuAD](https://github.com/huggingface/evaluate/blob/main/metrics/squad/compute_score.py).

**Token-level F1.** Gọi m là số token trùng có tính số lần xuất hiện, a là số token của câu trả lời và b là số token của đáp án. Khi các mẫu số khác 0:

$$
P = m/a,\qquad R = m/b,\qquad F_1 = 2PR/(P+R).
$$

Khi không có token trùng và cả hai chuỗi không rỗng, F1 bằng 0. Trường hợp chuỗi rỗng phải theo quy ước của benchmark. Ví dụ minh họa dùng token tách theo khoảng trắng, đáp án “mèo đen nằm” và dự đoán “mèo đen” có P = 1, R = 2/3 và F1 = 0,8, nhưng EM = 0. Đây là ví dụ giải thích, không phải kết quả thực nghiệm của nhóm. Token dùng chấm F1 không nhất thiết là token ký tự hoặc BPE của model.

**BLEU và ROUGE.** Hai nhóm chỉ số phản ánh mức trùng bề mặt với tham chiếu, không trực tiếp xác nhận sự đúng đắn của thông tin. Một cách diễn đạt khác nhưng đúng có thể nhận điểm thấp; văn bản trùng nhiều từ vẫn có thể sai chi tiết. BLEU có cơ chế phạt đầu ra quá ngắn; ROUGE cần chỉ rõ biến thể và cách tổng hợp để diễn giải điểm đúng. Tham khảo [Papineni và cộng sự, 2002 — BLEU](https://aclanthology.org/P02-1040/) và [Lin, 2004 — ROUGE](https://aclanthology.org/W04-1013/).

### 7.2.2. Phạm vi áp dụng trong thực nghiệm của nhóm [TN/GH]

Pipeline gốc trong `src/evaluate.py` trả về **loss, perplexity và số token đánh giá**. Các mẫu Q2–Q3 là viết tiếp văn bản mở, chưa có bộ đáp án chuẩn để chấm các chỉ số trùng khớp trên chính các mẫu đó. Phép đo bổ sung ở mục 7.5 ghi nhận next-token accuracy; mục 7.6 thiết lập riêng 100 cặp prompt–phần tiếp nối tham chiếu trên validation để đo EM, Token-level F1, BLEU và ROUGE. Các điểm trùng khớp này không phải điểm hỏi đáp, dịch hay tóm tắt.

Muốn bổ sung kết quả định lượng, cần xác định tác vụ, dữ liệu kiểm tra và đáp án hợp lệ trước khi tính điểm. Với mô hình ngôn ngữ ký tự, có thể đo riêng **next-token accuracy** bằng tỷ lệ argmax dự đoán đúng ký tự đích trên ngữ cảnh thật; đây là độ đúng ở mức token, không phải tỷ lệ trả lời đúng câu hỏi. Không dùng đầu ra GPT-2 làm đáp án chuẩn mặc định, và không coi một phần tiếp nối duy nhất là toàn bộ đáp án đúng cho tác vụ viết tiếp mở.

### 7.2.3. Đánh giá định tính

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

## 7.5. Kết quả đánh giá định lượng của mô hình nhóm [TN]

### 7.5.1. Diễn biến huấn luyện theo số liệu đã lưu

Nguồn: `outputs/metrics/training.csv`. Mỗi lượt đánh giá dưới đây dùng **4.096 target ký tự trên validation**, không phải toàn bộ tập validation.

| Mốc đánh giá | Train evaluation loss | Validation loss | Validation perplexity | Số target validation |
|---|---:|---:|---:|---:|
| Trước cập nhật trọng số — step 0 | 4,182068 | 4,190625 | 66,064074 | 4.096 |
| Step 100 | 2,671153 | 2,677279 | 14,545464 | 4.096 |
| Step 500 | 2,491099 | 2,498260 | 12,161314 | 4.096 |
| Checkpoint tốt nhất — step 900 | 2,440160 | **2,422787** | **11,277247** | 4.096 |
| Kết thúc huấn luyện — step 1.000 | 2,424880 | 2,423902 | 11,289830 | 4.096 |

So với step 0, tại step 900 validation loss giảm **42,19%**, còn perplexity giảm **82,93%** trên cùng phạm vi đánh giá. Đây là phần trăm giảm của hai chỉ số, **không phải phần trăm tăng accuracy**. Step 1.000 có train evaluation loss thấp hơn nhưng validation loss nhỉnh hơn step 900; vì vậy `best.pt` ở step 900 phù hợp với tiêu chí chọn checkpoint theo validation loss nhỏ nhất. Một chênh lệch nhỏ cuối lượt train chưa đủ để kết luận mô hình overfit nghiêm trọng.

### 7.5.2. Đo bổ sung next-token accuracy từ checkpoint

Đã chạy inference trực tiếp trên `checkpoints/best.pt`, không huấn luyện lại. **Next-token accuracy** ở đây là tỷ lệ `argmax(logits)` trùng ký tự đích khi nhận ngữ cảnh thật (*teacher forcing*); không phải tỷ lệ model trả lời đúng câu hỏi hoặc tạo đúng cả đoạn văn.

| Phạm vi đo trên validation | Target đúng / tổng target | Next-token accuracy | Loss đo lại | Perplexity đo lại |
|---|---:|---:|---:|---:|
| 4.096 target đầu — cùng phạm vi log huấn luyện | 1.166 / 4.096 | **28,4668%** | 2,422787 | 11,277247 |
| Toàn bộ target hợp lệ của validation | 32.753 / 111.539 | **29,3646%** | 2,409205 | 11,125114 |

Validation có 111.540 token ký tự; token đầu không có tiền tố để dự đoán nên toàn bộ phép đo có **111.539 target**. Context được đặt lại theo từng chunk dài tối đa 128 vị trí, target không chồng lặp, giữ cả đoạn đuôi. Kết quả toàn validation khác log 4.096 target vì khác phạm vi dữ liệu được chấm, không phải vì thay đổi checkpoint. Validation đã được dùng để chọn checkpoint, nên đây **không phải điểm trên tập test độc lập**.

Kết quả 4.096 target tái lập đúng loss và PPL của step 900 trong CSV. Script đo bổ sung là `scripts/evaluate_token_accuracy.py`; kết quả lưu tại `outputs/metrics/token_accuracy.json` và `outputs/metrics/token_accuracy_full_validation.json`. Các file kết quả này nằm trong thư mục output được Git ignore theo cấu hình hiện tại; số liệu chính được ghi đầy đủ trong bảng trên.

~~~powershell
python -m scripts.evaluate_token_accuracy
python -m scripts.evaluate_token_accuracy --max-tokens 111539 --output outputs/metrics/token_accuracy_full_validation.json
~~~

Thông tin tái lập: CPU, PyTorch `2.14.1+cpu`, tokenizer ký tự 66 ID; SHA-256 checkpoint `7c54afa91c25ab86c024cd9a67994ba2b0e7dc7d60bc660caf71a208186c5c68`; SHA-256 corpus `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Đây là môi trường của phép đo bổ sung, không thay thế metadata môi trường của lượt huấn luyện cũ.

### 7.5.3. Trạng thái các chỉ số độ đúng và trùng khớp

| Chỉ số | Kết quả có thể báo cáo | Giới hạn diễn giải |
|---|---|---|
| **Accuracy** | Next-token accuracy **29,3646%** trên toàn bộ validation; **28,4668%** trên 4.096 target đầu. | Chỉ là độ đúng dự đoán ký tự kế tiếp. Chưa có answer-level accuracy cho hỏi đáp hoặc phân loại. |
| **Exact Match (EM)** | **Đã đo trên bộ viết tiếp tham chiếu ở mục 7.6.** | Khớp cả đoạn tiếp nối; không phải EM trên bộ hỏi đáp. |
| **Token-level F1** | **Đã đo trên bộ viết tiếp tham chiếu ở mục 7.6.** | Token từ dùng để chấm điểm, không phải token ký tự của model; không phải điểm SQuAD. |
| **BLEU** | **Đã đo corpus BLEU-4 và BLEU-1 ở mục 7.6.** | Chỉ đo trùng n-gram của phần tiếp nối, không phải chất lượng dịch máy. |
| **ROUGE-1 / ROUGE-2 / ROUGE-L** | **Đã đo ở mục 7.6.** | Chấm trùng với phần tiếp nối thật, không phải điểm trên bộ tóm tắt. |

**Nhận xét tổng hợp.** Loss và PPL giảm trong lượt train, cùng accuracy đo trực tiếp từ checkpoint, cho thấy mô hình đã học được quy luật dự đoán ký tự trên dữ liệu validation của Tiny Shakespeare. Các con số này chưa chứng minh khả năng hỏi đáp, tóm tắt, dịch hoặc độ đúng thông tin. Đánh giá mạch lạc, mức lặp và mức bám prompt vẫn cần đọc các mẫu sinh Q2–Q3; EM, F1, BLEU và ROUGE được tính riêng từ văn bản sinh và tham chiếu ở mục 7.6, không quy đổi từ loss/PPL.

## 7.6. Đo bổ sung EM, F1, BLEU và ROUGE trên phần tiếp nối tham chiếu [TN]

### 7.6.1. Thiết kế và quy trình

Phép đo bổ sung dùng checkpoint **best.pt, step 900**, giữ nguyên trọng số. Từ validation Tiny Shakespeare, lấy **100 block không chồng lặp**, mỗi block dài 192 ký tự; chọn đều theo vị trí trên toàn bộ các block đủ độ dài. Mỗi mẫu dùng **128 ký tự đầu làm prompt**, **64 ký tự tiếp theo làm một tham chiếu duy nhất**. Model chỉ nhận prompt và tự hồi quy sinh 64 ký tự; phần tham chiếu không được đưa vào model trong lúc sinh. Chỉ chấm phần mới sinh, không tính prompt.

Chạy bốn cấu hình trên cùng 100 mẫu: greedy và sampling với seed **42, 43, 44**. Sampling dùng **temperature 0,8, top-k 20, top-p 0,9**; seed được đặt lại cho từng prompt theo hành vi hàm sinh gốc. Greedy không dùng các tham số sampling. Tổng cộng **400 đoạn sinh, 25.600 ký tự mới**. Các cấu hình được xác định trước khi xem điểm, không tìm kiếm cấu hình tốt nhất trên bộ này.

**Quy ước chấm điểm:**

- EM raw so khớp nguyên văn cả phần tiếp nối; EM normalized so khớp danh sách token sau chuẩn hóa.
- Token chấm điểm là các chuỗi chữ/số ASCII liên tiếp theo regex `[a-z0-9]+` sau khi chuyển chữ thường; không stemming, không bỏ mạo từ. Đây là token từ để đánh giá, khác token ký tự của model và khác chuẩn hóa SQuAD.
- Token-level F1 đếm giao multiset của token, sau đó lấy trung bình F1 từng mẫu. ROUGE-1/2/L cũng tính precision, recall và F1 từng mẫu rồi lấy trung bình; bảng chính báo cáo **F1**.
- Corpus BLEU-4 cộng số n-gram trùng có chặn và tổng số n-gram trên 100 mẫu, dùng trọng số đều 1/4 cho bốn bậc, có brevity penalty, **không smoothing**. BLEU-1 được báo bổ sung để quan sát trùng unigram.
- Các đoạn được cắt đúng số ký tự, không chỉnh biên từ; token từ ở đầu/cuối đoạn có thể không đầy đủ. Quy tắc này áp dụng như nhau cho dự đoán và tham chiếu, nhưng có thể ảnh hưởng điểm.
- Tất cả điểm trong bảng bên dưới được nhân 100, trên **thang 0–100**. Chỉ EM mang nghĩa phần trăm mẫu khớp hoàn toàn; F1/BLEU/ROUGE không phải phần trăm câu trả lời đúng.

Cách tính dựa trên định nghĩa [BLEU](https://aclanthology.org/P02-1040/) và [ROUGE](https://aclanthology.org/W04-1013/); implementation bổ sung dùng Python standard library và được kiểm tra bằng các trường hợp trùng hoàn toàn, không trùng, token lặp, đổi thứ tự, clipping và brevity penalty.

### 7.6.2. Kết quả thực đo

| Cấu hình | EM raw | EM normalized | Token-level F1 | BLEU-4 corpus | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy — seed 42 | 0,0000 | 0,0000 | **3,3582** | 0,0000 | **3,3582** | 0,0000 | **3,2915** |
| Sampling — seed 42 | 0,0000 | 0,0000 | 1,9934 | 0,0000 | 1,9934 | 0,0000 | 1,9134 |
| Sampling — seed 43 | 0,0000 | 0,0000 | 1,6608 | 0,0000 | 1,6608 | 0,0000 | 1,6608 |
| Sampling — seed 44 | 0,0000 | 0,0000 | 2,4092 | 0,0000 | 2,4092 | 0,0000 | 2,4092 |
| Trung bình ba lượt sampling | 0,0000 | 0,0000 | **2,0211** | 0,0000 | **2,0211** | 0,0000 | **1,9944** |

Dòng trung bình là trung bình số học điểm của ba seed, không phải một lượt corpus BLEU tính gộp trên 300 mẫu. Token-level F1 trùng ROUGE-1 F1 vì phép đo này dùng cùng tokenization, cùng đếm unigram và cùng cách lấy trung bình; đó không phải hai bằng chứng độc lập.

| Cấu hình | BLEU-1 corpus (0–100) | Unigram trùng / tổng unigram sinh | Bigram trùng / tổng bigram sinh |
|---|---:|---:|---:|
| Greedy — seed 42 | 2,9412 | 49 / 1.666 | 0 / 1.566 |
| Sampling — seed 42 | 2,0129 | 25 / 1.242 | 0 / 1.142 |
| Sampling — seed 43 | 1,6094 | 22 / 1.367 | 0 / 1.267 |
| Sampling — seed 44 | 2,3628 | 31 / 1.312 | 0 / 1.212 |

Mỗi lượt có tổng **1.238 token từ tham chiếu** và brevity penalty bằng **1**. Không có bigram, trigram hoặc 4-gram trùng ở bất kỳ cấu hình nào. Vì vậy ROUGE-2 và BLEU-4 không smoothing bằng **0 đúng theo phép tính**, không phải thiếu dữ liệu hoặc chưa chạy đánh giá. EM raw và normalized đều ghi nhận **0/100** mẫu khớp ở từng cấu hình.

### 7.6.3. Diễn giải và giới hạn

Các kết quả cho thấy model nhỏ chưa tái tạo tốt các phần tiếp nối thật ở mức từ và cụm từ theo thiết kế này, dù dự đoán ký tự khi nhận ngữ cảnh thật đạt next-token accuracy 29,3646% trên toàn validation. Đây là hai phép đo khác nhau: accuracy dùng teacher forcing, còn overlap chấm đoạn tự sinh nhiều bước, trong đó sai lệch có thể tích lũy.

Greedy có điểm overlap cao hơn ba lượt sampling trong bộ mẫu này; chưa đủ để kết luận greedy tạo văn bản mạch lạc hoặc hữu ích hơn nói chung. Chỉ có một tham chiếu cho mỗi prompt, trong khi viết tiếp có nhiều đáp án hợp lý, nên điểm trùng thấp không đồng nghĩa mọi phần tiếp nối đều sai. Các điểm này **không phải độ đúng thông tin, không phải kết quả trên benchmark hỏi đáp, dịch máy hay tóm tắt**, và không so trực tiếp với điểm công bố của các benchmark đó.

Validation đã tham gia chọn checkpoint, nên đây là đánh giá bổ sung trên validation, **không phải tập test độc lập**. Không có phép so GPT-2 trong lượt đo này. Cần dữ liệu tác vụ riêng và đáp án chuẩn nếu muốn kết luận về năng lực hỏi đáp, dịch hoặc tóm tắt.

### 7.6.4. Bằng chứng và tái lập

Chạy từ thư mục gốc project:

~~~powershell
python -m scripts.evaluate_continuations
~~~

- Script: `scripts/evaluate_continuations.py`; test công thức: `tests/test_continuation_metrics.py`.
- Kết quả: `outputs/metrics/continuation_evaluation.json`, gồm cấu hình, vị trí mẫu, prompt, tham chiếu, toàn bộ văn bản sinh, điểm từng mẫu và điểm tổng hợp. File output được Git ignore theo cấu hình hiện có; bảng kết quả được ghi trong tài liệu.
- Đã kiểm tra lại điểm từng mẫu và corpus BLEU của cả **400 đoạn sinh**, cùng độ dài prompt/tham chiếu/đầu ra.
- Checkpoint SHA-256: `7c54afa91c25ab86c024cd9a67994ba2b0e7dc7d60bc660caf71a208186c5c68`; corpus SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
- Môi trường đo: CPU, PyTorch `2.14.1+cpu`. Không thay đổi model, tokenizer hay dữ liệu gốc.

## 7.7. Cải thiện model bằng huấn luyện bổ sung và đánh giá trước/sau [TN]

### 7.7.1. Thiết kế cải thiện

Giữ nguyên mô hình **421.632 tham số**, tokenizer, dữ liệu train/validation, batch size 8, context 128 và learning rate 0,0003. Tiếp tục từ `checkpoints/latest.pt` ở step 1.000 đến tổng **5.000 optimizer steps**, giữ optimizer state và RNG khi resume. Không đưa tham chiếu của bộ đánh giá vào dữ liệu train và không tối ưu trực tiếp F1/BLEU/ROUGE. Đây là một lượt train tiếp với seed 42, không phải thí nghiệm nhiều seed huấn luyện.

Lượt cải thiện dùng thư mục riêng `checkpoints/improved/` và `outputs/improved/`. Các checkpoint và output baseline được giữ nguyên. Chọn checkpoint mới theo validation loss nhỏ nhất trên 4.096 target đầu, đúng tiêu chí cũ; không chọn theo điểm overlap của 100 prompt.

Checkpoint được chọn ở **step 4700**, validation loss trên 4.096 target là **1,898185**, PPL **6,673769**.

### 7.7.2. Đánh giá dự đoán ngôn ngữ — kết quả chính

Nhóm sử dụng **Cross-Entropy Loss** và **Perplexity (PPL)** để đánh giá khả năng mô hình dự đoán ký tự tiếp theo từ ngữ cảnh. Hai chỉ số càng thấp thì mô hình càng gán xác suất tốt hơn cho các ký tự đích theo cách tổng hợp của phép đo trên cùng dữ liệu đánh giá. Next-token accuracy được báo cáo bổ sung, không phải tỷ lệ trả lời đúng câu hỏi.

Kết quả dưới đây được đo trên **111.539 target của toàn bộ validation**, sử dụng cùng tokenizer ký tự và cùng quy trình cấp ngữ cảnh. Context được đặt lại theo chunk tối đa 128 vị trí; mỗi target được chấm một lần và token đầu toàn chuỗi không được tính làm target.

| Chỉ số | Model ban đầu — step 900 | Model cải thiện — step 4.700 |
|---|---:|---:|
| **Cross-Entropy Loss ↓** | 2,409205 | **1,940076** |
| **Perplexity ↓** | 11,125114 | **6,959282** |
| Next-token Accuracy ↑ — bổ sung | 29,36% | **42,71%** |
| Target ký tự dự đoán đúng | 32.753 / 111.539 | 47.639 / 111.539 |

**Nhận xét.** Sau huấn luyện bổ sung, loss và PPL đều giảm, đồng thời accuracy ký tự tăng **13,3460 điểm phần trăm** theo số liệu chưa làm tròn. Kết quả cho thấy model dự đoán ký tự tiếp theo tốt hơn trên validation. Các chỉ số được đo trực tiếp, không quy đổi loss/PPL thành accuracy.

**Phạm vi kết luận.** Đây chưa phải điểm trên tập test độc lập vì validation đã tham gia chọn checkpoint. Các chỉ số này không trực tiếp đo độ đúng thông tin hoặc độ mạch lạc của văn bản tự sinh; cũng không so trực tiếp accuracy/loss/PPL theo ký tự của model nhóm với các chỉ số theo BPE của GPT-2. Các phép đo overlap và ví dụ sinh ở những mục tiếp theo là bằng chứng bổ sung, được giữ nguyên kết quả thực đo, kể cả điểm 0.

### 7.7.3. Kết quả viết tiếp tham chiếu trước/sau

Giữ nguyên **100 prompt, vị trí mẫu, tham chiếu, 64 ký tự sinh, tokenization, công thức chấm và bốn cấu hình** ở mục 7.6. Bảng dùng thang **0–100**; ROUGE báo F1; BLEU-4 là corpus BLEU không smoothing. Mỗi dòng gồm 100 mẫu.

| Cấu hình | Model | EM raw | EM normalized | Token F1 | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| greedy / seed 42 | Baseline | 0,0000 | 0,0000 | 3,3582 | 0,0000 | 3,3582 | 0,0000 | 3,2915 |
| greedy / seed 42 | Cải thiện | 0,0000 | 0,0000 | 4,3962 | 0,0000 | 4,3962 | 0,0645 | 4,3248 |
| sample / seed 42 | Baseline | 0,0000 | 0,0000 | 1,9934 | 0,0000 | 1,9934 | 0,0000 | 1,9134 |
| sample / seed 42 | Cải thiện | 0,0000 | 0,0000 | 10,0578 | 0,0000 | 10,0578 | 0,0800 | 8,9938 |
| sample / seed 43 | Baseline | 0,0000 | 0,0000 | 1,6608 | 0,0000 | 1,6608 | 0,0000 | 1,6608 |
| sample / seed 43 | Cải thiện | 0,0000 | 0,0000 | 10,3707 | 0,0000 | 10,3707 | 0,1610 | 9,0389 |
| sample / seed 44 | Baseline | 0,0000 | 0,0000 | 2,4092 | 0,0000 | 2,4092 | 0,0000 | 2,4092 |
| sample / seed 44 | Cải thiện | 0,0000 | 0,0000 | 9,8268 | 0,0000 | 9,8268 | 0,0000 | 8,8433 |
| Sampling — trung bình 3 seed | Baseline | 0,0000 | 0,0000 | 2,0211 | 0,0000 | 2,0211 | 0,0000 | 1,9944 |
| Sampling — trung bình 3 seed | Cải thiện | 0,0000 | 0,0000 | 10,0851 | 0,0000 | 10,0851 | 0,0803 | 8,9587 |

Dòng trung bình sampling lấy trung bình điểm của ba seed; BLEU ở dòng này là trung bình ba corpus BLEU, không phải BLEU tính gộp trên 300 mẫu. Token F1 và ROUGE-1 trùng nhau do cùng quy tắc tokenization và tổng hợp.

**Chi tiết BLEU sau cải thiện:**

| Cấu hình | BLEU-1 (0–100) | N-gram trùng bậc 1 / 2 / 3 / 4 | Brevity penalty |
|---|---:|---|---:|
| greedy / seed 42 | 3,7179 | 68 / 1 / 0 / 0 | 1,0000 |
| sample / seed 42 | 9,3414 | 139 / 1 / 0 / 0 | 1,0000 |
| sample / seed 43 | 9,7765 | 140 / 2 / 0 / 0 | 1,0000 |
| sample / seed 44 | 9,0556 | 140 / 0 / 0 / 0 | 1,0000 |

### 7.7.4. EM theo độ dài phần tiếp nối — phân tích bổ sung

Để quan sát ảnh hưởng độ dài, lấy tiền tố 1, 4, 8, 16 hoặc 64 ký tự của **chính các đoạn greedy đã sinh**, so nguyên văn với tiền tố tham chiếu. Không sinh lại, không thay prompt, không thay thế EM 64 ký tự trong bảng chính. Điểm này đo tái tạo tiền tố ký tự, không phải EM của benchmark hỏi đáp.

| Số ký tự tiếp nối được so khớp | Baseline EM (%) | Sau cải thiện EM (%) |
|---|---:|---:|
| 1 | 25,0000 | 46,0000 |
| 4 | 1,0000 | 3,0000 |
| 8 | 0,0000 | 0,0000 |
| 16 | 0,0000 | 0,0000 |
| 64 | 0,0000 | 0,0000 |

**Ví dụ định tính:** lấy cố định ba mẫu đầu trong thứ tự đánh giá greedy, không chọn theo điểm. Prompt chỉ hiển thị 80 ký tự cuối để dễ đọc; model thực tế nhận đủ 128 ký tự.

**Mẫu 1 — vị trí validation 0**

Prompt (80 ký tự cuối):

~~~text
TISTA:
Good morrow, neighbour Gremio.
God save you, gentlemen!

PETRUCHIO:
And y
~~~

Tham chiếu:

~~~text
ou, good sir! Pray, have you not a daughter
Call'd Katharina, fa
~~~

Baseline greedy:

~~~text
 t the the the the the the the the the the the the the the the t
~~~

Sau cải thiện greedy:

~~~text
ou the so the so the so the so the so the so the so the so the s
~~~

**Mẫu 2 — vị trí validation 960**

Prompt (80 ký tự cuối):

~~~text
is I know,
She is not for your turn, the more my grief.

PETRUCHIO:
I see you do
~~~

Tham chiếu:

~~~text
 not mean to part with her,
Or else you like not of my company.

~~~

Baseline greedy:

~~~text
ur the the the the the the the the the the the the the the the t
~~~

Sau cải thiện greedy:

~~~text
 the seee the so the so the so the so the so the so the so the s
~~~

**Mẫu 3 — vị trí validation 2112**

Prompt (80 ký tự cuối):

~~~text
w the cause of your coming?

TRANIO:
Pardon me, sir, the boldness is mine own,
T
~~~

Tham chiếu:

~~~text
hat, being a stranger in this city here,
Do make myself a suitor
~~~

Baseline greedy:

~~~text
he the the the the the the the the the the the the the the the t
~~~

Sau cải thiện greedy:

~~~text
he shall the shall the so the so the so the so the so the so the
~~~


### 7.7.5. Phạm vi kết luận và tái lập

Việc train thêm có thể cải thiện một số chỉ số mà không cải thiện tất cả chiến lược hoặc seed. Các điểm 0 còn lại là kết quả thật, không thay bằng epsilon hoặc đổi công thức để làm điểm tăng. Không suy diễn điểm trùng với một tham chiếu thành chất lượng ngữ nghĩa hay khả năng làm theo chỉ dẫn. Mô hình vẫn là LM nhỏ viết tiếp Tiny Shakespeare.

Validation đã tham gia chọn checkpoint ở cả hai lượt train; chưa có test độc lập. Các vị trí tham chiếu được cố định trước lượt cải thiện, không đưa vào train. Một lượt train bổ sung chưa đo được phương sai theo seed huấn luyện; ba seed trong bảng là seed sinh văn bản.

~~~powershell
python -m scripts.improve_model --steps 5000
python -m scripts.evaluate_token_accuracy --checkpoint checkpoints/improved/best.pt --max-tokens 111539 --output outputs/improved/metrics/token_accuracy_full_validation.json
python -m scripts.evaluate_continuations --checkpoint checkpoints/improved/best.pt --output outputs/improved/metrics/continuation_evaluation.json
python -m scripts.report_improvement
~~~

Script huấn luyện sẽ từ chối ghi đè nếu lượt cải thiện đã tồn tại. Nếu cần tiếp tục lượt đó, dùng `python -m scripts.train --config configs/improved.json --resume checkpoints/improved/latest.pt --steps <tong_step_moi>`; khi thay tổng step cần ghi lại thiết kế và kết quả tương ứng.

Bằng chứng chi tiết gồm `outputs/improved/provenance.json`, CSV training, JSON accuracy và JSON toàn bộ 400 đoạn sinh. Bản tóm tắt có hash checkpoint, toàn bộ lịch sử lượt train thêm và các điểm trước/sau được lưu tại `docs/Ket_Qua_Cai_Thien_Model.json` để giữ số liệu cùng tài liệu, vì các thư mục output/checkpoint đang bị Git ignore.

SHA-256 checkpoint cải thiện: `967eabbc10be8067d67b3efe997af84c9f678997f05a7d3056f60a8fbf7e4553`. Môi trường: CPU, PyTorch `2.14.1+cpu`.

## 7.8. Bổ sung đánh giá GPT-2 và hoàn tất đối chiếu thực nghiệm [TN]

### 7.8.1. Phạm vi đo và sự phân biệt giữa điểm 0 với chưa đo

Phần này **chỉ chạy inference và chấm điểm**, không huấn luyện thêm, không thay trọng số của model nhóm hay GPT-2. Hai phiên bản model nhóm ở mục 7.6–7.7 được giữ nguyên làm kết quả lịch sử. GPT-2 pretrained `openai-community/gpt2` được nạp offline từ cache, có **124.439.808 tham số**.

GPT-2 dùng chính **100 prompt 128 ký tự, 100 tham chiếu 64 ký tự và bốn cấu hình greedy / sampling seed 42–44** đã dùng cho model nhóm. Mỗi prompt được đặt lại seed; sampling vẫn dùng temperature 0,8, top-k 20, top-p 0,9. Tuy cùng các giá trị tham số, phân phối lấy mẫu không tương đương giữa vocabulary ký tự và BPE.

Vì một token GPT-2 có thể giải mã thành nhiều ký tự, sinh đến khi phần completion đạt ít nhất 64 ký tự rồi lấy đúng 64 ký tự đầu để chấm. Dừng sớm nếu gặp EOS; có giới hạn an toàn 256 token BPE. Chỉ chấm completion, không chấm prompt; không dùng tham chiếu để chọn token hay quyết định nội dung sinh. Quy tắc dừng dùng API [StoppingCriteria của Transformers](https://huggingface.co/docs/transformers/main/en/internal/generation_utils).

Giữ nguyên scorer ở mục 7.6: word regex, EM raw và normalized, macro Token F1/ROUGE, corpus BLEU-4 không smoothing. Điểm trong bảng là **thang 0–100**; đây là chấm overlap viết tiếp theo một tham chiếu, không phải độ đúng kiến thức, benchmark QA, dịch máy hay tóm tắt.

### 7.8.2. Kết quả đối chiếu ba phiên bản

| Model | Cấu hình | EM raw | EM normalized | Token F1 | BLEU-4 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Custom step 900 | greedy / 42 | 0,0000 | 0,0000 | 3,3582 | 0,0000 | 3,3582 | 0,0000 | 3,2915 |
| Custom step 900 | sample / 42 | 0,0000 | 0,0000 | 1,9934 | 0,0000 | 1,9934 | 0,0000 | 1,9134 |
| Custom step 900 | sample / 43 | 0,0000 | 0,0000 | 1,6608 | 0,0000 | 1,6608 | 0,0000 | 1,6608 |
| Custom step 900 | sample / 44 | 0,0000 | 0,0000 | 2,4092 | 0,0000 | 2,4092 | 0,0000 | 2,4092 |
| Custom step 4700 | greedy / 42 | 0,0000 | 0,0000 | 4,3962 | 0,0000 | 4,3962 | 0,0645 | 4,3248 |
| Custom step 4700 | sample / 42 | 0,0000 | 0,0000 | 10,0578 | 0,0000 | 10,0578 | 0,0800 | 8,9938 |
| Custom step 4700 | sample / 43 | 0,0000 | 0,0000 | 10,3707 | 0,0000 | 10,3707 | 0,1610 | 9,0389 |
| Custom step 4700 | sample / 44 | 0,0000 | 0,0000 | 9,8268 | 0,0000 | 9,8268 | 0,0000 | 8,8433 |
| GPT-2 pretrained | greedy / 42 | 0,0000 | 0,0000 | 11,2157 | 0,0000 | 11,2157 | 1,2422 | 10,3952 |
| GPT-2 pretrained | sample / 42 | 0,0000 | 0,0000 | 10,7397 | 0,0000 | 10,7397 | 1,0088 | 9,3204 |
| GPT-2 pretrained | sample / 43 | 0,0000 | 0,0000 | 10,4007 | 0,0000 | 10,4007 | 0,7290 | 9,1957 |
| GPT-2 pretrained | sample / 44 | 0,0000 | 0,0000 | 10,2536 | 0,0000 | 10,2536 | 0,6908 | 8,8959 |

**Trung bình ba seed sampling (thang 0–100):**

| Model | Token F1 | BLEU-4 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|---:|---:|
| Custom step 900 | 2,0211 | 0,0000 | 2,0211 | 0,0000 | 1,9944 |
| Custom step 4700 | 10,0851 | 0,0000 | 10,0851 | 0,0803 | 8,9587 |
| GPT-2 pretrained | 10,4647 | 0,0000 | 10,4647 | 0,8095 | 9,1373 |

Đây là trung bình điểm của ba seed, không phải một corpus BLEU tính gộp. Token F1 và ROUGE-1 trùng nhau do cùng quy tắc đếm và tổng hợp, không phải hai bằng chứng độc lập.

**Chẩn đoán các điểm 0 của GPT-2:**

| Cấu hình | Mẫu EM raw đúng / 100 | Mẫu EM normalized đúng / 100 | N-gram trùng bậc 1 / 2 / 3 / 4 | Đầu ra ngắn hơn 64 ký tự |
|---|---:|---:|---|---:|
| greedy / 42 | 0 | 0 | 147 / 15 / 4 / 0 | 0 |
| sample / 42 | 0 | 0 | 140 / 13 / 3 / 0 | 0 |
| sample / 43 | 0 | 0 | 138 / 9 / 0 / 0 | 0 |
| sample / 44 | 0 | 0 | 136 / 8 / 2 / 0 | 0 |

### 7.8.3. Loss, PPL và next-token accuracy riêng của GPT-2

Đã đo teacher forcing trên toàn văn bản validation, mã hóa lại bằng tokenizer GPT-2 BPE. Chia chunk **128 token BPE**, reset context mỗi chunk, chấm mỗi target một lần và bỏ token đầu toàn chuỗi.

| Chỉ số GPT-2 | Kết quả thực đo |
|---|---:|
| Số target BPE | 36058 |
| Target BPE dự đoán đúng | 11385 |
| Next-BPE-token accuracy | 31,5741% |
| NLL trung bình / BPE token | 4,576838 |
| Perplexity / BPE token | 97,206580 |

**Không so trực tiếp accuracy, loss hoặc PPL BPE của GPT-2 với các điểm theo ký tự của model nhóm.** Đơn vị token và lượng văn bản trong context khác nhau. Đây cũng không phải answer-level accuracy; chưa có dữ liệu hỏi đáp chuẩn để chấm năng lực trả lời đúng câu hỏi.

### 7.8.4. Kết luận trong phạm vi bằng chứng

Điểm 0 sau khi chạy là **kết quả đã đo**, không đồng nghĩa chưa tính được hoặc mô hình không hỗ trợ phép đo. EM 0 chỉ cho biết không đoạn nào khớp toàn bộ tham chiếu theo quy tắc đã công bố; BLEU-4 0 chỉ cho biết các điều kiện trùng n-gram cần thiết không được đáp ứng khi không smoothing. Không dùng những quan sát này để kết luận một giới hạn cố định mà model không thể vượt qua.

So sánh ở đây đồng thời khác kiến trúc, tokenizer, dữ liệu và lịch sử huấn luyện. Các tham chiếu thuộc validation của nhóm, nhưng **không xác minh được chúng có từng xuất hiện trong pretraining của GPT-2 hay không**. Vì vậy, không coi đây là benchmark test độc lập của GPT-2 hoặc thí nghiệm chỉ đo tác động của quy mô. Với tác vụ mở, một cách viết tiếp hợp lý khác tham chiếu vẫn có thể nhận điểm overlap thấp.

Các phép đo còn thiếu đã được bổ sung cho **tác vụ viết tiếp hiện có**. Đánh giá answer-level accuracy/EM/F1 cho hỏi đáp, BLEU cho dịch hoặc ROUGE cho tóm tắt cần bộ dữ liệu riêng; không gán các điểm viết tiếp này sang những tác vụ chưa chạy.

### 7.8.5. Bằng chứng và cách tái lập

~~~powershell
python -m scripts.evaluate_gpt2_reference
python -m scripts.run_experiments --checkpoint checkpoints/improved/best.pt --with-pretrained --local-files-only
python -m scripts.report_gpt2_reference
~~~

Các lệnh chạy từ thư mục `Project_LLMs_Group4`. Không có lệnh train trong bước bổ sung này. GPT-2 nạp offline; không tải hoặc tinh chỉnh trọng số mới.

- `outputs/metrics/gpt2_reference_evaluation.json`: cấu hình, nguồn model, BPE accuracy/loss/PPL, 400 prompt–tham chiếu–completion, BPE ID sinh và điểm từng mẫu.
- `outputs/improved/samples/q2_custom.json`: 18 mẫu Q2 dùng model nhóm step 4.700.
- `outputs/improved/samples/q3_comparison.json`: ba cặp custom/GPT-2 theo runner Q3 gốc.
- Q3 gốc dùng 100 token riêng của mỗi model, không đồng nhất độ dài ký tự; giữ riêng với bộ 100 prompt giới hạn 64 ký tự trong bảng này. Không trộn hai bộ kết quả.
- `docs/Ket_Qua_Doi_Chieu_GPT2.json`: bản tóm tắt số liệu và định danh model để giữ cùng tài liệu; raw output vẫn theo chính sách Git ignore hiện tại.

GPT-2 revision: `None`; SHA-256 weights: `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. Môi trường: CPU, PyTorch `2.14.1+cpu`, Transformers `5.22.2`.

[ppl]: https://huggingface.co/docs/transformers/en/perplexity


---

<a id="chuong-8"></a>

# Chương 8. Thực nghiệm của nhóm

## 8.1. Thiết kế [TN]

Thực nghiệm kiểm tra một mô hình ngôn ngữ tự hồi quy cấp ký tự do nhóm tự triển khai và dùng GPT-2 pretrained làm đối chiếu minh họa. Các kết quả bên dưới lấy từ CSV, JSON và metadata đã lưu của dự án Project_LLMs_Group4. Outline ghi snapshot commit 99809120fcbb6b8e6cd28dd58f194f4bc39bb459. Bản mã nguồn dùng để trích dẫn là bản sao cục bộ, thiếu lịch sử Git để xác minh độc lập commit đó.

| Câu hỏi | Điều thay đổi | Bằng chứng |
|---|---|---|
| **Q1. Mô hình học được gì khi train?** | Số optimizer step của cùng một lượt train. | Train eval loss, validation loss và PPL. |
| **Q2. Decoding ảnh hưởng đầu ra ra sao?** | Chiến lược sinh, temperature, top-k hoặc top-p và seed sinh. | 18 mẫu trên cùng custom checkpoint. |
| **Q3. GPT-2 tạo đầu ra thế nào trong đối chiếu minh họa?** | Mô hình, tokenizer và thiết lập sinh được ghi theo từng mẫu. | Ba cặp mẫu trên prompt ROMEO và chín mẫu GPT-2 trên prompt JULIET. |

~~~mermaid
flowchart TD
    A["Tiny Shakespeare"] --> B["Chia tập và mã hóa ký tự"]
    B --> C["Train decoder-only"]
    C --> D["CSV loss và PPL"]
    C --> E["Checkpoint theo validation loss"]
    E --> F["Custom · sinh theo cấu hình"]
    G["GPT-2 pretrained"] --> H["GPT-2 · sinh theo cấu hình"]
    F --> I["JSON mẫu sinh"]
    H --> I
~~~

## 8.2. Cấu hình custom model [TN]

Dữ liệu Tiny Shakespeare từ karpathy/char-rnn giữ nguyên chữ hoa, dấu câu và xuống dòng. Sau khi chia tuần tự theo tỷ lệ xấp xỉ 90/10, metadata ghi **1.003.854 token train** và **111.540 token validation**. Tokenizer học vocabulary từ phần train và dùng ID 0 cho ký tự ngoài vocabulary. Vocabulary gồm **65 ký tự và UNK**, tổng cộng **66 ID**. Checksum corpus có trong phần 8.B.

| Thành phần | Thiết lập |
|---|---|
| Kiến trúc | Decoder-only Pre-LN, embedding vị trí học được, GELU, weight tying |
| Số block, số head, chiều mỗi head | 2, 4, 32 |
| Hidden size, FFN, context | 128, 512, 128 token ký tự |
| Dropout, số tham số | 0,1 và 421.632 |
| Batch size, optimizer steps | 8 và 1.000 |
| AdamW | Learning rate 0,0003, betas 0,9 và 0,999, epsilon 10⁻⁸, weight decay 0,01 cho nhóm tham số từ 2 chiều, gradient clip 1,0 |
| Scheduler và thiết bị | Learning rate cố định, CPU, FP32, seed train 42, một luồng PyTorch |
| Mốc đánh giá | Mỗi 100 bước, có mốc 0, giới hạn 4.096 target token mỗi split mỗi lần đo |
| Môi trường ghi nhận | Windows 11, Python 3.13.7, PyTorch 2.15.0+cpu |

## 8.3. Code cốt lõi và cách chạy [TN]

| Bước | Mã nguồn trong phần 8.A | Tạo ra gì? |
|---|---|---|
| Chuẩn bị dữ liệu | src/data.py, src/tokenizer.py, scripts/prepare_data.py | Các tập token, vocabulary và metadata. Cửa sổ có T + 1 token được cắt thành input và target lệch một vị trí. |
| Tính logits | src/attention.py, src/model.py | Causal attention và decoder trả logits theo từ vựng cho các vị trí đầu vào. |
| Huấn luyện | src/train.py, scripts/train.py | Cross-entropy, backward, gradient clipping, AdamW, CSV và checkpoint. |
| Đánh giá | src/evaluate.py, scripts/evaluate.py | Tổng NLL chia theo số target thực tế, rồi lấy hàm mũ để tính PPL. |
| Sinh và đối chiếu | src/generate.py, src/pretrained.py, scripts/generate.py, scripts/run_experiments.py, scripts/run_q3_extended.py | Các mẫu JSON ghi prompt, cấu hình và văn bản sinh. |
| Vẽ và kiểm thử | src/visualize.py, tests/ | Biểu đồ từ CSV và các kiểm tra hành vi mã nguồn. |

Các lệnh dưới đây chạy từ thư mục gốc repo sau khi đã cài các phụ thuộc phù hợp và có corpus gốc. Tải Tiny Shakespeare vào data/raw/input.txt theo URL trong metadata. Chạy trong một bản sao riêng nếu muốn giữ nguyên các kết quả đã lưu.

~~~bash
python -m scripts.prepare_data --raw data/raw/input.txt --output data/processed
python -m scripts.train --config configs/baseline.json
python -m scripts.run_experiments --checkpoint checkpoints/best.pt
python -m scripts.run_experiments --checkpoint checkpoints/best.pt --with-pretrained
python -m scripts.run_q3_extended
python -m pytest -q
~~~

Lệnh có --with-pretrained cần checkpoint GPT-2 tải được hoặc đã có trong cache. Bản nguồn cục bộ dùng cho chương này có mã nguồn và các bản ghi đánh giá. Corpus gốc, tensor đã xử lý và checkpoint nhị phân cần được chuẩn bị theo pipeline trên. Đánh giá bằng scripts.evaluate là lượt đo riêng trên toàn bộ target có thể chấm của validation, nên cần phân biệt với giới hạn 4.096 target trong CSV huấn luyện.

## 8.4. Kiểm chứng tính đúng [TN]

| Nhóm kiểm tra | Mục đích |
|---|---|
| test_data.py | Kiểm tra tách dữ liệu và vocabulary, bảo toàn văn bản, input–target shifting, chunk đánh giá và giới hạn số target. |
| test_attention.py | Kiểm tra causal mask và đối chiếu attention với triển khai tham chiếu PyTorch. |
| test_model.py | Kiểm tra shape, số tham số, weight tying, bất biến logits quá khứ khi đổi token tương lai, backward và checkpoint. |
| test_train.py | Kiểm tra optimizer không lặp tham số, khôi phục trạng thái, chạy liên tục so với resume và chọn lại best snapshot. |

Tôi đã đọc các test để xác nhận phạm vi kiểm tra. Các test chưa được chạy lại trong môi trường soạn chương. Số liệu và mẫu bên dưới được lấy từ kết quả đã lưu.

## 8.5. Q1. Quá trình học [TN]

| Step | Train eval loss | Validation loss | Validation PPL |
|---:|---:|---:|---:|
| 0 | 4,182068 | 4,190625 | 66,064074 |
| 100 | 2,671153 | 2,677279 | 14,545464 |
| 200 | 2,591632 | 2,572193 | 13,094512 |
| 300 | 2,540835 | 2,514442 | 12,359709 |
| 400 | 2,510121 | 2,500728 | 12,191362 |
| 500 | 2,491099 | 2,498260 | 12,161314 |
| 600 | 2,473204 | 2,467543 | 11,793430 |
| 700 | 2,451295 | 2,447718 | 11,561927 |
| 800 | 2,459250 | 2,451607 | 11,606985 |
| 900 | 2,440160 | 2,422787 | 11,277247 |
| 1000 | 2,424880 | 2,423902 | 11,289830 |

**Step 900** có validation loss thấp nhất trong 11 mốc đã ghi. **Step 1.000** là mốc cuối. Validation PPL giảm từ **66,064074** ở step 0 xuống **11,289830** ở step 1.000. Phép đo dùng 4.096 target token mỗi mốc và reset ngữ cảnh ở biên chunk. Kết quả thể hiện sự cải thiện về dự đoán token trên phần dữ liệu được đo. Train eval loss là loss đo theo quy trình đánh giá trên tập train. CSV ở phần 8.B còn có loss của batch cập nhật.

Hai mẫu greedy trước và sau train được lưu riêng. Trước train có chuỗi ký tự rời lặp dài. Sau train, mô hình tạo các cụm có vẻ giống từ nhưng vẫn lặp “the”. Hai mẫu có giới hạn sinh khác nhau (100 và 200 token), nên chỉ dùng để quan sát kiểu đầu ra, không dùng để định lượng thay đổi mức lặp.

## 8.6. Q2. Decoding trên cùng checkpoint [TN]

Prompt là ROMEO: kèm xuống dòng, checkpoint ghi trong JSON là checkpoints/best.pt và mỗi lượt dùng 100 token mới. Sáu thiết lập là greedy, sampling cơ sở, temperature 0,7, temperature 1,3, top-k 10 và top-p 0,9. Mỗi thiết lập có ba seed sinh 42, 43, 44. Đây là seed suy luận trên cùng một checkpoint.

Ba mẫu greedy giống nhau và lặp “the”. Các mẫu sampling thay đổi theo seed và thiết lập, với nhiều cụm giống tiếng Anh nhưng chưa tạo đoạn văn mạch lạc trong các mẫu đã lưu. Phần 8.B hiển thị đủ 18 mẫu và ID token tương ứng trong JSON gốc.

## 8.7. Q3. Custom model và GPT-2 pretrained [TN]

Ba cặp mẫu dùng cùng prompt ROMEO: và cùng ngân sách tối đa 100 token. GPT-2 dùng tokenizer riêng và chỉ chạy suy luận. Ở seed 42, custom model sinh cụm giống lời thoại nhưng nhiều từ khó đọc. GPT-2 tạo câu dễ đọc hơn ở các đoạn trích nhưng chuyển sang nội dung kỹ thuật, lệch hướng viết tiếp lời thoại. Cùng giới hạn số token có thể cho độ dài ký tự khác nhau.

Q3 Extended giữ GPT-2 và dùng prompt JULIET: kèm câu “What light through yonder window breaks?”. Có 9 mẫu từ greedy, sampling temperature 0,7 và sampling temperature 1,0, mỗi cấu hình chạy ba seed. Cả ba mẫu greedy lặp “I'm not sure.”. Sampling có thể tạo lời thoại khác, đổi nhân vật hoặc chuyển chủ đề. Q3 và Q3 Extended có nhiều yếu tố khác nhau, nên các kết quả chỉ mô tả các mẫu lưu được. So sánh custom model với GPT-2 cũng thay đổi đồng thời quy mô, dữ liệu, tokenizer và lịch sử huấn luyện.

## 8.8. Phạm vi kết luận [GH]

Kết quả hỗ trợ ba nhận xét trong phạm vi thực nghiệm. Custom model cải thiện dự đoán token trên phần validation đã đo. Decoding thay đổi chuỗi sinh trên cùng checkpoint. GPT-2 pretrained có thể tạo câu đọc được nhưng vẫn lặp hoặc lệch prompt trong các mẫu này. Tập kết quả gồm train, validation và các prompt minh họa. Không có test split độc lập, benchmark tác vụ, instruction tuning, RLHF hay DPO trong thực nghiệm.

## 8.9. Bổ sung đối chiếu sau huấn luyện và GPT-2 [TN]

Các mục 8.5–8.7 và phụ lục bên dưới giữ nguyên snapshot thực nghiệm ban đầu. Lượt bổ sung được lưu riêng, không thay thế các output cũ.

- Q1: huấn luyện bổ sung đã hoàn tất đến tổng step 5.000, checkpoint tốt nhất ở step 4.700. Xem thiết kế, log và kết quả trước/sau tại mục 7.7.
- Q2: đã chạy lại đủ **18 mẫu** bằng checkpoint `checkpoints/improved/best.pt`, tại `outputs/improved/samples/q2_custom.json`.
- Q3: đã chạy lại **ba cặp mẫu custom/GPT-2** bằng runner gốc, tại `outputs/improved/samples/q3_comparison.json`. GPT-2 không fine-tune.
- Đánh giá định lượng bổ sung GPT-2: **100 prompt × bốn cấu hình = 400 đoạn sinh**, cùng prompt, tham chiếu và ngân sách ký tự với model nhóm; số liệu EM/F1/BLEU/ROUGE và BPE accuracy/loss/PPL được trình bày tại mục 7.8.

Bước bổ sung đối chiếu này chỉ inference và ghi số liệu, không huấn luyện thêm. Không diễn giải điểm overlap bằng 0 thành giới hạn cố định của model. Các điểm theo tham chiếu viết tiếp không thay cho benchmark hỏi đáp, dịch hoặc tóm tắt.

## 8.A. Toàn bộ mã nguồn thực nghiệm và kiểm thử

Các khối sau sao chép mã nguồn từ snapshot cục bộ theo từng đường dẫn. Chạy pipeline theo các module trong cấu trúc repo, vì các khối Python phụ thuộc lẫn nhau.

### src/__init__.py

~~~~python
"""Custom decoder-only language model — Group 4."""

~~~~

### src/attention.py

~~~~python

"""Causal multi-head attention written explicitly for learning."""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length, dropout):
        super().__init__()

        if type(d_model) is not int or d_model <= 0:
            raise ValueError("d_model must be a positive integer")

        if type(n_heads) is not int or n_heads <= 0:
            raise ValueError("n_heads must be a positive integer")

        if type(context_length) is not int or context_length <= 0:
            raise ValueError("context_length must be a positive integer")

        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool):
            raise ValueError("dropout must be a number")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.d_model = d_model
        self.n_heads = n_heads
        self.context_length = context_length
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.ones(
                context_length,
                context_length,
                dtype=torch.bool
            ).tril(),
            persistent=False
        )

    def forward(self, x, return_weights=False):
        if not isinstance(x, torch.Tensor):
            raise TypeError("x must be a torch.Tensor")

        if x.ndim != 3:
            raise ValueError("Expected input shape [B, T, D]")

        b, t, d = x.shape

        if b <= 0 or t <= 0:
            raise ValueError("Batch and sequence dimensions must be positive")

        if d != self.d_model:
            raise ValueError(
                f"Expected embedding dimension {self.d_model}, got {d}"
            )

        if t > self.context_length:
            raise ValueError("Sequence exceeds context_length")

        if not x.is_floating_point():
            raise TypeError("Attention input must have a floating-point dtype")

        if not isinstance(return_weights, bool):
            raise TypeError("return_weights must be a bool")

        # Project input into Query, Key and Value.
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # [B, T, D] -> [B, H, T, head_dim]
        q, k, v = [
            z.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            for z in (q, k, v)
        ]

        # Scaled dot-product attention scores.
        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        # Prevent each position from attending to future positions.
        weights = scores.masked_fill(
            ~self.mask[:t, :t],
            float("-inf")
        ).softmax(dim=-1)

        # Weighted sum of Value vectors.
        y = self.attn_dropout(weights) @ v

        # Concatenate all heads.
        y = (
            y.transpose(1, 2)
            .contiguous()
            .view(b, t, d)
        )

        # Output projection and residual dropout.
        y = self.resid_dropout(self.proj(y))

        return (y, weights) if return_weights else y

~~~~

### src/data.py

~~~~python

"""Prepare Tiny Shakespeare data and create next-character targets."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch

from .tokenizer import CharacterTokenizer
from .utils import save_json


DATA_URL = (
    "https://raw.githubusercontent.com/"
    "karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def _validate_positive_int(value, name):
    """Validate a positive integer parameter."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def prepare_data(
    raw_path="data/raw/input.txt",
    output_dir="data/processed"
):
    """Download/read corpus, split it, fit tokenizer on train, and save IDs."""
    raw_path = Path(raw_path)
    output_dir = Path(output_dir)

    # Download only when the raw file does not exist.
    if not raw_path.is_file():
        raw_path.parent.mkdir(parents=True, exist_ok=True)

        with urlopen(DATA_URL, timeout=60) as response:
            raw = response.read()

        raw_path.write_bytes(raw)

    # Preserve original text: no strip or newline normalization.
    raw = raw_path.read_bytes()
    text = raw.decode("utf-8")

    if not text:
        raise ValueError("Corpus cannot be empty")

    # Sequential 90/10 split.
    split_index = int(0.9 * len(text))
    train_text = text[:split_index]
    validation_text = text[split_index:]

    if not train_text or not validation_text:
        raise ValueError("Corpus too short for 90/10 split")

    # Vocabulary is fitted exclusively on training text.
    tokenizer = CharacterTokenizer.fit(train_text)

    train_ids = torch.tensor(
        tokenizer.encode(train_text),
        dtype=torch.long
    )

    validation_ids = torch.tensor(
        tokenizer.encode(validation_text),
        dtype=torch.long
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "train": train_ids,
            "validation": validation_ids
        },
        output_dir / "ids.pt"
    )

    tokenizer.save(output_dir / "tokenizer.json")

    metadata = {
        "source": DATA_URL,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "split_index": split_index,
        "train_tokens": len(train_ids),
        "validation_tokens": len(validation_ids),
        "vocab_size": tokenizer.vocab_size
    }

    save_json(output_dir / "metadata.json", metadata)

    return metadata


def load_data(directory):
    """Load processed token IDs and their tokenizer."""
    directory = Path(directory)

    ids_path = directory / "ids.pt"
    tokenizer_path = directory / "tokenizer.json"

    if not ids_path.is_file():
        raise FileNotFoundError(ids_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)

    data = torch.load(
        ids_path,
        map_location="cpu",
        weights_only=True
    )

    tokenizer = CharacterTokenizer.load(tokenizer_path)

    if not isinstance(data, dict):
        raise TypeError("Processed data must be a dictionary")

    if "train" not in data or "validation" not in data:
        raise ValueError("Missing train or validation tensor")

    for name in ("train", "validation"):
        ids = data[name]

        if not isinstance(ids, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

        if ids.ndim != 1 or ids.dtype != torch.long:
            raise ValueError(
                f"{name} must be a 1D torch.long tensor"
            )

        if ids.numel() == 0:
            raise ValueError(f"{name} cannot be empty")

        if torch.any(ids < 0) or torch.any(ids >= tokenizer.vocab_size):
            raise ValueError(f"{name} contains invalid token IDs")

    return data, tokenizer


def random_batch(ids, batch_size, context_length, device):
    """Sample random input-target batches for next-token training."""
    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(context_length, "context_length")

    if not isinstance(ids, torch.Tensor):
        raise TypeError("ids must be a torch.Tensor")

    if ids.ndim != 1 or ids.dtype != torch.long:
        raise ValueError("ids must be a 1D torch.long tensor")

    if len(ids) <= context_length:
        raise ValueError(
            "Training split needs at least context_length + 1 tokens"
        )

    # Valid starting positions: 0 through len(ids)-context_length-1.
    starts = torch.randint(
        len(ids) - context_length,
        (batch_size,)
    )

    chunks = torch.stack([
        ids[start:start + context_length + 1]
        for start in starts.tolist()
    ])

    x = chunks[:, :-1].to(device)
    y = chunks[:, 1:].to(device)

    return x, y


def evaluation_chunks(ids, context_length, max_tokens=None):
    """Yield sequential non-overlapping evaluation chunks.

    Every target after the first validation token is evaluated once.
    Context is reset at the beginning of each chunk.
    """
    _validate_positive_int(context_length, "context_length")

    if not isinstance(ids, torch.Tensor):
        raise TypeError("ids must be a torch.Tensor")

    if ids.ndim != 1 or ids.dtype != torch.long:
        raise ValueError("ids must be a 1D torch.long tensor")

    if len(ids) < 2:
        raise ValueError(
            "Evaluation split must contain at least two tokens"
        )

    if max_tokens is not None:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

    # max_tokens counts targets, not input tokens.
    target_count = len(ids) - 1

    if max_tokens is not None:
        target_count = min(target_count, max_tokens)

    # The final target is at index target_count.
    end = target_count + 1

    for start in range(0, target_count, context_length):
        chunk = ids[
            start:min(start + context_length + 1, end)
        ]

        x = chunk[:-1].unsqueeze(0)
        y = chunk[1:].unsqueeze(0)

        yield x, y

~~~~

### src/evaluate.py

~~~~python
"""Token-weighted NLL và perplexity trên fixed chunks (TV5)."""

import math

import torch
from torch.nn import functional as F

from .data import evaluation_chunks


@torch.no_grad()
def evaluate(model, ids, device, max_tokens=None):
    was_training = model.training
    model.eval()

    total_nll = 0.0
    count = 0

    try:
        for x, y in evaluation_chunks(
            ids,
            model.cfg["context_length"],
            max_tokens,
        ):
            logits = model(x.to(device))
            targets = y.to(device)

            batch_nll = F.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                reduction="sum",
            ).item()

            if not math.isfinite(batch_nll):
                raise FloatingPointError(
                    "Non-finite evaluation NLL"
                )

            total_nll += batch_nll
            count += targets.numel()

        if count == 0:
            raise ValueError(
                "Evaluation split must have at least two tokens"
            )

        # Trung bình NLL theo số target token.
        loss = total_nll / count

        if not math.isfinite(loss):
            raise FloatingPointError(
                "Non-finite evaluation loss"
            )

        try:
            ppl = math.exp(loss)
        except OverflowError as exc:
            raise FloatingPointError(
                "Evaluation perplexity overflow"
            ) from exc

        return {
            "loss": loss,
            "ppl": ppl,
            "tokens": count,
        }

    finally:
        # Khôi phục mode ban đầu, kể cả khi đánh giá gặp lỗi.
        model.train(was_training)
~~~~

### src/generate.py

~~~~python
"""Greedy và sampling; không có KV cache trong custom model (TV5)."""
import torch


def filter_logits(logits, top_k=0, top_p=1.0):
    if top_k < 0 or not 0 < top_p <= 1:
        raise ValueError("Require top_k >= 0 and 0 < top_p <= 1")
    logits = logits.clone()
    if top_k:
        threshold = logits.topk(min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if top_p < 1:
        ordered, indices = logits.sort(descending=True, dim=-1)
        remove = ordered.softmax(-1).cumsum(-1) > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        ordered = ordered.masked_fill(remove, float("-inf"))
        logits = torch.empty_like(logits).scatter(-1, indices, ordered)
    return logits


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=100, strategy="sample",
             temperature=1.0, top_k=0, top_p=1.0, seed=42):
    if not prompt or max_new_tokens < 0 or strategy not in ("greedy", "sample"):
        raise ValueError("Nonempty prompt, nonnegative token count and valid strategy required")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    ids = torch.tensor([tokenizer.encode(prompt)], device=device, dtype=torch.long)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            logits = model(ids[:, -model.cfg["context_length"]:])[:, -1, :]
            if strategy == "greedy":
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = filter_logits(logits / temperature, top_k, top_p).softmax(-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            ids = torch.cat((ids, nxt), dim=1)
        return {"prompt": prompt, "text": tokenizer.decode(ids[0].tolist()),
                "generated_ids": ids[0, len(tokenizer.encode(prompt)):].tolist(),
                "strategy": strategy, "temperature": temperature, "top_k": top_k,
                "top_p": top_p, "seed": seed, "max_new_tokens": max_new_tokens}
    finally:
        model.train(was_training)

~~~~

### src/model.py

~~~~python

"""Pre-LN decoder-only Transformer with learned positions and tied head."""

import torch
from torch import nn

from .attention import CausalSelfAttention


def validate_model_config(vocab_size, cfg):
    """Validate model configuration before creating modules."""

    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")

    required = (
        "d_model",
        "n_heads",
        "n_layers",
        "context_length",
        "d_ff",
        "dropout",
    )

    missing = [key for key in required if key not in cfg]

    if missing:
        raise ValueError(f"Missing model configuration: {missing}")

    for key in (
        "d_model",
        "n_heads",
        "n_layers",
        "context_length",
        "d_ff",
    ):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")

    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise ValueError("d_model must be divisible by n_heads")

    dropout = cfg["dropout"]

    if (
        not isinstance(dropout, (int, float))
        or isinstance(dropout, bool)
        or not 0 <= dropout < 1
    ):
        raise ValueError("dropout must be in [0, 1)")


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        d = cfg["d_model"]

        self.ln1 = nn.LayerNorm(d, eps=1e-5)

        self.attn = CausalSelfAttention(
            d,
            cfg["n_heads"],
            cfg["context_length"],
            cfg["dropout"]
        )

        self.ln2 = nn.LayerNorm(d, eps=1e-5)

        self.ffn = nn.Sequential(
            nn.Linear(d, cfg["d_ff"]),
            nn.GELU(approximate="none"),
            nn.Linear(cfg["d_ff"], d),
            nn.Dropout(cfg["dropout"])
        )

    def forward(self, x):
        # Pre-LN Attention + Residual Connection.
        x = x + self.attn(self.ln1(x))

        # Pre-LN FFN + Residual Connection.
        return x + self.ffn(self.ln2(x))


class LanguageModel(nn.Module):
    def __init__(self, vocab_size, cfg):
        super().__init__()

        validate_model_config(vocab_size, cfg)

        self.cfg = dict(cfg)
        self.vocab_size = vocab_size

        d = cfg["d_model"]

        self.token_embedding = nn.Embedding(vocab_size, d)

        self.position_embedding = nn.Embedding(
            cfg["context_length"],
            d
        )

        self.dropout = nn.Dropout(cfg["dropout"])

        self.blocks = nn.ModuleList([
            DecoderBlock(cfg)
            for _ in range(cfg["n_layers"])
        ])

        self.final_norm = nn.LayerNorm(d, eps=1e-5)

        self.apply(self._init_weights)

        self.head = nn.Linear(
            d,
            vocab_size,
            bias=False
        )

        # Share the embedding parameter with the LM head.
        self.head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        if not isinstance(ids, torch.Tensor):
            raise TypeError("ids must be a torch.Tensor")

        if ids.ndim != 2:
            raise ValueError("Expected IDs with shape [B, T]")

        if ids.dtype != torch.long:
            raise TypeError("Token IDs must have dtype torch.long")

        b, t = ids.shape

        if b <= 0 or not 1 <= t <= self.cfg["context_length"]:
            raise ValueError(
                "Expected IDs [B,T] with B > 0 and "
                "1 <= T <= context_length"
            )

        if torch.any(ids < 0) or torch.any(ids >= self.vocab_size):
            raise ValueError("Token IDs are outside vocabulary range")

        positions = torch.arange(t, device=ids.device)

        x = self.dropout(
            self.token_embedding(ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x)

        return self.head(self.final_norm(x))

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def expected_parameter_count(self):
        d = self.cfg["d_model"]
        m = self.cfg["d_ff"]

        block = 4 * d * d + 2 * d * m + 9 * d + m

        return (
            self.vocab_size * d
            + self.cfg["context_length"] * d
            + self.cfg["n_layers"] * block
            + 2 * d
        )

~~~~

### src/pretrained.py

~~~~python

"""GPT-2 pretrained inference riêng biệt với custom character model."""

import math
import torch


def load_pretrained(device="cpu", local_files_only=False):
    """Load pretrained GPT-2 model và tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "openai-community/gpt2"

    tokenizer = AutoTokenizer.from_pretrained(
        name,
        local_files_only=local_files_only
    )

    model = AutoModelForCausalLM.from_pretrained(
        name,
        local_files_only=local_files_only
    ).to(device)

    model.eval()

    return model, tokenizer


@torch.no_grad()
def generate_pretrained(
    model,
    tokenizer,
    prompt,
    seed=42,
    strategy="sample",
    max_new_tokens=100,
    temperature=1.0,
    top_k=0,
    top_p=1.0
):
    """Generate text using pretrained GPT-2."""

    # 1. Validate input
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Prompt must be a non-empty string")

    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")

    if strategy not in ("greedy", "sample"):
        raise ValueError("Unsupported generation strategy")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")

    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")

    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    # 2. Set random seed
    from .utils import set_seed
    set_seed(seed)

    model.eval()

    # 3. Tokenize prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(next(model.parameters()).device)

    # 4. Check context length
    if inputs.input_ids.shape[1] + max_new_tokens > model.config.n_positions:
        raise ValueError("Prompt + generation exceeds GPT-2 position limit")

    # 5. Configure decoding
    kwargs = {
        "do_sample": strategy == "sample",
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id
    }

    if strategy == "sample":
        kwargs.update(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

    # 6. Generate
    ids = model.generate(
        **inputs,
        **kwargs
    )

    # 7. Decode output
    generated_text = tokenizer.decode(
        ids[0],
        skip_special_tokens=True
    )

    return {
        "model": "openai-community/gpt2",
        "prompt": prompt,
        "seed": seed,
        "strategy": strategy,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "text": generated_text
    }

~~~~

### src/tokenizer.py

~~~~python

"""Character tokenizer; vocabulary is built from training text only."""

import json
from numbers import Integral
from pathlib import Path


class CharacterTokenizer:
    """Character-level tokenizer with ID 0 reserved for UNK."""

    def __init__(self, chars):
        try:
            chars = list(chars)
        except TypeError as exc:
            raise TypeError("chars must be an iterable of characters") from exc

        if not chars:
            raise ValueError("Vocabulary cannot be empty")

        if any(not isinstance(c, str) or len(c) != 1 for c in chars):
            raise ValueError("Each vocabulary entry must be one character")

        if len(set(chars)) != len(chars):
            raise ValueError("chars must contain unique characters")

        self.chars = chars
        self.stoi = {c: i + 1 for i, c in enumerate(chars)}
        self.unk_id = 0

    @classmethod
    def fit(cls, text):
        """Build vocabulary from training text only."""
        if not isinstance(text, str):
            raise TypeError("Training text must be a string")

        if not text:
            raise ValueError("Empty training text")

        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        """Vocabulary size, including UNK."""
        return len(self.chars) + 1

    def encode(self, text):
        """Convert characters into token IDs."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        return [
            self.stoi.get(char, self.unk_id)
            for char in text
        ]

    def decode(self, ids):
        """Convert token IDs back into characters."""
        result = []

        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, Integral):
                raise TypeError("Token IDs must be integers")

            token_id = int(token_id)

            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Invalid token ID: {token_id}")

            if token_id == self.unk_id:
                result.append("<UNK>")
            else:
                result.append(self.chars[token_id - 1])

        return "".join(result)

    def to_dict(self):
        """Export tokenizer configuration."""
        return {
            "type": "character",
            "chars": self.chars,
            "unk_id": self.unk_id
        }

    @classmethod
    def from_dict(cls, obj):
        """Restore tokenizer from saved configuration."""
        if not isinstance(obj, dict):
            raise TypeError("Tokenizer configuration must be a dictionary")

        if obj.get("type") != "character":
            raise ValueError("Unsupported tokenizer type")

        if type(obj.get("unk_id")) is not int or obj["unk_id"] != 0:
            raise ValueError("Unsupported UNK ID")

        if "chars" not in obj:
            raise ValueError("Missing tokenizer vocabulary")

        return cls(obj["chars"])

    def save(self, path):
        """Save tokenizer configuration as JSON."""
        from .utils import save_json

        save_json(path, self.to_dict())

    @classmethod
    def load(cls, path):
        """Load tokenizer configuration from JSON."""
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        return cls.from_dict(config)

~~~~

### src/train.py

~~~~python

"""Training loop and reliable checkpoint/resume (TV4)."""

import copy
import csv
import json
import platform
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import load_data, random_batch
from .model import LanguageModel
from .tokenizer import CharacterTokenizer
from .evaluate import evaluate
from .utils import get_device, set_seed, save_json


def make_optimizer(model, cfg):
    """Create AdamW with separate decay and no-decay groups."""
    decay, no_decay = [], []

    for p in model.parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)

    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg["learning_rate"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
    )


def _cpu_state_dict(state_dict):
    """Create an independent CPU copy of a model state."""
    return {
        key: value.detach().cpu().clone()
        for key, value in state_dict.items()
    }


def _atomic_save(payload, path):
    """Write checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def save_checkpoint(
    path,
    model,
    optimizer,
    tokenizer,
    cfg,
    step,
    best,
    data_sha256,
    best_checkpoint=None,
):
    """Save a complete training checkpoint."""

    payload = {
        "model": _cpu_state_dict(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "tokenizer": tokenizer.to_dict(),
        "config": copy.deepcopy(cfg),
        "step": step,
        "best_validation_loss": best,
        "data_sha256": data_sha256,
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
        # Snapshot of the best complete checkpoint so far.
        "best_checkpoint": copy.deepcopy(best_checkpoint),
    }

    _atomic_save(payload, path)
    return payload


def load_checkpoint(path, device="cpu"):
    """Load a trusted checkpoint and restore its model."""
    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    torch.set_num_threads(
        payload["config"].get("training", {}).get("num_threads", 1)
    )

    tokenizer = CharacterTokenizer.from_dict(payload["tokenizer"])

    model = LanguageModel(
        tokenizer.vocab_size,
        payload["config"]["model"],
    ).to(device)

    model.load_state_dict(payload["model"])

    return model, tokenizer, payload


def _validate_best_snapshot(snapshot, cfg, tokenizer, data_sha256, current_step):
    """Validate that a best snapshot belongs to the resumed history."""

    if not isinstance(snapshot, dict):
        raise ValueError("Invalid best checkpoint snapshot")

    if snapshot.get("config") != cfg:
        raise ValueError("Best checkpoint config mismatch")

    if snapshot.get("tokenizer") != tokenizer.to_dict():
        raise ValueError("Best checkpoint tokenizer mismatch")

    if snapshot.get("data_sha256") != data_sha256:
        raise ValueError("Best checkpoint dataset mismatch")

    step = snapshot.get("step")

    if type(step) is not int or not 0 <= step <= current_step:
        raise ValueError("Best checkpoint step is outside resumed history")

    loss = snapshot.get("best_validation_loss")

    if not isinstance(loss, (int, float)) or not torch.isfinite(
        torch.tensor(loss)
    ).item():
        raise ValueError("Invalid best checkpoint validation loss")

    return True


def train(cfg, resume=None, steps=None):
    """Train the language model, optionally resuming from latest.pt."""

    t = cfg["training"]

    torch.set_num_threads(t["num_threads"])
    set_seed(cfg["seed"])

    device = get_device(cfg["device"])

    data, tokenizer = load_data(cfg["data_dir"])

    meta = json.loads(
        (Path(cfg["data_dir"]) / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    model = LanguageModel(
        tokenizer.vocab_size,
        cfg["model"],
    ).to(device)

    optimizer = make_optimizer(model, t)

    start = 0
    best = float("inf")
    best_checkpoint = None

    if resume:
        model, saved_tok, payload = load_checkpoint(resume, device)

        if (
            payload["config"] != cfg
            or saved_tok.to_dict() != tokenizer.to_dict()
            or payload["data_sha256"] != meta["sha256"]
        ):
            raise ValueError(
                "Resume config/tokenizer/dataset mismatch"
            )

        optimizer = make_optimizer(model, t)
        optimizer.load_state_dict(payload["optimizer"])

        start = payload["step"]
        best = payload["best_validation_loss"]

        if type(start) is not int or start < 0:
            raise ValueError("Invalid checkpoint step")

        best_checkpoint = payload.get("best_checkpoint")

        if best_checkpoint is not None:
            _validate_best_snapshot(
                best_checkpoint,
                cfg,
                tokenizer,
                meta["sha256"],
                start,
            )

            # Restore best.pt from the checkpoint's own history.
            _atomic_save(
                best_checkpoint,
                Path(cfg["checkpoint_dir"]) / "best.pt",
            )

        else:
            # Legacy checkpoint recovery:
            # Do not trust a possibly newer best.pt on disk.
            # Re-establish a valid best snapshot from the resumed model.
            recovered = evaluate(
                model,
                data["validation"],
                device,
                t["eval_tokens"],
            )

            best = recovered["loss"]

            best_checkpoint = save_checkpoint(
                Path(cfg["checkpoint_dir"]) / "best.pt",
                model,
                optimizer,
                tokenizer,
                cfg,
                start,
                best,
                meta["sha256"],
            )

        # Restore RNG only after model and optimizer initialization.
        torch.set_rng_state(payload["torch_rng"])

        if payload["cuda_rng"] and device.type == "cuda":
            torch.cuda.set_rng_state_all(payload["cuda_rng"])

    target = t["steps"] if steps is None else steps

    if type(target) is not int or target <= start:
        raise ValueError(
            "Target total steps must be an integer greater than checkpoint step"
        )

    out = Path(cfg["output_dir"])
    checkpoints = Path(cfg["checkpoint_dir"])

    out.mkdir(parents=True, exist_ok=True)

    save_json(
        out / "environment.json",
        {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "device": str(device),
            "platform": platform.platform(),
        },
    )

    from .generate import generate

    sample_path = out / "samples" / "before_train.json"

    if start == 0:
        save_json(
            sample_path,
            generate(
                model,
                tokenizer,
                cfg["generation"]["prompt"],
                strategy="greedy",
                max_new_tokens=cfg["generation"]["max_new_tokens"],
            ),
        )

    metrics_path = out / "metrics" / "training.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    if resume and metrics_path.exists():
        with metrics_path.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows = [
                row
                for row in csv.DictReader(f)
                if int(row["step"]) <= start
            ]

    fields = [
        "step",
        "batch_train_loss",
        "train_eval_loss",
        "validation_loss",
        "validation_ppl",
        "validation_tokens",
    ]

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        writer.writeheader()
        writer.writerows(rows)

        def record(step, batch_loss):
            nonlocal best, best_checkpoint

            tr = evaluate(
                model,
                data["train"],
                device,
                t["eval_tokens"],
            )

            va = evaluate(
                model,
                data["validation"],
                device,
                t["eval_tokens"],
            )

            if not torch.isfinite(torch.tensor(va["loss"])).item():
                raise FloatingPointError(
                    "Non-finite validation loss"
                )

            writer.writerow(
                dict(
                    zip(
                        fields,
                        [
                            step,
                            batch_loss,
                            tr["loss"],
                            va["loss"],
                            va["ppl"],
                            va["tokens"],
                        ],
                    )
                )
            )

            f.flush()

            if va["loss"] < best:
                best = va["loss"]

                best_checkpoint = save_checkpoint(
                    checkpoints / "best.pt",
                    model,
                    optimizer,
                    tokenizer,
                    cfg,
                    step,
                    best,
                    meta["sha256"],
                )

            save_checkpoint(
                checkpoints / "latest.pt",
                model,
                optimizer,
                tokenizer,
                cfg,
                step,
                best,
                meta["sha256"],
                best_checkpoint=best_checkpoint,
            )

            print(
                f"step={step} "
                f"train_eval={tr['loss']:.4f} "
                f"val={va['loss']:.4f} "
                f"ppl={va['ppl']:.2f}",
                flush=True,
            )

        if start == 0:
            record(0, "")

        for step in range(start + 1, target + 1):
            model.train()

            x, y = random_batch(
                data["train"],
                t["batch_size"],
                cfg["model"]["context_length"],
                device,
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)

            loss = F.cross_entropy(
                logits.flatten(0, 1),
                y.flatten(),
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                t["grad_clip"],
                error_if_nonfinite=True,
            )

            optimizer.step()

            if step % t["eval_interval"] == 0 or step == target:
                record(step, loss.item())

    return str(checkpoints / "best.pt")

~~~~

### src/utils.py

~~~~python
"""Tiện ích chung của TV6."""
import json
import random
from pathlib import Path
import torch


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name="cpu"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    m, t = cfg["model"], cfg["training"]
    for key in ("d_model", "n_heads", "n_layers", "context_length", "d_ff"):
        if type(m[key]) is not int or m[key] <= 0:
            raise ValueError(f"model.{key} must be a positive integer")
    if m["d_model"] % m["n_heads"] or not 0 <= m["dropout"] < 1:
        raise ValueError("Invalid heads or dropout")
    for key in ("batch_size", "steps", "eval_interval", "eval_tokens", "num_threads"):
        if type(t[key]) is not int or t[key] <= 0:
            raise ValueError(f"training.{key} must be positive")
    if t["learning_rate"] <= 0 or t["weight_decay"] < 0 or t["grad_clip"] <= 0:
        raise ValueError("Invalid optimizer settings")
    if not 0 < t["betas"][0] < 1 or not 0 < t["betas"][1] < 1 or t["eps"] <= 0:
        raise ValueError("Invalid AdamW betas/epsilon")
    return cfg

~~~~

### src/visualize.py

~~~~python
"""Hình phục vụ slide; không tự tạo số liệu (TV5)."""
import csv
from pathlib import Path


def plot_loss(csv_path, output):
    import matplotlib.pyplot as plt
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots()
    steps = [int(r["step"]) for r in rows]
    for key, label in [("train_eval_loss", "Train (eval mode)"), ("validation_loss", "Validation")]:
        ax.plot(steps, [float(r[key]) for r in rows], label=label)
    ax.set(xlabel="Training step", ylabel="Mean token NLL")
    ax.legend()
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_attention(weights, labels, output):
    import matplotlib.pyplot as plt
    a = weights.detach().cpu().numpy()
    fig, ax = plt.subplots()
    image = ax.imshow(a, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels=labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set(xlabel="Key position", ylabel="Query position")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)

~~~~

### scripts/__init__.py

~~~~python
"""Run entry points from repository root using python -m scripts.NAME."""

~~~~

### scripts/evaluate.py

~~~~python
import argparse
import json
from pathlib import Path
from src.train import load_checkpoint
from src.data import load_data
from src.evaluate import evaluate
from src.utils import save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--output", default="outputs/metrics/validation.json")
    a = p.parse_args()
    model, tok, payload = load_checkpoint(a.checkpoint)
    data, data_tok = load_data(payload["config"]["data_dir"])
    metadata = json.loads((Path(payload["config"]["data_dir"]) / "metadata.json").read_text())
    if metadata["sha256"] != payload["data_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    if tok.to_dict() != data_tok.to_dict():
        raise ValueError("Tokenizer mismatch")
    result = evaluate(model, data["validation"], "cpu")
    result.update(checkpoint=a.checkpoint, split="validation", policy="nonoverlapping targets; full tail; first token excluded")
    save_json(a.output, result)
    print(result)

~~~~

### scripts/generate.py

~~~~python
import argparse
from src.train import load_checkpoint
from src.generate import generate
from src.utils import save_json

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--strategy", choices=["greedy", "sample"], default="sample")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--output", default="outputs/samples/custom.json")
    a = p.parse_args()
    model, tok, _ = load_checkpoint(a.checkpoint)
    result = generate(model, tok, a.prompt, a.max_new_tokens, a.strategy, a.temperature, a.top_k, a.top_p, a.seed)
    result["checkpoint"] = a.checkpoint
    save_json(a.output, result)
    print(result["text"])

~~~~

### scripts/prepare_data.py

~~~~python
import argparse
from src.data import prepare_data

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw/input.txt")
    p.add_argument("--output", default="data/processed")
    args = p.parse_args()
    print(prepare_data(args.raw, args.output))

~~~~

### scripts/run_experiments.py

~~~~python
"""Q1 thu từ training metrics; Q2 decoding; Q3 bật rõ bằng --with-pretrained."""
import argparse
from pathlib import Path
from src.train import load_checkpoint
from src.generate import generate
from src.visualize import plot_loss
from src.utils import save_json


def run(checkpoint, with_pretrained=False, local_files_only=False):
    model, tok, payload = load_checkpoint(checkpoint)
    cfg = payload["config"]
    out = Path(cfg["output_dir"])
    prompt = cfg["generation"]["prompt"]
    n = cfg["generation"]["max_new_tokens"]
    # Mỗi series chỉ thay một yếu tố so với sampling không lọc, temperature=1.
    settings = [("greedy", {"strategy": "greedy"}),
                ("sample_base", {}),
                ("temperature_0.7", {"temperature": 0.7}),
                ("temperature_1.3", {"temperature": 1.3}),
                ("top_k_10", {"top_k": 10}),
                ("top_p_0.9", {"top_p": 0.9})]
    samples = []
    for seed in cfg["experiments"]["seeds"]:
        for name, options in settings:
            result = generate(model, tok, prompt, max_new_tokens=n, seed=seed, **options)
            result.update(setting=name, checkpoint=str(checkpoint))
            samples.append(result)
    save_json(out / "samples" / "q2_custom.json", samples)
    metrics = out / "metrics" / "training.csv"
    if metrics.exists():
        plot_loss(metrics, out / "figures" / "loss.png")
    if with_pretrained:
        from src.pretrained import load_pretrained, generate_pretrained
        pretrained, tokenizer = load_pretrained(local_files_only=local_files_only)
        paired = []
        for seed in cfg["experiments"]["seeds"]:
            paired.append({"custom": generate(model, tok, prompt, max_new_tokens=n, seed=seed),
                           "gpt2": generate_pretrained(pretrained, tokenizer, prompt, seed=seed, max_new_tokens=n)})
        save_json(out / "samples" / "q3_comparison.json", paired)
    print("Saved Q2 samples; Q3 run:", with_pretrained)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--with-pretrained", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    a = p.parse_args()
    run(a.checkpoint, a.with_pretrained, a.local_files_only)

~~~~

### scripts/run_q3_extended.py

~~~~python

"""Q3 Extended: GPT-2 prompt and decoding comparison."""

from pathlib import Path

from src.pretrained import load_pretrained, generate_pretrained
from src.utils import save_json


def run_q3_extended():
    device = "cpu"

    prompt = (
        "JULIET:\n"
        "What light through yonder window breaks?"
    )

    seeds = [42, 43, 44]

    experiments = [
        {
            "name": "greedy",
            "strategy": "greedy",
            "temperature": 1.0
        },
        {
            "name": "temperature_0.7",
            "strategy": "sample",
            "temperature": 0.7
        },
        {
            "name": "temperature_1.0",
            "strategy": "sample",
            "temperature": 1.0
        }
    ]

    print("Loading pretrained GPT-2...")
    model, tokenizer = load_pretrained(device=device)

    results = []

    for experiment in experiments:
        for seed in seeds:
            result = generate_pretrained(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                seed=seed,
                strategy=experiment["strategy"],
                max_new_tokens=100,
                temperature=experiment["temperature"],
                top_k=0,
                top_p=1.0
            )

            result["experiment"] = experiment["name"]
            results.append(result)

            print(
                f"\nExperiment: {experiment['name']}"
                f"\nSeed: {seed}"
                f"\n{result['text']}"
                "\n" + "=" * 60
            )

    output_path = Path("outputs/samples/q3_extended.json")

    save_json(output_path, results)

    print(f"\nQ3 EXTENDED COMPLETED: {output_path}")
    print(f"Total samples: {len(results)}")


if __name__ == "__main__":
    run_q3_extended()

~~~~

### scripts/train.py

~~~~python
import argparse
from src.train import train
from src.utils import load_config

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--resume")
    p.add_argument("--steps", type=int, help="Target total optimizer steps, not additional steps")
    a = p.parse_args()
    print(train(load_config(a.config), a.resume, a.steps))

~~~~

### tests/test_attention.py

~~~~python

import pytest
import torch

from src.attention import CausalSelfAttention


@pytest.mark.parametrize(
    "d_model,n_heads,context_length,dropout",
    [
        (0, 4, 16, 0.1),
        (128, 0, 16, 0.1),
        (128, 4, 0, 0.1),
        (127, 4, 16, 0.1),
        (128, 4, 16, 1.0),
        (128, 4, 16, -0.1),
    ],
)
def test_attention_rejects_invalid_config(
    d_model, n_heads, context_length, dropout
):
    with pytest.raises(ValueError):
        CausalSelfAttention(
            d_model, n_heads, context_length, dropout
        )


def test_attention_rejects_invalid_input():
    model = CausalSelfAttention(128, 4, 16, 0.1)

    with pytest.raises(ValueError):
        model(torch.randn(2, 16))

    with pytest.raises(ValueError):
        model(torch.randn(2, 17, 128))

    with pytest.raises(ValueError):
        model(torch.randn(2, 16, 64))

    with pytest.raises(TypeError):
        model(torch.ones(2, 16, 128, dtype=torch.long))

def test_attention_weights_are_causal():
    torch.manual_seed(42)
    model = CausalSelfAttention(32, 4, 16, 0.0).eval()
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        y, weights = model(x, return_weights=True)

    assert y.shape == (2, 8, 32)
    assert weights.shape == (2, 4, 8, 8)
    assert torch.isfinite(y).all()
    assert torch.count_nonzero(weights.triu(diagonal=1)).item() == 0

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1)),
    )


def test_attention_matches_pytorch_reference():
    torch.manual_seed(42)
    model = CausalSelfAttention(32, 4, 16, 0.0).eval()
    x = torch.randn(2, 8, 32)

    with torch.no_grad():
        actual = model(x)

        q, k, v = model.qkv(x).chunk(3, dim=-1)
        q, k, v = [
            z.reshape(2, 8, 4, 8).transpose(1, 2)
            for z in (q, k, v)
        ]

        reference = torch.nn.functional.scaled_dot_product_attention(
            q, k, v,
            dropout_p=0.0,
            is_causal=True,
        )
        reference = reference.transpose(1, 2).contiguous().view(2, 8, 32)
        reference = model.proj(reference)

    torch.testing.assert_close(
        actual, reference, rtol=1e-4, atol=1e-6
    )
~~~~

### tests/test_data.py

~~~~python

import pytest
import torch

from src.tokenizer import CharacterTokenizer
from src.data import (
    prepare_data,
    load_data,
    random_batch,
    evaluation_chunks,
)


def test_tokenizer_roundtrip_unknown_and_save(tmp_path):
    tok = CharacterTokenizer.fit("Ab\n!")

    assert tok.decode(tok.encode("Ab\n!")) == "Ab\n!"
    assert tok.encode("z") == [0]

    path = tmp_path / "tokenizer.json"
    tok.save(path)

    loaded = CharacterTokenizer.load(path)

    assert loaded.to_dict() == tok.to_dict()


def test_tokenizer_rejects_invalid_ids():
    tok = CharacterTokenizer.fit("abc")

    with pytest.raises(ValueError):
        tok.decode([-1])

    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])

    with pytest.raises(TypeError):
        tok.decode([1.5])

    with pytest.raises(TypeError):
        tok.encode(123)


def test_split_and_vocabulary_no_leakage(tmp_path):
    raw = tmp_path / "input.txt"
    text = "a" * 90 + "Z" * 10
    raw.write_bytes(text.encode("utf-8"))

    output = tmp_path / "processed"
    metadata = prepare_data(raw, output)

    data, tok = load_data(output)

    assert metadata["split_index"] == 90
    assert metadata["train_tokens"] == 90
    assert metadata["validation_tokens"] == 10

    assert len(data["train"]) == 90
    assert len(data["validation"]) == 10

    # Z only occurs in validation, so it must not enter vocabulary.
    assert "Z" not in tok.stoi
    assert (data["validation"] == tok.unk_id).all()

    assert metadata["vocab_size"] == tok.vocab_size


def test_raw_text_is_preserved(tmp_path):
    raw = tmp_path / "input.txt"

    text = "Ab\n!cd\r\nEF\n"
    raw.write_bytes(text.encode("utf-8"))

    output = tmp_path / "processed"
    prepare_data(raw, output)

    data, tok = load_data(output)

    split = int(0.9 * len(text))

    train_text = text[:split]
    validation_text = text[split:]

    assert tok.decode(data["train"].tolist()) == train_text

    # Known validation characters must be preserved.
    known_chars = "".join(
        c for c in validation_text if c in tok.stoi
    )

    decoded = tok.decode(data["validation"].tolist())
    assert decoded == "".join(
        c if c in tok.stoi else "<UNK>"
        for c in validation_text
    )


def test_random_batch_shape_and_shifting():
    ids = torch.arange(20, dtype=torch.long)

    x, y = random_batch(
        ids,
        batch_size=4,
        context_length=5,
        device="cpu"
    )

    assert x.shape == (4, 5)
    assert y.shape == (4, 5)

    # Every target is exactly the next token after its input.
    assert torch.equal(y, x + 1)


def test_random_batch_invalid_arguments():
    ids = torch.arange(10, dtype=torch.long)

    with pytest.raises(ValueError):
        random_batch(ids, 0, 4, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids, 2, 0, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids[:4], 2, 4, "cpu")

    with pytest.raises(ValueError):
        random_batch(ids.float(), 2, 4, "cpu")


def test_fixed_evaluation_chunks_no_missing_or_duplicate_targets():
    ids = torch.arange(9, dtype=torch.long)

    chunks = list(evaluation_chunks(ids, context_length=4))

    assert len(chunks) == 2

    # First chunk: targets 1, 2, 3, 4.
    assert torch.equal(
        chunks[0][0],
        torch.tensor([[0, 1, 2, 3]])
    )

    assert torch.equal(
        chunks[0][1],
        torch.tensor([[1, 2, 3, 4]])
    )

    # Second chunk: targets 5, 6, 7, 8.
    assert torch.equal(
        chunks[1][0],
        torch.tensor([[4, 5, 6, 7]])
    )

    assert torch.equal(
        chunks[1][1],
        torch.tensor([[5, 6, 7, 8]])
    )

    # Every target is evaluated exactly once.
    evaluated_targets = torch.cat(
        [y.flatten() for _, y in chunks]
    )

    assert torch.equal(evaluated_targets, ids[1:])


def test_fixed_evaluation_chunks_keep_final_partial_chunk():
    ids = torch.arange(12, dtype=torch.long)

    chunks = list(evaluation_chunks(ids, context_length=4))

    assert [y.shape[1] for _, y in chunks] == [4, 4, 3]

    evaluated_targets = torch.cat(
        [y.flatten() for _, y in chunks]
    )

    assert torch.equal(evaluated_targets, ids[1:])


def test_evaluation_max_tokens_counts_targets():
    ids = torch.arange(12, dtype=torch.long)

    chunks = list(
        evaluation_chunks(
            ids,
            context_length=4,
            max_tokens=5
        )
    )

    targets = torch.cat([y.flatten() for _, y in chunks])

    assert torch.equal(targets, torch.arange(1, 6))
    assert targets.numel() == 5


def test_evaluation_invalid_arguments():
    ids = torch.arange(10, dtype=torch.long)

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids, 0))

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids[:1], 4))

    with pytest.raises(ValueError):
        list(evaluation_chunks(ids, 4, max_tokens=0))


def test_load_data_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path)


def test_prepare_data_rejects_empty_corpus(tmp_path):
    raw = tmp_path / "empty.txt"
    raw.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        prepare_data(raw, tmp_path / "processed")

~~~~

### tests/test_model.py

~~~~python

import pytest
import torch

from src.model import LanguageModel


MODEL_CFG = {
    "n_layers": 2,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "context_length": 128,
    "dropout": 0.1,
}


def test_model_rejects_invalid_vocab_size():
    with pytest.raises(ValueError):
        LanguageModel(0, MODEL_CFG)


def test_model_rejects_invalid_config():
    invalid_cfg = dict(MODEL_CFG)
    invalid_cfg["n_heads"] = 0

    with pytest.raises(ValueError):
        LanguageModel(66, invalid_cfg)


def test_model_rejects_invalid_token_ids():
    model = LanguageModel(66, MODEL_CFG)

    with pytest.raises(TypeError):
        model(torch.ones(2, 8, dtype=torch.float32))

    with pytest.raises(ValueError):
        model(torch.full((2, 8), -1, dtype=torch.long))

    with pytest.raises(ValueError):
        model(torch.full((2, 8), 66, dtype=torch.long))

    with pytest.raises(ValueError):
        model(torch.zeros(2, 129, dtype=torch.long))


def test_model_weight_tying():
    model = LanguageModel(66, MODEL_CFG)

    assert (
        model.token_embedding.weight
        is model.head.weight
    )


def test_model_output_shape_and_parameter_count():
    model = LanguageModel(66, MODEL_CFG)

    ids = torch.randint(0, 66, (8, 32))

    logits = model(ids)

    assert logits.shape == (8, 32, 66)

    assert (
        model.parameter_count()
        == model.expected_parameter_count()
    )


def test_future_tokens_do_not_change_past_logits():
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG).eval()

    ids = torch.randint(0, 66, (2, 16))
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % 66

    with torch.no_grad():
        original_logits = model(ids)
        changed_logits = model(changed)

    torch.testing.assert_close(
        original_logits[:, :8],
        changed_logits[:, :8],
        rtol=1e-5,
        atol=1e-6,
    )


def test_model_backward_reaches_all_parameters():
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG)
    ids = torch.randint(0, 66, (2, 17))

    # Dùng token kế tiếp làm target.
    logits = model(ids[:, :-1])
    targets = ids[:, 1:]

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 66),
        targets.reshape(-1),
    )

    assert torch.isfinite(loss).item()
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all().item(), (
            f"Non-finite gradient: {name}"
        )


def test_model_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(42)
    model = LanguageModel(66, MODEL_CFG).eval()
    ids = torch.randint(0, 66, (2, 16))

    with torch.no_grad():
        expected = model(ids)

    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)

    restored = LanguageModel(66, MODEL_CFG)
    restored.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)
    )
    restored.eval()

    assert restored.head.weight is restored.token_embedding.weight

    with torch.no_grad():
        actual = restored(ids)

    torch.testing.assert_close(actual, expected)
~~~~

### tests/test_train.py

~~~~python

"""Tests for training, optimizer, checkpoint and resume."""

import copy
import json

import pytest
import torch

from src.data import prepare_data
from src.model import LanguageModel
from src.tokenizer import CharacterTokenizer
from src.train import (
    make_optimizer,
    save_checkpoint,
    load_checkpoint,
    train,
)


def make_model_config():
    """Small model configuration for fast CPU tests."""
    return {
        "n_layers": 1,
        "d_model": 8,
        "n_heads": 2,
        "d_ff": 16,
        "context_length": 4,
        "dropout": 0.1,
    }


def make_training_config(tmp_path, name, data_dir):
    """Create an isolated training configuration."""
    return {
        "seed": 42,
        "device": "cpu",
        "data_dir": str(data_dir),
        "output_dir": str(tmp_path / name / "outputs"),
        "checkpoint_dir": str(tmp_path / name / "checkpoints"),
        "model": make_model_config(),
        "training": {
            "batch_size": 2,
            "steps": 4,
            "eval_interval": 2,
            "eval_tokens": 24,
            "num_threads": 1,
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
        },
        "generation": {
            "prompt": "ab",
            "max_new_tokens": 2,
        },
    }


def assert_nested_equal(actual, expected):
    """Compare nested dictionaries, lists and tensors."""
    if isinstance(actual, torch.Tensor):
        assert isinstance(expected, torch.Tensor)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=0,
        )
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_nested_equal(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            assert_nested_equal(a, b)
    else:
        assert actual == expected


@pytest.fixture
def tiny_dataset(tmp_path):
    """Create a deterministic local dataset."""
    raw_path = tmp_path / "input.txt"
    text = "abcdefghij" * 30
    raw_path.write_text(text, encoding="utf-8")

    data_dir = tmp_path / "processed"
    prepare_data(raw_path, data_dir)

    return data_dir


def test_optimizer_has_no_duplicate_parameters():
    """Tied embedding/head weights must appear only once."""
    model = LanguageModel(10, make_model_config())
    optimizer = make_optimizer(
        model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    parameter_ids = []

    for group in optimizer.param_groups:
        parameter_ids.extend(
            id(parameter)
            for parameter in group["params"]
        )

    assert len(parameter_ids) == len(set(parameter_ids))

    model_parameter_ids = {
        id(parameter)
        for parameter in model.parameters()
    }

    assert set(parameter_ids) == model_parameter_ids


def test_checkpoint_roundtrip_restores_training_state(tmp_path):
    """Save and restore model, optimizer, tokenizer and RNG."""
    torch.manual_seed(42)

    cfg = {
        "model": make_model_config(),
        "training": {"num_threads": 1},
    }

    tokenizer = CharacterTokenizer.fit("abcdefghij")
    model = LanguageModel(tokenizer.vocab_size, cfg["model"])

    optimizer = make_optimizer(
        model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    # Create optimizer state through one update.
    ids = torch.randint(0, tokenizer.vocab_size, (2, 4))
    logits = model(ids)

    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, tokenizer.vocab_size),
        ids.reshape(-1),
    )

    loss.backward()
    optimizer.step()

    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())

    torch.manual_seed(123)
    expected_rng = torch.get_rng_state().clone()

    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path,
        model,
        optimizer,
        tokenizer,
        cfg,
        step=5,
        best=1.25,
        data_sha256="test_dataset_hash",
    )

    # Change RNG and create a new model through checkpoint loading.
    torch.manual_seed(999)

    restored_model, restored_tokenizer, payload = load_checkpoint(
        path,
        device="cpu",
    )

    assert_nested_equal(
        restored_model.state_dict(),
        expected_model,
    )

    assert restored_tokenizer.to_dict() == tokenizer.to_dict()

    assert payload["step"] == 5
    assert payload["best_validation_loss"] == 1.25
    assert payload["data_sha256"] == "test_dataset_hash"

    restored_optimizer = make_optimizer(
        restored_model,
        {
            "learning_rate": 0.0003,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
    )

    restored_optimizer.load_state_dict(payload["optimizer"])

    assert_nested_equal(
        restored_optimizer.state_dict(),
        expected_optimizer,
    )

    torch.testing.assert_close(
      payload["torch_rng"],
      expected_rng,
      rtol=0,
      atol=0,
    )


def test_continuous_training_matches_resumed_training(
    tmp_path,
    tiny_dataset,
):
    """Continuous 4 steps must match 2 steps + resume 2 steps."""
    continuous_cfg = make_training_config(
        tmp_path,
        "continuous",
        tiny_dataset,
    )

    resumed_cfg = make_training_config(
        tmp_path,
        "resumed",
        tiny_dataset,
    )

    # Scenario A: train continuously for 4 steps.
    train(
        continuous_cfg,
        steps=4,
    )

    # Scenario B: train for 2 steps.
    train(
        resumed_cfg,
        steps=2,
    )

    checkpoint_path = (
        tmp_path
        / "resumed"
        / "checkpoints"
        / "latest.pt"
    )

    assert checkpoint_path.is_file()

    # Resume from step 2 and continue to total step 4.
    train(
        resumed_cfg,
        resume=str(checkpoint_path),
        steps=4,
    )

    continuous_checkpoint = load_checkpoint(
        tmp_path / "continuous" / "checkpoints" / "latest.pt"
    )

    resumed_checkpoint = load_checkpoint(
        tmp_path / "resumed" / "checkpoints" / "latest.pt"
    )

    continuous_model, _, continuous_payload = continuous_checkpoint
    resumed_model, _, resumed_payload = resumed_checkpoint

    assert continuous_payload["step"] == 4
    assert resumed_payload["step"] == 4

    # Compare final model parameters.
    assert_nested_equal(
        continuous_model.state_dict(),
        resumed_model.state_dict(),
    )

    # Compare optimizer states.
    assert_nested_equal(
        continuous_payload["optimizer"],
        resumed_payload["optimizer"],
    )

    # Compare final random generator states.
    assert_nested_equal(
        continuous_payload["torch_rng"],
        resumed_payload["torch_rng"],
    )


def test_resume_rejects_mismatched_config(tmp_path, tiny_dataset):
    """Resume must reject a different training configuration."""
    cfg = make_training_config(
        tmp_path,
        "mismatch",
        tiny_dataset,
    )

    train(cfg, steps=2)

    checkpoint_path = (
        tmp_path
        / "mismatch"
        / "checkpoints"
        / "latest.pt"
    )

    changed_cfg = copy.deepcopy(cfg)
    changed_cfg["training"]["learning_rate"] = 0.001

    with pytest.raises(ValueError, match="mismatch"):
        train(
            changed_cfg,
            resume=str(checkpoint_path),
            steps=4,
        )

def test_resume_restores_best_checkpoint_from_its_own_history(
    tmp_path,
    tiny_dataset,
):
    """A future best.pt must not survive a rollback to an older latest.pt."""

    cfg = make_training_config(
        tmp_path,
        "best_history",
        tiny_dataset,
    )

    latest_path = (
        tmp_path
        / "best_history"
        / "checkpoints"
        / "latest.pt"
    )

    best_path = (
        tmp_path
        / "best_history"
        / "checkpoints"
        / "best.pt"
    )

    # Save the legitimate history at step 2.
    train(cfg, steps=2)
    historical_latest = latest_path.read_bytes()

    historical_payload = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert historical_payload["step"] == 2
    assert historical_payload["best_checkpoint"] is not None

    historical_best_step = (
        historical_payload["best_checkpoint"]["step"]
    )

    # Create a newer checkpoint on disk.
    train(cfg, steps=4)

    future_payload = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert future_payload["step"] == 4

    # Simulate a stale best.pt from a future run.
    torch.save(future_payload, best_path)

    # Roll back latest.pt to the historical step 2.
    latest_path.write_bytes(historical_latest)

    # Resume from step 2 and continue to step 3.
    train(
        cfg,
        resume=str(latest_path),
        steps=3,
    )

    restored_best = torch.load(
        best_path,
        map_location="cpu",
        weights_only=True,
    )

    restored_latest = torch.load(
        latest_path,
        map_location="cpu",
        weights_only=True,
    )

    assert restored_latest["step"] == 3

    # The best checkpoint must belong to the resumed history.
    assert restored_best["step"] <= 3

    # best.pt and latest.pt must agree on the best snapshot.
    assert (
        restored_best["step"]
        == restored_latest["best_checkpoint"]["step"]
    )

    assert (
        restored_best["best_validation_loss"]
        == restored_latest["best_checkpoint"]["best_validation_loss"]
    )

    assert historical_best_step <= 2

~~~~

## 8.B. Cấu hình, số liệu và toàn bộ output đã lưu

### configs/baseline.json

~~~~json
{
  "seed": 42,
  "device": "cpu",
  "data_dir": "data/processed",
  "output_dir": "outputs",
  "checkpoint_dir": "checkpoints",
  "model": {
    "n_layers": 2,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "context_length": 128,
    "dropout": 0.1
  },
  "training": {
    "batch_size": 8,
    "steps": 1000,
    "eval_interval": 100,
    "eval_tokens": 4096,
    "num_threads": 1,
    "learning_rate": 0.0003,
    "betas": [
      0.9,
      0.999
    ],
    "eps": 1e-08,
    "weight_decay": 0.01,
    "grad_clip": 1.0
  },
  "generation": {
    "prompt": "ROMEO:\n",
    "max_new_tokens": 100
  },
  "experiments": {
    "seeds": [
      42,
      43,
      44
    ]
  }
}

~~~~

### data/processed/metadata.json

~~~~json
{
  "source": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
  "sha256": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
  "split_index": 1003854,
  "train_tokens": 1003854,
  "validation_tokens": 111540,
  "vocab_size": 66
}
~~~~

### data/processed/tokenizer.json

~~~~json
{
  "type": "character",
  "chars": [
    "\n",
    " ",
    "!",
    "$",
    "&",
    "'",
    ",",
    "-",
    ".",
    "3",
    ":",
    ";",
    "?",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z"
  ],
  "unk_id": 0
}
~~~~

### outputs/environment.json

~~~~json
{
  "python": "3.13.7",
  "torch": "2.15.0+cpu",
  "device": "cpu",
  "platform": "Windows-11-10.0.26200-SP0"
}
~~~~

### outputs/metrics/training.csv

~~~~csv
step,batch_train_loss,train_eval_loss,validation_loss,validation_ppl,validation_tokens
0,,4.1820682138204575,4.190625086426735,66.06407381222537,4096
100,2.709791660308838,2.6711527705192566,2.6772791668772697,14.545463628247393,4096
200,2.5861330032348633,2.591632381081581,2.5721932351589203,13.094512314605556,4096
300,2.5477242469787598,2.5408350005745888,2.5144418999552727,12.359708899790018,4096
400,2.492013931274414,2.510121338069439,2.5007276982069016,12.191362366084261,4096
500,2.467013359069824,2.491099461913109,2.498259961605072,12.161314385446781,4096
600,2.527130126953125,2.473204456269741,2.4675425961613655,11.793429993043262,4096
700,2.434329032897949,2.4512953087687492,2.4477175772190094,11.561927374204076,4096
800,2.3665833473205566,2.459249824285507,2.4516071006655693,11.606985332000592,4096
900,2.45918869972229,2.44015983492136,2.422787196934223,11.277247461640385,4096
1000,2.403731107711792,2.424880377948284,2.4239023476839066,11.289830307182458,4096

~~~~

### outputs/samples/after_train.json

~~~~json
{
  "prompt": "ROMEO:\n",
  "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t",
  "generated_ids": [
    14,
    53,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59,
    47,
    44,
    2,
    59
  ],
  "strategy": "greedy",
  "temperature": 1.0,
  "top_k": 0,
  "top_p": 1.0,
  "seed": 42,
  "max_new_tokens": 200,
  "checkpoint": "checkpoints/best.pt"
}
~~~~

### outputs/samples/before_train.json

~~~~json
{
  "prompt": "ROMEO:\n",
  "text": "ROMEO:\n\n\n\n\n\n\n\nrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrIIIIIIIIIIIIIIIIIIZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ",
  "generated_ids": [
    1,
    1,
    1,
    1,
    1,
    1,
    1,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    57,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    22,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39,
    39
  ],
  "strategy": "greedy",
  "temperature": 1.0,
  "top_k": 0,
  "top_p": 1.0,
  "seed": 42,
  "max_new_tokens": 100
}
~~~~

### outputs/samples/q2_custom.json

~~~~json
[
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheacgind, brstain thy h? lay, w,\nFo hat, hesthemalfd uthy I ondswhas ve fortr arndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      46,
      48,
      53,
      43,
      7,
      2,
      41,
      57,
      58,
      59,
      40,
      48,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      7,
      2,
      47,
      44,
      58,
      59,
      47,
      44,
      52,
      40,
      51,
      45,
      43,
      2,
      60,
      59,
      47,
      64,
      2,
      22,
      2,
      54,
      53,
      43,
      58,
      62,
      47,
      40,
      58,
      2,
      61,
      44,
      2,
      45,
      54,
      57,
      59,
      57,
      2,
      40,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknd ing s cheacon paker thand hy h? lay, winke hathe thir,\n\n\nWhouthe I me shal we he llllll tof",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      2,
      48,
      53,
      46,
      2,
      58,
      2,
      42,
      47,
      44,
      40,
      42,
      54,
      53,
      2,
      55,
      40,
      50,
      44,
      57,
      2,
      59,
      47,
      40,
      53,
      43,
      2,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      48,
      53,
      50,
      44,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      59,
      47,
      48,
      57,
      7,
      1,
      1,
      1,
      36,
      47,
      54,
      60,
      59,
      47,
      44,
      2,
      22,
      2,
      52,
      44,
      2,
      58,
      47,
      40,
      51,
      2,
      62,
      44,
      2,
      47,
      44,
      2,
      51,
      51,
      51,
      51,
      51,
      51,
      2,
      59,
      54,
      45
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheacgiy ak; mbaan thy h? lay, w,\nFl hat, heetrte lfdoutjuin Gensk ls ve fortrourndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      46,
      48,
      64,
      2,
      40,
      50,
      12,
      2,
      52,
      41,
      40,
      40,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      13,
      2,
      51,
      40,
      64,
      7,
      2,
      62,
      7,
      1,
      19,
      51,
      2,
      47,
      40,
      59,
      7,
      2,
      47,
      44,
      44,
      59,
      57,
      59,
      44,
      2,
      51,
      45,
      43,
      54,
      60,
      59,
      49,
      60,
      48,
      53,
      2,
      20,
      44,
      53,
      58,
      50,
      2,
      51,
      58,
      2,
      61,
      44,
      2,
      45,
      54,
      57,
      59,
      57,
      54,
      60,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn mand nory sacheace ind brstain thy hy ind, w,\nFo hathe thirte and tor in ondsith we o hatrour tof",
    "generated_ids": [
      14,
      53,
      2,
      52,
      40,
      53,
      43,
      2,
      53,
      54,
      57,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      44,
      2,
      48,
      53,
      43,
      2,
      41,
      57,
      58,
      59,
      40,
      48,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      64,
      2,
      48,
      53,
      43,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      59,
      47,
      48,
      57,
      59,
      44,
      2,
      40,
      53,
      43,
      2,
      59,
      54,
      57,
      2,
      48,
      53,
      2,
      54,
      53,
      43,
      58,
      48,
      59,
      47,
      2,
      62,
      44,
      2,
      54,
      2,
      47,
      40,
      59,
      57,
      54,
      60,
      57,
      2,
      59,
      54,
      45
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nLI maknde by sacheaco yonourst an thy hy ind, w,\nFo hathe ndirte lffouthy l ondsith w, o hatr arndal",
    "generated_ids": [
      25,
      22,
      2,
      52,
      40,
      50,
      53,
      43,
      44,
      2,
      41,
      64,
      2,
      58,
      40,
      42,
      47,
      44,
      40,
      42,
      54,
      2,
      64,
      54,
      53,
      54,
      60,
      57,
      58,
      59,
      2,
      40,
      53,
      2,
      59,
      47,
      64,
      2,
      47,
      64,
      2,
      48,
      53,
      43,
      7,
      2,
      62,
      7,
      1,
      19,
      54,
      2,
      47,
      40,
      59,
      47,
      44,
      2,
      53,
      43,
      48,
      57,
      59,
      44,
      2,
      51,
      45,
      45,
      54,
      60,
      59,
      47,
      64,
      2,
      51,
      2,
      54,
      53,
      43,
      58,
      48,
      59,
      47,
      2,
      62,
      7,
      2,
      54,
      2,
      47,
      40,
      59,
      57,
      2,
      40,
      57,
      53,
      43,
      40,
      51
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 42,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot le oou inu outhat s matherpld lFith f?\nI't mend critoise podotl ble s h pulindounoul;\nEthas",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      60,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      55,
      51,
      43,
      2,
      51,
      19,
      48,
      59,
      47,
      2,
      45,
      13,
      1,
      22,
      6,
      59,
      2,
      52,
      44,
      53,
      43,
      2,
      42,
      57,
      48,
      59,
      54,
      48,
      58,
      44,
      2,
      55,
      54,
      43,
      54,
      59,
      51,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      60,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      54,
      60,
      51,
      12,
      1,
      18,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nSe fo or le oou inu ore athe mathers hillll ther te men ct itore.\nCoroto ble s h pelondound yorsthas",
    "generated_ids": [
      32,
      44,
      2,
      45,
      54,
      2,
      54,
      57,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      60,
      2,
      54,
      57,
      44,
      2,
      40,
      59,
      47,
      44,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      51,
      51,
      2,
      59,
      47,
      44,
      57,
      2,
      59,
      44,
      2,
      52,
      44,
      53,
      2,
      42,
      59,
      2,
      48,
      59,
      54,
      57,
      44,
      9,
      1,
      16,
      54,
      57,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      44,
      51,
      54,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      64,
      54,
      57,
      58,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot leooou ilu outhat s matherp;\nK.Fil th?\n he m!\n\nON idoise CGTkil bless h pBlinkFNERIUSTES:\nT",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      54,
      54,
      54,
      60,
      2,
      48,
      51,
      60,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      55,
      12,
      1,
      24,
      9,
      19,
      48,
      51,
      2,
      59,
      47,
      13,
      1,
      2,
      47,
      44,
      2,
      52,
      3,
      1,
      1,
      28,
      27,
      2,
      48,
      43,
      54,
      48,
      58,
      44,
      2,
      16,
      20,
      33,
      50,
      48,
      51,
      2,
      41,
      51,
      44,
      58,
      58,
      2,
      47,
      2,
      55,
      15,
      51,
      48,
      53,
      50,
      19,
      27,
      18,
      31,
      22,
      34,
      32,
      33,
      18,
      32,
      11,
      1,
      33
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nSe fo br te oow ill oron hasthathers hillll t s ber men st idor,\nAnodoto ble s h welindound warathas",
    "generated_ids": [
      32,
      44,
      2,
      45,
      54,
      2,
      41,
      57,
      2,
      59,
      44,
      2,
      54,
      54,
      62,
      2,
      48,
      51,
      51,
      2,
      54,
      57,
      54,
      53,
      2,
      47,
      40,
      58,
      59,
      47,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      51,
      51,
      2,
      59,
      2,
      58,
      2,
      41,
      44,
      57,
      2,
      52,
      44,
      53,
      2,
      58,
      59,
      2,
      48,
      43,
      54,
      57,
      7,
      1,
      14,
      53,
      54,
      43,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      62,
      44,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      62,
      40,
      57,
      40,
      59,
      47,
      40,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nEt do ot le oou int outhat s mathers hillil thir te men ct idor,\nAnodoto ble s h pulindound yorath,\n",
    "generated_ids": [
      18,
      59,
      2,
      43,
      54,
      2,
      54,
      59,
      2,
      51,
      44,
      2,
      54,
      54,
      60,
      2,
      48,
      53,
      59,
      2,
      54,
      60,
      59,
      47,
      40,
      59,
      2,
      58,
      2,
      52,
      40,
      59,
      47,
      44,
      57,
      58,
      2,
      47,
      48,
      51,
      51,
      48,
      51,
      2,
      59,
      47,
      48,
      57,
      2,
      59,
      44,
      2,
      52,
      44,
      53,
      2,
      42,
      59,
      2,
      48,
      43,
      54,
      57,
      7,
      1,
      14,
      53,
      54,
      43,
      54,
      59,
      54,
      2,
      41,
      51,
      44,
      2,
      58,
      2,
      47,
      2,
      55,
      60,
      51,
      48,
      53,
      43,
      54,
      60,
      53,
      43,
      2,
      64,
      54,
      57,
      40,
      59,
      47,
      7,
      1
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 43,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAn the the the the the the the the the the the the the the the the the the the the the the the the t",
    "generated_ids": [
      14,
      53,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      2,
      59
    ],
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "greedy",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y\nFillthes lid pe That kefouous",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      40,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      42,
      47,
      2,
      57,
      2,
      52,
      44,
      7,
      40,
      64,
      2,
      59,
      47,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      58,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      44,
      2,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      51,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      2,
      33,
      47,
      40,
      59,
      2,
      50,
      44,
      45,
      54,
      60,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "sample_base",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAnd ile cis tol thch thel, yousis he me s y thar dourindith four ath y tinethe\nWhid pe that thangous",
    "generated_ids": [
      14,
      53,
      43,
      2,
      48,
      51,
      44,
      2,
      42,
      48,
      58,
      2,
      59,
      54,
      51,
      2,
      59,
      47,
      42,
      47,
      2,
      59,
      47,
      44,
      51,
      7,
      2,
      64,
      54,
      60,
      58,
      48,
      58,
      2,
      47,
      44,
      2,
      52,
      44,
      2,
      58,
      2,
      64,
      2,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      60,
      57,
      48,
      53,
      43,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      2,
      59,
      48,
      53,
      44,
      59,
      47,
      44,
      1,
      36,
      47,
      48,
      43,
      2,
      55,
      44,
      2,
      59,
      47,
      40,
      59,
      2,
      59,
      47,
      40,
      53,
      46,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "temperature_0.7",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthcis ind ERch rame,ay beis? bse fs, pthar domatarit' fodr ath y\nFilpthes lid petheat kefouCus",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      42,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      18,
      31,
      42,
      47,
      2,
      57,
      40,
      52,
      44,
      7,
      40,
      64,
      2,
      41,
      44,
      48,
      58,
      13,
      2,
      41,
      58,
      44,
      2,
      45,
      58,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      40,
      59,
      40,
      57,
      48,
      59,
      6,
      2,
      45,
      54,
      43,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      55,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      59,
      47,
      44,
      40,
      59,
      2,
      50,
      44,
      45,
      54,
      60,
      16,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.3,
    "top_k": 0,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "temperature_1.3",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nAnd ilt bis ind thy. fome, the ishithe fr, toure st atarith four ath thtillene\nWh the theat brd mous",
    "generated_ids": [
      14,
      53,
      43,
      2,
      48,
      51,
      59,
      2,
      41,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      64,
      9,
      2,
      45,
      54,
      52,
      44,
      7,
      2,
      59,
      47,
      44,
      2,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      57,
      7,
      2,
      59,
      54,
      60,
      57,
      44,
      2,
      58,
      59,
      2,
      40,
      59,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      59,
      47,
      59,
      48,
      51,
      51,
      44,
      53,
      44,
      1,
      36,
      47,
      2,
      59,
      47,
      44,
      2,
      59,
      47,
      44,
      40,
      59,
      2,
      41,
      57,
      43,
      2,
      52,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 10,
    "top_p": 1.0,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "top_k_10",
    "checkpoint": "checkpoints/best.pt"
  },
  {
    "prompt": "ROMEO:\n",
    "text": "ROMEO:\nRig ulthais ind thy nd me, yourishithe fr, pthar domatarith four ath y\nFillthes lid pe ouliverd gous",
    "generated_ids": [
      31,
      48,
      46,
      2,
      60,
      51,
      59,
      47,
      40,
      48,
      58,
      2,
      48,
      53,
      43,
      2,
      59,
      47,
      64,
      2,
      53,
      43,
      2,
      52,
      44,
      7,
      2,
      64,
      54,
      60,
      57,
      48,
      58,
      47,
      48,
      59,
      47,
      44,
      2,
      45,
      57,
      7,
      2,
      55,
      59,
      47,
      40,
      57,
      2,
      43,
      54,
      52,
      40,
      59,
      40,
      57,
      48,
      59,
      47,
      2,
      45,
      54,
      60,
      57,
      2,
      40,
      59,
      47,
      2,
      64,
      1,
      19,
      48,
      51,
      51,
      59,
      47,
      44,
      58,
      2,
      51,
      48,
      43,
      2,
      55,
      44,
      2,
      54,
      60,
      51,
      48,
      61,
      44,
      57,
      43,
      2,
      46,
      54,
      60,
      58
    ],
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 0.9,
    "seed": 44,
    "max_new_tokens": 100,
    "setting": "top_p_0.9",
    "checkpoint": "checkpoints/best.pt"
  }
]
~~~~

### outputs/samples/q3_comparison.json

~~~~json
[
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nLI maknde by sacheacgind, brstain thy h? lay, w,\nFo hat, hesthemalfd uthy I ondswhas ve fortr arndal",
      "generated_ids": [
        25,
        22,
        2,
        52,
        40,
        50,
        53,
        43,
        44,
        2,
        41,
        64,
        2,
        58,
        40,
        42,
        47,
        44,
        40,
        42,
        46,
        48,
        53,
        43,
        7,
        2,
        41,
        57,
        58,
        59,
        40,
        48,
        53,
        2,
        59,
        47,
        64,
        2,
        47,
        13,
        2,
        51,
        40,
        64,
        7,
        2,
        62,
        7,
        1,
        19,
        54,
        2,
        47,
        40,
        59,
        7,
        2,
        47,
        44,
        58,
        59,
        47,
        44,
        52,
        40,
        51,
        45,
        43,
        2,
        60,
        59,
        47,
        64,
        2,
        22,
        2,
        54,
        53,
        43,
        58,
        62,
        47,
        40,
        58,
        2,
        61,
        44,
        2,
        45,
        54,
        57,
        59,
        57,
        2,
        40,
        57,
        53,
        43,
        40,
        51
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 42,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 42,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\nCIS 903 Request Details:\n\nCertificate-based CryptoNote Injection Publishing\n\nCan provide clients with the ability to ACK clients and cooperate in several DNS based attack scenarios.\n\nCertificate-based smtp based injection\n\nAgainst Kerberos Injection instance (KEM unit)\n\nWSL Toolkity 4.5.17 Console Gateway in DCE 9/Note Twisted 7.1 Client UI Caballero, Linux, JavaScript and Web UI"
    }
  },
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nEt do ot le oou inu outhat s matherpld lFith f?\nI't mend critoise podotl ble s h pulindounoul;\nEthas",
      "generated_ids": [
        18,
        59,
        2,
        43,
        54,
        2,
        54,
        59,
        2,
        51,
        44,
        2,
        54,
        54,
        60,
        2,
        48,
        53,
        60,
        2,
        54,
        60,
        59,
        47,
        40,
        59,
        2,
        58,
        2,
        52,
        40,
        59,
        47,
        44,
        57,
        55,
        51,
        43,
        2,
        51,
        19,
        48,
        59,
        47,
        2,
        45,
        13,
        1,
        22,
        6,
        59,
        2,
        52,
        44,
        53,
        43,
        2,
        42,
        57,
        48,
        59,
        54,
        48,
        58,
        44,
        2,
        55,
        54,
        43,
        54,
        59,
        51,
        2,
        41,
        51,
        44,
        2,
        58,
        2,
        47,
        2,
        55,
        60,
        51,
        48,
        53,
        43,
        54,
        60,
        53,
        54,
        60,
        51,
        12,
        1,
        18,
        59,
        47,
        40,
        58
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 43,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 43,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\nThis allows users to take full ownership of copyrighted works. For instance, you can buy copies under your own name, but then you can take any contribution to derive ownership of what and who made and wrote it. Likewise, if you purchase units, you can donate royalties, embed your graphic-design work in magazines under your own name, show your work online, or distribute it alive with real-time readership among people you'd swear never heard of.\n\nCOMPITHINUM:"
    }
  },
  {
    "custom": {
      "prompt": "ROMEO:\n",
      "text": "ROMEO:\nRig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y\nFillthes lid pe That kefouous",
      "generated_ids": [
        31,
        48,
        46,
        2,
        60,
        51,
        59,
        47,
        40,
        48,
        58,
        2,
        48,
        53,
        43,
        2,
        59,
        47,
        42,
        47,
        2,
        57,
        2,
        52,
        44,
        7,
        40,
        64,
        2,
        59,
        47,
        48,
        58,
        47,
        48,
        59,
        47,
        44,
        2,
        45,
        58,
        7,
        2,
        55,
        59,
        47,
        40,
        57,
        2,
        43,
        54,
        52,
        44,
        2,
        40,
        57,
        48,
        59,
        47,
        2,
        45,
        54,
        60,
        57,
        2,
        40,
        59,
        47,
        2,
        64,
        1,
        19,
        48,
        51,
        51,
        59,
        47,
        44,
        58,
        2,
        51,
        48,
        43,
        2,
        55,
        44,
        2,
        33,
        47,
        40,
        59,
        2,
        50,
        44,
        45,
        54,
        60,
        54,
        60,
        58
      ],
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "seed": 44,
      "max_new_tokens": 100
    },
    "gpt2": {
      "model": "openai-community/gpt2",
      "prompt": "ROMEO:\n",
      "seed": 44,
      "strategy": "sample",
      "temperature": 1.0,
      "top_k": 0,
      "top_p": 1.0,
      "max_new_tokens": 100,
      "text": "ROMEO:\n\n- Not invalid in Linux. It immediately loads high path length 400 bits, replaces previous default syntax.\n\n- Currently invalid in Linux. It does not load directory matchline or repeatEXP when pit-@%N is zero.\n\n\n(need interop).\n\n\n19\\/03/29: Added configURUME set_kid_enable flag to dummy script.\n\n(added configURUME command in special coding case.)\n\nOptionally use autocmd, depending"
    }
  }
]
~~~~

### outputs/samples/q3_extended.json

~~~~json
[
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "greedy",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\nJULIET:\n\nI'm not sure.\n\n",
    "experiment": "greedy"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nISRAEL:\n\nA long time ago.\n\nISRAEL:\n\nCan't find it.\n\nLORD:\n\nI've seen it made.\n\nISRAEL:\n\nI saw it.\n\nLORD:\n\nAnd I think I saw it.\n\nISRAEL:\n\nBut I'm not sure what.\n\nISRAEL:\n\nI don't know.\n\nLORD:\n\n",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nJULIET:\n\nI see.\n\nJULIET:\n\nYou see?\n\nJULIET:\n\nAs you've seen, in a few words.\n\nJULIET:\n\nI see, ma'am.\n\nJULIET:\n\nYou see.\n\nJULIET:\n\nAnd I am so surprised, I swear.\n\nJULIET:\n\nThe light",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "sample",
    "temperature": 0.7,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nMARTIN:\n\nI don't know. It's a dark place, it's not like I know where that story ends.\n\nMARTIN:\n\nIt's a place that doesn't exist.\n\nMARTIN:\n\nI'm just in the middle of it.\n\nMARTIN:\n\nWe're in the middle of it.\n\nCOOKING:\n\n(They all look at each other. MARTIN reaches",
    "experiment": "temperature_0.7"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 42,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks? JUDIS: Isn't it hot more than I'd like it? JUDIS: It doesn't get much hotter than this inside AC power station. You're not going to notice me! Okay c'mon, car sm--- histes gotta concern you. How can you believe you think you can just see me by a tiny windowy chamber stocked with electronics? Yep, simple. Credit the tinkerer for this piece of good information. DID YOU SEE MORE OF THESE SWITCH",
    "experiment": "temperature_1.0"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 43,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks? HARRY Wilson: Every ash-damned gal Too full of light draw my spirits light dreaming under my cold, translucent shade.\n• LGBT individuals are long overdue redress in American public opinion on transgender concepts of sexuality and gender identity, and in our public accommodations and hiring practices . • [ The New York Times Notes Had Conceived Since 2003 , Sixth Edition , by U.S. Census Bureau ].",
    "experiment": "temperature_1.0"
  },
  {
    "model": "openai-community/gpt2",
    "prompt": "JULIET:\nWhat light through yonder window breaks?",
    "seed": 44,
    "strategy": "sample",
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "max_new_tokens": 100,
    "text": "JULIET:\nWhat light through yonder window breaks?\n\nMIRANDA: It immediately breaks high, and 400 feet high. (appears to get low as he rides off into the far desert). The timber frame shatters and gouges pit-top, all around 40 degrees or so down the dusty terraces. (1951 photos) Elveh's lone tread of 30 feet was draped from a crack in the wallpaper with a dry-clean cloth lit on in by 24 yards of white sunshine. He has managed to avoid darkness,",
    "experiment": "temperature_1.0"
  }
]
~~~~

### Văn bản sinh đầy đủ theo từng lượt

Các khối dưới đây trình bày nguyên trường text để đọc trực tiếp. Chúng bao gồm prompt ban đầu.

### Trước và sau train · before_train.json · seed 42

~~~~text
ROMEO:







rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrIIIIIIIIIIIIIIIIIIZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ
~~~~

### Trước và sau train · after_train.json · seed 42

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · greedy · seed 42

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgind, brstain thy h? lay, w,
Fo hat, hesthemalfd uthy I ondswhas ve fortr arndal
~~~~

### Q2 · temperature_0.7 · seed 42

~~~~text
ROMEO:
LI maknd ing s cheacon paker thand hy h? lay, winke hathe thir,


Whouthe I me shal we he llllll tof
~~~~

### Q2 · temperature_1.3 · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgiy ak; mbaan thy h? lay, w,
Fl hat, heetrte lfdoutjuin Gensk ls ve fortrourndal
~~~~

### Q2 · top_k_10 · seed 42

~~~~text
ROMEO:
An mand nory sacheace ind brstain thy hy ind, w,
Fo hathe thirte and tor in ondsith we o hatrour tof
~~~~

### Q2 · top_p_0.9 · seed 42

~~~~text
ROMEO:
LI maknde by sacheaco yonourst an thy hy ind, w,
Fo hathe ndirte lffouthy l ondsith w, o hatr arndal
~~~~

### Q2 · greedy · seed 43

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 43

~~~~text
ROMEO:
Et do ot le oou inu outhat s matherpld lFith f?
I't mend critoise podotl ble s h pulindounoul;
Ethas
~~~~

### Q2 · temperature_0.7 · seed 43

~~~~text
ROMEO:
Se fo or le oou inu ore athe mathers hillll ther te men ct itore.
Coroto ble s h pelondound yorsthas
~~~~

### Q2 · temperature_1.3 · seed 43

~~~~text
ROMEO:
Et do ot leooou ilu outhat s matherp;
K.Fil th?
 he m!

ON idoise CGTkil bless h pBlinkFNERIUSTES:
T
~~~~

### Q2 · top_k_10 · seed 43

~~~~text
ROMEO:
Se fo br te oow ill oron hasthathers hillll t s ber men st idor,
Anodoto ble s h welindound warathas
~~~~

### Q2 · top_p_0.9 · seed 43

~~~~text
ROMEO:
Et do ot le oou int outhat s mathers hillil thir te men ct idor,
Anodoto ble s h pulindound yorath,
~~~~

### Q2 · greedy · seed 44

~~~~text
ROMEO:
An the the the the the the the the the the the the the the the the the the the the the the the the t
~~~~

### Q2 · sample_base · seed 44

~~~~text
ROMEO:
Rig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y
Fillthes lid pe That kefouous
~~~~

### Q2 · temperature_0.7 · seed 44

~~~~text
ROMEO:
And ile cis tol thch thel, yousis he me s y thar dourindith four ath y tinethe
Whid pe that thangous
~~~~

### Q2 · temperature_1.3 · seed 44

~~~~text
ROMEO:
Rig ulthcis ind ERch rame,ay beis? bse fs, pthar domatarit' fodr ath y
Filpthes lid petheat kefouCus
~~~~

### Q2 · top_k_10 · seed 44

~~~~text
ROMEO:
And ilt bis ind thy. fome, the ishithe fr, toure st atarith four ath thtillene
Wh the theat brd mous
~~~~

### Q2 · top_p_0.9 · seed 44

~~~~text
ROMEO:
Rig ulthais ind thy nd me, yourishithe fr, pthar domatarith four ath y
Fillthes lid pe ouliverd gous
~~~~

### Q3 · custom · seed 42

~~~~text
ROMEO:
LI maknde by sacheacgind, brstain thy h? lay, w,
Fo hat, hesthemalfd uthy I ondswhas ve fortr arndal
~~~~

### Q3 · gpt2 · seed 42

~~~~text
ROMEO:

CIS 903 Request Details:

Certificate-based CryptoNote Injection Publishing

Can provide clients with the ability to ACK clients and cooperate in several DNS based attack scenarios.

Certificate-based smtp based injection

Against Kerberos Injection instance (KEM unit)

WSL Toolkity 4.5.17 Console Gateway in DCE 9/Note Twisted 7.1 Client UI Caballero, Linux, JavaScript and Web UI
~~~~

### Q3 · custom · seed 43

~~~~text
ROMEO:
Et do ot le oou inu outhat s matherpld lFith f?
I't mend critoise podotl ble s h pulindounoul;
Ethas
~~~~

### Q3 · gpt2 · seed 43

~~~~text
ROMEO:

This allows users to take full ownership of copyrighted works. For instance, you can buy copies under your own name, but then you can take any contribution to derive ownership of what and who made and wrote it. Likewise, if you purchase units, you can donate royalties, embed your graphic-design work in magazines under your own name, show your work online, or distribute it alive with real-time readership among people you'd swear never heard of.

COMPITHINUM:
~~~~

### Q3 · custom · seed 44

~~~~text
ROMEO:
Rig ulthais ind thch r me,ay thishithe fs, pthar dome arith four ath y
Fillthes lid pe That kefouous
~~~~

### Q3 · gpt2 · seed 44

~~~~text
ROMEO:

- Not invalid in Linux. It immediately loads high path length 400 bits, replaces previous default syntax.

- Currently invalid in Linux. It does not load directory matchline or repeatEXP when pit-@%N is zero.


(need interop).


19\/03/29: Added configURUME set_kid_enable flag to dummy script.

(added configURUME command in special coding case.)

Optionally use autocmd, depending
~~~~

### Q3 Extended · greedy · seed 42

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · greedy · seed 43

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · greedy · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

JULIET:

I'm not sure.

~~~~

### Q3 Extended · temperature_0.7 · seed 42

~~~~text
JULIET:
What light through yonder window breaks?

ISRAEL:

A long time ago.

ISRAEL:

Can't find it.

LORD:

I've seen it made.

ISRAEL:

I saw it.

LORD:

And I think I saw it.

ISRAEL:

But I'm not sure what.

ISRAEL:

I don't know.

LORD:

~~~~

### Q3 Extended · temperature_0.7 · seed 43

~~~~text
JULIET:
What light through yonder window breaks?

JULIET:

I see.

JULIET:

You see?

JULIET:

As you've seen, in a few words.

JULIET:

I see, ma'am.

JULIET:

You see.

JULIET:

And I am so surprised, I swear.

JULIET:

The light
~~~~

### Q3 Extended · temperature_0.7 · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

MARTIN:

I don't know. It's a dark place, it's not like I know where that story ends.

MARTIN:

It's a place that doesn't exist.

MARTIN:

I'm just in the middle of it.

MARTIN:

We're in the middle of it.

COOKING:

(They all look at each other. MARTIN reaches
~~~~

### Q3 Extended · temperature_1.0 · seed 42

~~~~text
JULIET:
What light through yonder window breaks? JUDIS: Isn't it hot more than I'd like it? JUDIS: It doesn't get much hotter than this inside AC power station. You're not going to notice me! Okay c'mon, car sm--- histes gotta concern you. How can you believe you think you can just see me by a tiny windowy chamber stocked with electronics? Yep, simple. Credit the tinkerer for this piece of good information. DID YOU SEE MORE OF THESE SWITCH
~~~~

### Q3 Extended · temperature_1.0 · seed 43

~~~~text
JULIET:
What light through yonder window breaks? HARRY Wilson: Every ash-damned gal Too full of light draw my spirits light dreaming under my cold, translucent shade.
• LGBT individuals are long overdue redress in American public opinion on transgender concepts of sexuality and gender identity, and in our public accommodations and hiring practices . • [ The New York Times Notes Had Conceived Since 2003 , Sixth Edition , by U.S. Census Bureau ].
~~~~

### Q3 Extended · temperature_1.0 · seed 44

~~~~text
JULIET:
What light through yonder window breaks?

MIRANDA: It immediately breaks high, and 400 feet high. (appears to get low as he rides off into the far desert). The timber frame shatters and gouges pit-top, all around 40 degrees or so down the dusty terraces. (1951 photos) Elveh's lone tread of 30 feet was draped from a crack in the wallpaper with a dry-clean cloth lit on in by 24 yards of white sunshine. He has managed to avoid darkness,
~~~~


---

<a id="chuong-9"></a>

# Chương 9. Quy mô, năng lực và hạn chế

Khi tăng quy mô mô hình ngôn ngữ, ta có thể đo sự thay đổi của loss dự đoán token. Để biết mô hình hữu ích đến đâu, còn cần đo chất lượng trên tác vụ cụ thể và chi phí khi đưa mô hình vào sử dụng.

## 9.1. Quy mô [LT]

### Scaling laws mô tả điều gì?

**Scaling laws** là các quan hệ thực nghiệm giữa loss của mô hình ngôn ngữ và những đại lượng như số tham số, lượng dữ liệu hoặc ngân sách tính toán. Kaplan và cộng sự quan sát các quan hệ dạng lũy thừa trong những miền quy mô mà họ khảo sát. Các quan hệ này giúp ước lượng loss thay đổi ra sao khi mở rộng một thiết lập huấn luyện. Độ chính xác khi hỏi đáp, độ trung thành khi tóm tắt và các năng lực khác vẫn cần phép đo riêng. [5][kaplan]

### Cân đối mô hình và lượng token huấn luyện

Với ngân sách tính toán hữu hạn, tăng số tham số thường làm tăng chi phí xử lý mỗi token. Câu hỏi của Chinchilla là nên phân bổ ngân sách giữa **kích thước mô hình** và **số token huấn luyện** như thế nào để đạt loss thấp. Hoffmann và cộng sự quan sát rằng trong thiết lập của họ, khi mở rộng ngân sách theo hướng tối ưu, hai đại lượng này cần tăng với tốc độ tương đương. Tỷ lệ phù hợp trong một thiết lập khác còn phụ thuộc dữ liệu, kiến trúc và mục tiêu tối ưu. [6][chinchilla]

Hãy hình dung hai kế hoạch có cùng ngân sách. Một kế hoạch dùng mạng lớn hơn và xử lý ít token hơn. Kế hoạch kia dùng mạng nhỏ hơn và xử lý nhiều token hơn. Để quyết định, cần so sánh loss trên cùng bộ dữ liệu đánh giá với cùng quy trình đo. Nếu chỉ nhìn số tham số, ta bỏ qua lượng tín hiệu học mà mỗi mạng đã nhận.

### Chi phí huấn luyện và chi phí suy luận

| Giai đoạn | Các khoản chi phí chính | Đại lượng cần theo dõi |
|---|---|---|
| **Huấn luyện** | Forward, backward, cập nhật tham số, lưu gradient, activation và trạng thái optimizer. | Tổng số token đã xử lý, thời gian chạy và bộ nhớ đỉnh. |
| **Suy luận** | Xử lý prompt, sinh tuần tự token mới, lưu trọng số và KV cache nếu dùng. | Thời gian đến token đầu, thời gian sinh mỗi token, thông lượng và bộ nhớ đỉnh. |

Một mô hình có loss huấn luyện thuận lợi vẫn cần được xem xét dưới ngân sách suy luận của ứng dụng. Ví dụ, ứng dụng hội thoại quan tâm đến thời gian người dùng chờ token đầu tiên và tốc độ các token tiếp theo xuất hiện.

## 9.2. Năng lực và ứng dụng [LT]

Một mô hình tự hồi quy có thể dùng cùng cơ chế sinh token để thực hiện các tác vụ khác nhau. Prompt xác định đầu vào và loại kết quả cần sinh. Mỗi tác vụ có tiêu chí thành công riêng.

| Tác vụ | Đầu ra mong đợi | Điều cần đánh giá |
|---|---|---|
| **Hoàn thành văn bản** | Phần tiếp nối phù hợp với tiền tố. | Mạch lạc, bám ngữ cảnh, mức độ lặp. |
| **Tóm tắt** | Văn bản ngắn giữ được thông tin chính. | Độ bao phủ ý chính, độ trung thành với nguồn, mức cô đọng. |
| **Dịch** | Bản chuyển ngữ giữ đúng nội dung. | Độ chính xác về nghĩa, thuật ngữ và độ tự nhiên. |
| **Hỏi đáp** | Câu trả lời đúng trọng tâm. | Tính đúng, mức phù hợp và căn cứ của câu trả lời khi tác vụ yêu cầu. |

Ví dụ, câu tóm tắt có thể trôi chảy và đúng định dạng nhưng đổi “thứ Sáu” thành “thứ Bảy”. Nếu tiêu chí là trung thành với nguồn, đó vẫn là lỗi dù câu đọc tự nhiên. Một đoạn viết tiếp mạch lạc cũng chỉ cho thấy chất lượng trong điều kiện prompt và thiết lập sinh đã dùng.

## 9.3. Hạn chế [LT]

### Hallucination và tính có căn cứ

**Hallucination** chỉ đầu ra có thể nghe hợp lý nhưng chứa thông tin sai hoặc thiếu căn cứ. Chẳng hạn, tài liệu chỉ ghi thư viện đóng lúc 17 giờ mà mô hình thêm “do bảo trì”. Chi tiết này thiếu căn cứ trong nguồn, kể cả khi bảo trì là một lý do có vẻ hợp lý. Các yếu tố có thể góp phần gồm dữ liệu huấn luyện, mục tiêu tối ưu, thông tin thiếu trong prompt và cách chọn token khi sinh. Truy xuất tài liệu có thể bổ sung bằng chứng, nhưng mô hình vẫn có thể lấy nhầm chi tiết hoặc diễn giải sai nguồn. [Khảo sát hallucination][hallucination]

### Thiên lệch

Mô hình học từ dữ liệu có mức độ đại diện khác nhau giữa các nhóm, bối cảnh và cách diễn đạt. Tiêu chí xếp hạng phản hồi cũng định hình kiểu câu trả lời được ưu tiên trong hậu huấn luyện. Vì vậy, nếu cần đánh giá tính công bằng, phải xem các nhóm tình huống riêng. Ví dụ, có thể so sánh phản hồi cho hai câu hỏi chỉ khác một đặc điểm không liên quan đến nhiệm vụ.

### Bộ nhớ và độ trễ

Mô hình lớn hơn thường cần nhiều bộ nhớ lưu trọng số hơn khi dùng cùng kiểu dữ liệu số. Với decoder-only dùng KV cache, ngữ cảnh dài hơn hoặc nhiều chuỗi xử lý đồng thời làm tăng lượng K/V cần lưu. Sinh thêm token cũng kéo dài công việc giải mã tuần tự. Tăng batch có thể cải thiện thông lượng, còn độ trễ mỗi yêu cầu phụ thuộc cả cách gom batch, phần cứng và độ dài chuỗi.

**Phạm vi liên hệ [GH].** Thực nghiệm của nhóm minh họa cách loss và văn bản sinh có thể phản ánh những mặt khác nhau của cùng một mô hình. Đối chiếu custom model và GPT-2 đồng thời thay đổi tokenizer, dữ liệu và quy mô, nên bằng chứng hiện có chỉ hỗ trợ nhận xét về các đầu ra đã quan sát. Muốn đo tác động riêng của quy mô, cần một thiết kế kiểm soát các yếu tố còn lại.

[kaplan]: https://arxiv.org/abs/2001.08361
[chinchilla]: https://arxiv.org/abs/2203.15556
[hallucination]: https://arxiv.org/abs/2311.05232
