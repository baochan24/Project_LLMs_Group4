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
| **RNN và LSTM (LSTM được công bố năm 1997)** | Truyền trạng thái qua các vị trí để thông tin từ bước trước ảnh hưởng đến bước sau. LSTM dùng các cơ chế cổng để điều chỉnh việc giữ và cập nhật trạng thái. [14][ref14] |
| **Transformer (2017)** | Dùng self-attention để kết hợp thông tin giữa các vị trí trong chuỗi. Thiết kế này cho phép xử lý nhiều vị trí trong cùng một lượt forward khi chuỗi đầu vào đã có sẵn. [2][ref2] |
| **GPT-2 (2019)** | Khảo sát khả năng thực hiện một số tác vụ theo thiết lập *zero-shot* sau khi huấn luyện mô hình ngôn ngữ trên văn bản. [3][ref3] |
| **GPT-3 (2020)** | Khảo sát thiết lập *few-shot*, trong đó mô tả nhiệm vụ và một số ví dụ được đưa vào ngữ cảnh để mô hình thực hiện tác vụ với trọng số giữ nguyên trong lần suy luận đó. [4][ref4] |

**Transformer là kiến trúc của mạng. Next-token prediction là bài toán mà mạng được huấn luyện để giải.** Trong mô hình decoder-only của nhóm, *causal self-attention* cho phép biểu diễn tại mỗi vị trí kết hợp thông tin từ **chính vị trí đó và các vị trí trước nó**. Trong huấn luyện, input và target được dịch một vị trí, nên đầu ra ở vị trí **t** được dùng để dự đoán token ở vị trí **t + 1**. Nhờ causal mask, nhiều vị trí có thể được tính trong cùng một lượt forward mà mỗi vị trí vẫn chỉ sử dụng phần ngữ cảnh được phép. Khi sinh văn bản, token vừa chọn phải được nối vào chuỗi trước khi mô hình dự đoán token kế tiếp. [2][ref2]

## 1.5. Mô hình và ứng dụng [LT]

**Base language model** là mô hình ngôn ngữ ở giai đoạn sau pretraining. Với mô hình tự hồi quy, khi nhận một prompt, mô hình dự đoán phần văn bản có thể tiếp tục prompt đó. Ví dụ, sau “Câu hỏi: Thủ đô của Pháp là gì?”, một mô hình có thể sinh câu trả lời hoặc tiếp tục theo cấu trúc của một đoạn văn hay đoạn hội thoại. Đầu ra phụ thuộc vào phân phối mô hình đã học, nội dung prompt và cách decoding được cấu hình.

**Instruction tuning** là một bước huấn luyện bổ sung trên các ví dụ được trình bày dưới dạng chỉ dẫn và đầu ra mong đợi. Bước này cập nhật tham số nhằm cải thiện khả năng thực hiện yêu cầu. Khi dùng **prompting** trong suy luận, người dùng thay đổi ngữ cảnh mà mô hình nhận được và trọng số được giữ nguyên. Chương 5 sẽ phân biệt pretraining, instruction tuning và prompting dựa trên dữ liệu sử dụng và việc cập nhật tham số. [4][ref4], [7][ref7]

**Chatbot** là ứng dụng sử dụng mô hình trong một luồng hội thoại. Ứng dụng có thể đưa lịch sử trao đổi, tài liệu truy xuất hoặc kết quả từ công cụ vào ngữ cảnh trước khi mô hình sinh phản hồi. Khi phân tích câu trả lời của chatbot, cần xét cả đầu vào do ứng dụng chuẩn bị và cách mô hình tạo đầu ra.

Trong phạm vi báo cáo, Nhóm 4 dùng mô hình decoder-only tự triển khai trên Tiny Shakespeare để theo dõi quá trình từ biểu diễn dữ liệu, học tham số đến sinh văn bản. GPT-2 pretrained được dùng làm trường hợp đối chiếu khi sinh. **Chương 2 sẽ giải thích vì sao nhóm chọn decoder-only để xử lý ngữ cảnh cho bài toán dự đoán token tiếp theo.**

[ref1]: https://jmlr.csail.mit.edu/papers/v3/bengio03a
[ref2]: https://arxiv.org/abs/1706.03762
[ref3]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[ref4]: https://arxiv.org/abs/2005.14165
[ref5]: https://arxiv.org/abs/2001.08361
[ref6]: https://arxiv.org/abs/2203.15556
[ref7]: https://arxiv.org/abs/2109.01652
[ref14]: https://pubmed.ncbi.nlm.nih.gov/9377276/
