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

