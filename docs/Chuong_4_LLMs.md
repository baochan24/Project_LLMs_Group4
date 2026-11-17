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
