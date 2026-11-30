# Chương 4. Cơ chế bên trong Transformer decoder-only: Từ nền tảng đến LLM hiện đại

Transformer decoder-only biến biểu diễn của mỗi vị trí thành một vector đã kết hợp thông tin từ phần ngữ cảnh được phép. Sau đó, prediction head biến vector ấy thành điểm số trên từ vựng. Hai phép biến đổi chính bên trong block là **attention trộn thông tin giữa các vị trí** và **FFN biến đổi các đặc trưng tại từng vị trí**. Chương này trình bày kiến trúc cơ bản, sau đó phân tích những thay đổi cốt lõi giúp các LLM hiện đại huấn luyện được ở quy mô hàng trăm tỷ tham số.

## 4.1. Luồng tổng thể

**Vai trò của decoder-only trong LLM tự hồi quy.** Decoder-only xử lý prompt và phần văn bản sinh tiếp bằng cùng một ngăn xếp Transformer. Causal self-attention cho phép vị trí **t** dùng thông tin từ chính nó và các vị trí trước để dự đoán token tại vị trí **t + 1**. Khi huấn luyện, chuỗi đầu vào đã có sẵn nên mạng có thể tính dự đoán ở nhiều vị trí trong một lượt forward, trong khi causal mask giữ đúng giới hạn ngữ cảnh ở từng vị trí. Khi sinh văn bản, mô hình dùng logits ở vị trí cuối để chọn token tiếp theo, nối token đó vào chuỗi rồi lặp lại.

Xét một decoder-only dùng **Pre-LayerNorm (Pre-LN)**. Đầu vào đã có biểu diễn token và thông tin vị trí, dạng **[B, T, d]**, với B là số chuỗi, T là số vị trí và d là chiều biểu diễn. Mỗi block giữ nguyên kích thước này. Sau **L** block, một lớp chuẩn hóa cuối chuẩn hóa biểu diễn trước khi head chiếu chiều **d** thành chiều từ vựng **V**.

**Luồng toàn mô hình.** Token IDs **[B, T]** được tra embedding. Trong kiến trúc đang xét, mô hình cộng embedding vị trí (hoặc áp dụng RoPE bên trong attention, sẽ trình bày ở mục 4.8) rồi áp dụng dropout khi huấn luyện. Tensor **[B, T, d]** đi qua **L block**, sau đó qua lớp chuẩn hóa cuối và **prediction head** để tạo logits **[B, T, V]**.

~~~mermaid
flowchart TD
    X["Đầu vào block · B × T × d"] --> N1["RMSNorm"]
    N1 --> A["Causal multi-head self-attention"]
    A --> R1["Cộng residual"]
    X --> R1
    R1 --> N2["RMSNorm"]
    N2 --> F["FFN · SwiGLU"]
    F --> R2["Cộng residual"]
    R1 --> R2
    R2 --> Y["Đầu ra block · B × T × d"]
~~~

| Thành phần | Decoder của Transformer gốc (2017) | Decoder-only hiện đại (tiêu biểu: LLaMA, Mistral) |
|---|---|---|
| Sub-layer | Masked self-attention, cross-attention, FFN | Causal self-attention, FFN |
| Nguồn ngữ cảnh | Chuỗi đích và biểu diễn riêng từ encoder | Cùng chuỗi đầu vào |
| Chuẩn hóa | LayerNorm sau residual (Post-LN) | **RMSNorm** trước attention và FFN (Pre-Norm) |
| Vị trí | Absolute Positional Embedding | **RoPE** (xoay Q, K trong attention) |
| Hàm kích hoạt FFN | ReLU / GELU | **SwiGLU** |

## 4.2. Query, Key, Value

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

## 4.3. Scaled dot-product attention

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}+M\right)V
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\mathsf{T}}}{\sqrt{d_k}}+M\right)V
~~~

Với một head, hàng **i** của Q ứng với vị trí đang tìm thông tin. Hàng **j** của K và V ứng với vị trí cung cấp thông tin. Tích **QKᵀ** tạo ma trận **[T, T]** chứa điểm so khớp giữa các cặp vị trí. Sau khi chia cho căn bậc hai của dₖ và cộng mask M, softmax chạy **theo từng hàng**. Nhân ma trận trọng số với ma trận value cho tổng có trọng số tại mỗi vị trí.

**Giải thích hệ số 1/√dₖ.** Nếu các thành phần của query và key độc lập, có trung bình 0 và phương sai 1, tích vô hướng của hai vector có phương sai dₖ. Khi dₖ lớn (ví dụ 128), điểm số này rất lớn, đẩy softmax vào vùng bão hòa nơi gradient xấp xỉ 0. Chia cho căn bậc hai của dₖ đưa phương sai về 1 dưới giả định đó, giúp hạn chế điểm số quá lớn và ổn định lan truyền ngược.

## 4.4. Causal mask

Causal mask cộng **0** vào các ô mà vị trí hỏi được phép nhìn và **−∞** vào các ô chỉ đến tương lai. Sau softmax, ô bị chặn nhận trọng số 0. Mỗi vị trí nhìn được **chính nó và các vị trí trước**.

| Vị trí hỏi | A | B | C |
|---|---|---|---|
| A | Cho phép | Chặn | Chặn |
| B | Cho phép | Cho phép | Chặn |
| C | Cho phép | Cho phép | Cho phép |

## 4.5. Multi-head attention và Grouped-Query Attention (GQA)

Với **h** head bằng nhau, mỗi head có chiều **dₖ = d/h**, với d chia hết cho h. Mỗi head có bộ chiếu riêng và tính trọng số attention riêng. Ghép kết quả các head theo chiều đặc trưng rồi dùng một phép chiếu đầu ra để trộn thông tin giữa các head.

**Grouped-Query Attention (GQA).** Trong MHA truyền thống, số head Key/Value bằng số head Query (h). Khi sinh văn bản, KV Cache phải lưu toàn bộ K và V cho mỗi token, gây tốn bộ nhớ nghiêm trọng với context dài. GQA chia các head Query thành **g nhóm**, mỗi nhóm dùng chung một head Key/Value. Khi g = 1, GQA trở thành **Multi-Query Attention (MQA)** – cực tiết kiệm bộ nhớ nhưng giảm nhẹ chất lượng. Khi g = h, GQA trở về MHA. Hầu hết các LLM hiện đại (LLaMA 2/3, Mistral, Qwen) chọn g ở giữa (ví dụ 8 nhóm cho 32 head Query), cân bằng giữa chất lượng và bộ nhớ.

$$
\text{KV Cache size} = 2 \times B \times T \times L \times g \times d_h \times b
$$

Trong đó **g** là số nhóm KV, **dₕ = d/h** là chiều mỗi head, **b** là số byte mỗi phần tử. So với MHA (g = h), GQA giảm KV Cache đi **h/g lần**.

## 4.6. Feed-forward network và SwiGLU

FFN dùng chung một mạng cho mọi vị trí. Trong Transformer gốc và GPT-2, FFN gồm hai lớp Linear với kích thước **d → m → d**, có GELU hoặc ReLU ở giữa, với **m = 4d**.

**SwiGLU** là biến thể được dùng trong nhiều LLM hiện đại (PaLM, LLaMA, Mistral). Thay vì một phép biến đổi tuyến tính rồi kích hoạt, SwiGLU dùng **cổng (gating)** với hai phép chiếu song song:

$$
\mathrm{FFN}_{\mathrm{SwiGLU}}(x) = \mathrm{Swish}(xW_1) \otimes (xW_3) \cdot W_2
$$

Trong đó **Swish(x) = x · sigmoid(x)**, **⊗** là nhân từng phần tử, **W₁, W₃** là hai phép chiếu mở rộng từ **d** lên **m**, và **W₂** chiếu từ **m** về **d**. SwiGLU cần **3 ma trận** thay vì 2 như FFN truyền thống. Để giữ số tham số tương đương, các LLM hiện đại chọn **m = (8/3)d** thay vì 4d. SwiGLU giúp mô hình học được các đặc trưng phi tuyến phức tạp hơn, cải thiện chất lượng trên các benchmark ngôn ngữ.

## 4.7. Chuẩn hóa: LayerNorm và RMSNorm

**LayerNorm** tính trung bình và phương sai theo chiều đặc trưng của từng vector vị trí. Nó trừ trung bình, chia cho căn bậc hai của phương sai cộng ε, rồi áp dụng hệ số scale và bias học được. **RMSNorm** (Root Mean Square Normalization) loại bỏ bước tính trung bình và bias, chỉ giữ lại scale:

$$
\mathrm{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\mathrm{mean}(x^2) + \epsilon}}
$$

Việc bỏ phép trừ trung bình giúp RMSNorm giảm một phép toán ma trận lớn trên GPU, tăng tốc độ huấn luyện 7–64% tùy cấu hình, đồng thời vẫn ổn định số học. Hầu hết các LLM hiện đại (LLaMA, Mistral, Qwen) đều dùng RMSNorm thay LayerNorm.

**Pre-Norm.** Với Pre-LN, vector đã chuẩn hóa đi vào nhánh attention hoặc FFN. Hai phép cộng residual giữ đường truyền trực tiếp cho biểu diễn và gradient qua các block.

$$
U=X+\mathrm{Attention}(\mathrm{Norm}_1(X)),\qquad Y=U+\mathrm{FFN}(\mathrm{Norm}_2(U))
$$

**LaTeX để dán vào ô Equation của Word**

~~~latex
U=X+\mathrm{Attention}(\mathrm{Norm}_1(X)),\qquad Y=U+\mathrm{FFN}(\mathrm{Norm}_2(U))
~~~

**Norm** trong công thức là LayerNorm (GPT-2) hoặc RMSNorm (các LLM hiện đại).

## 4.8. Positional Embedding: Từ tuyệt đối đến RoPE

**Absolute Positional Embedding.** GPT-2 và Transformer gốc dùng bảng embedding vị trí học được, cộng trực tiếp vào token embedding: \(h_t^{(0)} = \mathrm{Dropout}(E[x_t] + P[t])\). Cách này đơn giản nhưng có hạn chế: mô hình chỉ học được vị trí tuyệt đối trong phạm vi tối đa **C** lúc huấn luyện, khó ngoại suy sang chuỗi dài hơn.

**RoPE (Rotary Positional Embeddings).** Các LLM hiện đại (LLaMA, Mistral, Qwen) dùng RoPE. Thay vì cộng vector vị trí vào đầu vào, RoPE **xoay** các vector Query và Key bên trong attention một góc phụ thuộc vào vị trí **t**. Phép xoay bảo toàn độ dài vector và chỉ thay đổi góc, khiến tích vô hướng **Q·K** phản ánh chính xác khoảng cách tương đối giữa hai token. Nhờ đó, mô hình có thể ngoại suy tốt hơn với chuỗi dài hơn lúc huấn luyện. RoPE không thêm tham số học được, giúp giảm nhẹ kích thước mô hình.

## 4.9. Dropout trong huấn luyện LLM

**Dropout** ngẫu nhiên đưa một phần giá trị về 0 trong huấn luyện để regularize mô hình. Trong cấu hình GPT-2, dropout được đặt sau phép cộng embedding, trên trọng số attention và ở đầu ra hai nhánh.

Tuy nhiên, ở quy mô **pretraining LLM** với hàng nghìn tỷ token, dropout gần như **bị loại bỏ hoàn toàn** (dropout = 0). Dữ liệu quá lớn khiến overfitting không phải vấn đề chính, còn dropout làm giảm hiệu năng và tăng thời gian huấn luyện. Dropout vẫn hữu ích khi **fine-tune** trên tập dữ liệu nhỏ (như SFT).

## 4.10. Prediction head và weight tying

Prediction head tuyến tính chiếu vector **d** chiều tại mỗi vị trí thành **V** logits. Với head không bias và **weight tying**, ma trận head dùng chung tham số với bảng token embedding E có kích thước **[V, d]** (\(Z=HE^{\mathsf{T}}\)).

Weight tying là lựa chọn của GPT-2. Các LLM hiện đại như LLaMA, PaLM, Mistral dùng **Untied Embeddings** – ma trận ở prediction head độc lập với bảng token embedding – vì vocabulary hiện nay rất lớn và việc tách rời giúp mô hình linh hoạt hơn trong việc học biểu diễn đầu ra.

## 4.11. Đếm số tham số

Xét block dùng **RMSNorm** (chỉ có scale, không bias) và **SwiGLU** (3 ma trận). Các phép chiếu attention dạng **d → d** có bias.

| Thành phần mỗi block | Trọng số | Bias và tham số chuẩn hóa |
|---|---:|---:|
| Bốn phép chiếu Q, K, V và đầu ra | 4d² | 4d |
| Ba lớp Linear của SwiGLU (d → m, d → m, m → d) | 3dm | 2m + d |
| Hai RMSNorm | 0 | 2d |
| **Tổng** | **4d² + 3dm** | **6d + 2m** |

$$
P_{\mathrm{block}}=4d^2+3dm+6d+2m
$$

Với từ vựng **V**, tối đa **C** vị trí (RoPE không có bảng vị trí học được), **L** block, RMSNorm cuối và head không weight tying:
$$
P_{\mathrm{total}}=Vd+LP_{\mathrm{block}}+d
$$

## 4.12. FlashAttention: Tối ưu hóa phần cứng

Các phân tích ở trên mô tả attention ở mức toán học. Trong thực tế, khi huấn luyện LLM với context dài, ma trận attention **[T, T]** quá lớn để lưu trong bộ nhớ GPU (HBM), và việc đọc/ghi liên tục giữa HBM và SRAM trở thành nút thắt cổ chai.

**FlashAttention** không thay đổi kết quả toán học của attention, mà thay đổi **cách tính toán**: chia ma trận attention thành các khối nhỏ, tính softmax từng phần (tiling) và kết hợp lại, giữ dữ liệu trung gian trong SRAM tốc độ cao thay vì ghi ra HBM. Kết quả là FlashAttention giảm mạnh bộ nhớ tiêu thụ và tăng tốc độ tính toán, cho phép huấn luyện với context cực dài. Đây là lý do các LLM hiện đại có thể xử lý hàng trăm nghìn token.

**Tóm tắt chương 4.** Chương này đã trình bày kiến trúc decoder-only từ nền tảng (Q/K/V, attention, causal mask) đến những thay đổi cốt lõi của thế hệ LLM hiện đại: **RMSNorm** thay LayerNorm, **RoPE** thay absolute positional embedding, **SwiGLU** thay FFN 2 lớp, **GQA** thay MHA để giảm KV Cache, và **FlashAttention** để tối ưu phần cứng. Những thay đổi này giải thích vì sao các LLM như LLaMA, Mistral, Qwen có thể huấn luyện và suy luận ở quy mô hàng trăm tỷ tham số.

[transformer]: https://arxiv.org/html/1706.03762
[rmsnorm]: https://arxiv.org/abs/1910.07467
[rope]: https://arxiv.org/abs/2104.09864
[swiglu]: https://arxiv.org/abs/2002.05202
[gqa]: https://arxiv.org/abs/2305.13245
[flashattention]: https://arxiv.org/abs/2205.14135
[preln]: https://proceedings.mlr.press/v119/xiong20b.html
[gpt2]: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
[llama]: https://arxiv.org/abs/2302.13971
