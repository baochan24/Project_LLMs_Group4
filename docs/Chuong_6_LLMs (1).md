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
