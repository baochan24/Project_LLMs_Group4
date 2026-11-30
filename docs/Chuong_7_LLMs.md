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

### 7.7.2. Kết quả dự đoán token trên toàn validation

Hai model đều chấm đúng 111.539 target bằng cùng chunk policy. Accuracy trong bảng là **next-character accuracy**, không phải answer-level accuracy.

| Chỉ số | Baseline — step 900 | Sau huấn luyện bổ sung |
|---|---:|---:|
| Loss | 2,409205 | 1,940076 |
| Perplexity | 11,125114 | 6,959282 |
| Next-token accuracy (%) | 29,364617 | 42,710621 |
| Target dự đoán đúng | 32753 / 111539 | 47639 / 111539 |

Accuracy thay đổi **13,3460 điểm phần trăm**. Loss thay đổi từ 2,4092 sang 1,9401; đây là kết quả đo, không phải quy đổi từ chỉ số khác.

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
