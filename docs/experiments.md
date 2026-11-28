# Thực nghiệm

Chưa có kết quả nghiên cứu đầy đủ. Smoke test chỉ kiểm tra phần mềm.

## Q1
Chạy train, xem outputs/metrics/training.csv và loss.png.
Các cột train_eval_loss/validation_loss đo ở eval mode trên prefix cố định có giới hạn eval_tokens.
Đánh giá đầy đủ validation bằng scripts.evaluate; không trộn kết quả full với prefix mà không ghi rõ.
Nonoverlapping target windows: mọi target sau token đầu được tính đúng một lần; cửa sổ sau dùng token biên trước đó làm context đầu; giữ phần đuôi. Cách này không cung cấp context dài ở đầu mỗi chunk.

## Q2
Runner thay temperature hoặc top-k hoặc top-p từng yếu tố; seeds 42,43,44.
Greedy là mẫu đối chiếu riêng. Lưu prompt/checkpoint/config cùng output.

## Q3
Bật --with-pretrained để chạy GPT-2 thật. Có thể cần mạng và đủ RAM.
Đối chiếu định tính cùng prompt tiếng Anh; tokenizer và quy mô khác nhau. Không so PPL chéo.

## Biểu mẫu báo cáo
Ghi hardware, phiên bản, checksum dataset, step/checkpoint, NLL/PPL, hình, mẫu sinh và giới hạn.
Không điền số liệu giả định vào bảng kết quả.

## Đánh giá câu trả lời có đáp án tham chiếu

Q1 đo NLL/PPL trên chuỗi token. Để đánh giá đầu ra của một tác vụ, lưu mỗi câu trả lời thực tế và đáp án tương ứng thành một dòng JSONL UTF-8. Chạy riêng từng tác vụ và từng cấu hình trên cùng tập câu hỏi khi cần so sánh.

```json
{"prediction":"tích cực","reference":"Tích cực"}
{"prediction":"Tích cực","reference":"Tiêu cực"}
```

Hai dòng trên là dữ liệu minh họa định dạng. Điền đầu ra thực tế trước khi báo cáo kết quả.

```bash
python -m pip install -r requirements-response-eval.txt
python -m scripts.evaluate_responses --task classification --input responses.jsonl --output outputs/metrics/response_scores.json
```

Dùng `--task text` cho dịch, tóm tắt hoặc QA tự do. Mỗi dòng cần đúng một đáp án tham chiếu. Câu trả lời rỗng được tính điểm như một dự đoán. Các chỉ số dùng thang 0–100.

| Chỉ số | Cách tính |
|---|---|
| Accuracy | Với bài có nhãn cố định, tỷ lệ dự đoán đúng nhãn. So nhãn không phân biệt hoa thường. |
| Exact Match | Tỷ lệ chuỗi khớp hoàn toàn sau chuẩn hóa Unicode NFC và khoảng trắng. Giữ hoa thường và dấu câu. |
| Token-level F1 | F1 của độ trùng từ, tính cả số lần lặp rồi lấy trung bình theo câu. |
| BLEU | SacreBLEU cấp tập với tokenizer `intl`, báo kèm signature để tái lập. Phù hợp khi có bản dịch tham chiếu. |
| ROUGE-1/2/L | F1 theo từ đơn, cặp từ liền kề và dãy con chung dài nhất, lấy trung bình theo câu. |

F1 và ROUGE dùng token từ theo Unicode, giữ dấu tiếng Việt và bỏ qua hoa thường. Đây là quy tắc tách đơn giản, có thể tách một từ tiếng Việt nhiều âm tiết thành nhiều token. BLEU và ROUGE đo trùng khớp bề mặt. Khi cần đánh giá đúng nghĩa hoặc đúng sự thật, đối chiếu thêm với nguồn và tiêu chí tác vụ.

Với các mẫu Shakespeare của Q2/Q3, dùng các đoạn tiếp nối thật đã giữ riêng nếu muốn đo độ trùng tham chiếu. Giữ phần đánh giá định tính cho các câu tiếp nối hợp lệ có thể khác đáp án mẫu.
