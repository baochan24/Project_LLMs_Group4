Kiểm chứng implementation và trạng thái thực nghiệm
Tài liệu này tách biệt kiểm thử phần mềm khỏi kết quả thực nghiệm mô hình. Một kiểm thử chạy thành công không tự chứng minh mô hình sinh văn bản có chất lượng tốt.
1. Môi trường được ghi nhận trong các lần chạy
1.1. Môi trường của bộ output đang lưu trong repository
Thông tin lấy từ outputs/environment.json:
- Hệ điều hành: Windows 11 (Windows-11-10.0.26200-SP0).
- Python: 3.13.7.
- PyTorch: 2.15.0+cpu.
- Thiết bị: CPU.
outputs/environment.json được ghi bởi src/train.py khi bắt đầu một lượt train. Vì vậy, đây là thông tin môi trường gắn với lần chạy tạo output train tương ứng trong thư mục outputs.
1.2. Biên bản smoke test trước đó
Biên bản kiểm chứng trước đây ghi nhận một lượt chạy riêng với:
- Python 3.12.14 trên Linux CPU.
- PyTorch 2.15.0+cpu.
- Transformers 4.57.6.
- Matplotlib 3.10.8 và pytest 9.2.0.
Lượt chạy này thực hiện smoke test 3 optimizer steps. Không được xem các con số của smoke test 3 steps là kết quả của lượt train 1000 steps ở mục 2. Repository hiện không lưu mã lần chạy hoặc checksum checkpoint để chứng minh các output ở mọi thư mục đều được tạo trong cùng một lượt chạy.
2. Output thực nghiệm hiện có trong repository
2.1. Q1 – Quá trình huấn luyện
File outputs/metrics/training.csv có 11 mốc: step 0, 100, ..., 1000. Mỗi mốc đánh giá train và validation trên 4.096 target tokens (validation_tokens = 4096), do đó đây là kết quả đánh giá prefix giới hạn, không phải đánh giá toàn bộ validation set.

Các mốc chính:
Mốc	Train eval loss	Validation loss	Validation PPL
0	4.182068	4.190625	66.064074
100	2.671153	2.677279	14.545464
500	2.491099	2.498260	12.161314
900	2.440160	2.422787	11.277247
1000	2.424880	2.423902	11.289830


Trong các mốc được lưu, validation loss thấp nhất xuất hiện tại step 900 (2.422787; PPL 11.277247). Đây chỉ là mốc thấp nhất trong bảng CSV, không thay thế cho đánh giá full validation.

Biểu đồ tương ứng: outputs/figures/loss.png.

Giới hạn: Trong bản repository này không có outputs/metrics/validation.json hoặc file tương đương thể hiện kết quả đánh giá full validation cho checkpoint của lượt train 1000 steps. Cần chạy scripts.evaluate với đúng checkpoint và lưu lại kết quả trước khi báo cáo kết quả full validation.
2.2. Q2 – Chiến lược sinh văn bản của Custom Transformer
File outputs/samples/q2_custom.json có 18 mẫu, gồm 6 thiết lập × 3 seed (42, 43, 44):
- Greedy.
- Sampling cơ sở.
- Temperature 0.7.
- Temperature 1.3.
- Top-k = 10.
- Top-p = 0.9.
Các mẫu cho thấy chiến lược giải mã làm thay đổi đầu ra, nhưng nhiều chuỗi vẫn khó đọc hoặc lặp. Đây hiện là bằng chứng định tính; repository chưa có bảng metric định lượng để kết luận cấu hình nào tốt nhất.
2.3. Q3 – So sánh với GPT-2 pretrained
- outputs/samples/q3_comparison.json: 3 cặp đầu ra Custom Transformer/GPT-2.
- outputs/samples/q3_extended.json: 9 đầu ra GPT-2 với các thiết lập/seed mở rộng.
Đây là so sánh định tính trên mẫu sinh. Hai mô hình sử dụng tokenizer và quy mô khác nhau; không so sánh trực tiếp perplexity giữa hai mô hình. Cần tránh kết luận GPT-2 hiểu prompt tốt hơn chỉ dựa trên độ trôi chảy của một vài mẫu.
2.4. Mẫu trước và sau huấn luyện
- outputs/samples/before_train.json.
- outputs/samples/after_train.json.
Hai file dùng cấu hình generation không hoàn toàn đồng nhất (số token sinh lần lượt là 100 và 200 theo metadata), do đó chỉ nên dùng làm ví dụ minh họa diễn tiến, không phải phép so sánh định lượng có kiểm soát.
3. Kiểm thử tự động
3.1. Kết quả được ghi trong biên bản trước
Biên bản kiểm chứng cũ ghi nhận python -m pytest -q: 6 passed. Đây là kết quả ở lần kiểm thử trước, không đại diện cho số test hiện có trong bản ZIP.
3.2. Rà soát độc lập trên bản ZIP hiện tại
Trong lần rà soát bản ZIP này, lệnh pytest -q chạy thành công:
- Kết quả: 34 passed.
- Python: 3.13.5.
- PyTorch: 2.10.0+cpu.
- pytest: 9.0.2.
- Thiết bị của môi trường rà soát: CPU.
Đây là kết quả kiểm thử độc lập trong môi trường rà soát, không phải môi trường được ghi trong outputs/environment.json và không thay thế việc chạy lại trên máy/môi trường chính thức của nhóm.

Các nhóm test hiện có bao gồm attention, model, data và training/checkpoint/resume. Cần bổ sung test riêng cho các nhánh generation (temperature, top-k, top-p, greedy/sampling) và pretrained inference để tăng độ bao phủ các chức năng thực nghiệm.
4. Những việc còn cần thực hiện
1. Chạy full validation trên đúng checkpoint của lượt train 1000 steps và lưu kết quả riêng, ghi rõ checkpoint, số target tokens và cấu hình.
2. Xác nhận checkpoint nào đã được dùng để tạo after_train.json, q2_custom.json và q3_comparison.json; hiện checkpoint không được đính kèm trong repository.
3. Bổ sung metric định lượng phù hợp cho Q2 nếu nhóm muốn xếp hạng cấu hình; nếu chỉ phân tích định tính thì cần nói rõ giới hạn này trong báo cáo.
4. Bổ sung tiêu chí/rubric nhất quán khi nhận xét Q3; không chỉ dựa vào cảm nhận độ trôi chảy.
5. Bổ sung unit test cho các chiến lược generation và pretrained inference.
6. Khi cập nhật tài liệu, tiếp tục ghi riêng từng môi trường và từng lượt chạy; không trộn smoke test 3 steps với training 1000 steps.
5. Quy tắc báo cáo
- Phân biệt rõ smoke test, prefix evaluation và full validation.
- Ghi hardware, phiên bản thư viện, checksum dataset, cấu hình, step và checkpoint cho từng lượt chạy.
- Không suy luận chất lượng mô hình chỉ từ việc loss giảm hoặc test phần mềm pass.
- Không điền số liệu không được tạo ra bởi một lần chạy có thể truy xuất.
