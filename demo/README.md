# Demo thuyết trình Nhóm 4

Chạy từ thư mục `Project_LLMs_Group4`:

```powershell
python demo/server.py
```

Mở **http://127.0.0.1:8765** trong trình duyệt. Dừng server bằng Ctrl+C.
Có thể chọn cổng khác: `python demo/server.py 8766`.

Không cần cài frontend framework hay thư viện Python mới: chỉ dùng PyTorch đã có và Python standard library. Không sửa mã nguồn, checkpoint hoặc kết quả cũ. Server chỉ lắng nghe trên máy local.

## Kịch bản thuyết trình (3–5 phút)

1. **Chạy model trực tiếp:** giữ prompt `ROMEO:`, sampling, temperature 0.8, seed 42. Chạy và quan sát ký tự cùng xác suất top 5 ở mỗi bước. Đây là inference thật trên CPU từ `best.pt`, không phải văn bản mẫu hoặc hiệu ứng gõ giả.
2. Chạy lại với cùng seed để minh họa khả năng tái lập; đổi seed để thấy sampling tạo kết quả khác. Đổi sang greedy để quan sát xu hướng lặp. Greedy không dùng temperature/top-k/top-p.
3. **Quá trình học:** xem train/validation loss và ví dụ trước/sau. Những mục này đọc từ file thực nghiệm có sẵn, không huấn luyện lại.
4. **Đối chiếu GPT-2:** chọn một bản ghi Q3 để đặt hai đầu ra cạnh nhau. Mục này dùng kết quả đã lưu, không chạy GPT-2 trực tiếp. Không so perplexity giữa tokenizer khác nhau hoặc suy luận rằng mọi khác biệt chỉ do số tham số.
5. Nhấn **Trình chiếu** hoặc F11 để bật toàn màn hình.

Model tự xây dự đoán **từng ký tự**, có vocabulary giới hạn và context 128. Đây là mô hình nhỏ minh họa Transformer, không phải chatbot instruction-tuned; kết quả có thể lặp hoặc thiếu nghĩa. Prompt tiếng Việt có dấu có thể tạo `<UNK>`.

`server.py` dùng lại `src.train.load_checkpoint` và `src.generate.filter_logits`. Vòng inference bổ sung trong demo để truyền từng ký tự và xác suất tới trình duyệt; logic chọn token giữ như `src.generate.generate`. Một lượt inference được chạy tại một thời điểm. Nút dừng ngắt kết nối và server dừng khi ghi tiếp.
