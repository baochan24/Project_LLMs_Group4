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
