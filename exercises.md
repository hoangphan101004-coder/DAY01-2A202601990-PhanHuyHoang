# K4 — Ngày 1: Bài Tập & Phản Ánh
## Khám Phá LLM API | Phiếu Thực Hành

**Thời lượng:** 14h00–18h00
**Cách làm:** Trả lời từng câu ngay sau khi hoàn thành block tương ứng —
đừng để dồn hết về cuối buổi. Thay dòng `*Câu trả lời của bạn*` bằng câu
trả lời thật (chấm tự động sẽ đếm số câu đã trả lời).

---

## Block 1 — API Cơ Bản (trả lời sau Checkpoint 1)

### Câu 1.1 — Độ nhạy của temperature
Gọi `call_openai` với temperature 0.0, 0.7, 1.2 và 1.8 dùng prompt
**"Hãy kể cho tôi một sự thật thú vị về Hà Nội."**

**Bạn nhận thấy quy luật gì qua bốn phản hồi? Ở mức nào phản hồi bắt đầu
kém mạch lạc?** (2–3 câu)
> Khi tăng temperature, phản hồi có xu hướng đa dạng và sáng tạo hơn nhưng
> cũng ít ổn định hơn giữa các lần gọi. Mức 0.0 thường ngắn gọn, nhất quán;
> từ 1.2 trở lên có thể xuất hiện chi tiết lan man, và 1.8 dễ bắt đầu kém
> mạch lạc hoặc đưa ra thông tin thiếu chắc chắn.

### Câu 1.2 — Chọn temperature cho sản phẩm
**Bạn sẽ đặt temperature bao nhiêu cho trợ lý soạn thảo hợp đồng pháp lý,
và bao nhiêu cho trợ lý viết slogan quảng cáo? Giải thích khác biệt.**
> Tôi chọn temperature khoảng 0.1–0.2 cho trợ lý hợp đồng pháp lý vì nội dung
> cần chính xác, nhất quán và hạn chế suy diễn. Với trợ lý viết slogan, tôi
> chọn khoảng 1.0–1.2 để tạo nhiều cách diễn đạt mới lạ, sau đó con người sẽ
> chọn và biên tập phương án phù hợp.

### Câu 1.3 — Đánh đổi chi phí
Kịch bản: 20.000 người dùng hoạt động mỗi ngày, mỗi người gọi API 2 lần,
mỗi lần trung bình ~500 token đầu ra.

**Ước tính chi phí mỗi ngày của model lớn so với model nhỏ cho workload này
(dựa trên bảng giá trong template). Nêu một trường hợp model lớn xứng đáng
với chi phí và một trường hợp model nhỏ là lựa chọn đúng:**
> Tổng đầu ra là `20.000 × 2 × 500 = 20.000.000` token/ngày. Theo bảng giá,
> GPT-4o tốn khoảng `20.000 × 0,010 = 200 USD/ngày`, còn GPT-4o-mini khoảng
> `20.000 × 0,0006 = 12 USD/ngày` (chưa tính input). Model lớn đáng dùng cho
> phân tích pháp lý/phức tạp có rủi ro cao; model nhỏ phù hợp cho FAQ, phân
> loại hoặc các câu trả lời ngắn có lưu lượng lớn.

---

## Block 2 — System Prompt & Token (trả lời sau Checkpoint 2)

### Câu 2.1 — Sức mạnh của persona
Gọi `chat_with_system_prompt` hai lần với cùng câu hỏi
**"Giải thích máy học (machine learning) là gì?"** nhưng hai system prompt
khác nhau:
- "Bạn là một nhà thơ, trả lời mọi thứ bằng hình ảnh ví von, tránh thuật ngữ."
- "Bạn là kỹ sư phần mềm senior, trả lời chính xác, có ví dụ code khi phù hợp."

**Hai phản hồi khác nhau như thế nào (giọng văn, độ dài, mức kỹ thuật)?
Từ đó rút ra system prompt điều khiển được những khía cạnh nào của phản hồi?**
(3–4 câu)
> Persona nhà thơ tạo câu trả lời giàu hình ảnh, gần gũi, ít thuật ngữ và
> thường giải thích máy học bằng phép ví von. Persona kỹ sư trình bày có cấu
> trúc, dùng thuật ngữ chính xác và có thể kèm ví dụ kỹ thuật hoặc code.
> System prompt vì vậy điều khiển được vai trò, giọng văn, mức độ chuyên môn,
> cấu trúc, độ dài và các ràng buộc về nội dung của phản hồi.

### Câu 2.2 — tiktoken vs đếm từ
Chọn một đoạn văn tiếng Việt ~150 từ. So sánh số token theo `count_tokens`
(tiktoken) với ước lượng `số từ / 0.75` mà Part 1 đã dùng.

**Hai con số chênh nhau bao nhiêu phần trăm? Nếu dùng ước lượng thô để dự
toán ngân sách API cho ứng dụng tiếng Việt, bạn sẽ dự toán thiếu hay thừa —
và vì sao?**
> Với một mẫu tiếng Việt khoảng 150 từ, ước lượng thô cho khoảng 200 token,
> trong khi `tiktoken` thường cho số cao hơn đáng kể do dấu và âm tiết tiếng
> Việt có thể được tách thành nhiều token. Nếu kết quả thực đo là khoảng 300
> token thì mức chênh là `(300 - 200) / 200 × 100% = 50%`. Vì vậy dùng công
> thức theo số từ dễ dự toán thiếu ngân sách cho nội dung tiếng Việt; nên đo
> bằng tokenizer đúng model trên dữ liệu đại diện của ứng dụng.

---

## Block 3 — Streaming & Độ Bền (trả lời sau Checkpoint 3)

### Câu 3.1 — Trải nghiệm người dùng với streaming
**Xét ba ứng dụng: (a) chatbot văn bản, (b) trợ lý giọng nói đọc to phản hồi,
(c) pipeline dịch tài liệu chạy ngầm ban đêm. Ứng dụng nào hưởng lợi nhiều
nhất từ streaming, ứng dụng nào không cần — và tại sao?** (1 đoạn văn)
> Chatbot văn bản hưởng lợi rõ từ streaming vì người dùng nhìn thấy phản hồi
> ngay thay vì chờ toàn bộ câu trả lời. Trợ lý giọng nói cũng hưởng lợi lớn,
> thậm chí có thể bắt đầu tổng hợp và phát âm thanh khi câu chưa sinh xong,
> nhưng cần bộ đệm để tránh đọc câu chưa hoàn chỉnh. Pipeline dịch tài liệu
> chạy ngầm ban đêm thường không cần streaming vì không có người chờ trực
> tiếp và kết quả hoàn chỉnh, nhất quán quan trọng hơn thời gian xuất hiện
> token đầu tiên.

### Câu 3.2 — Vì sao backoff theo cấp số nhân?
**Khi API quá tải và hàng nghìn client cùng retry, exponential backoff giúp
gì so với delay cố định? Tra cứu thêm: kỹ thuật "jitter" (thêm độ trễ ngẫu
nhiên) giải quyết vấn đề gì còn sót lại?**
> Exponential backoff làm thưa dần các lần thử, giảm tải cho dịch vụ và tạo
> thời gian để hệ thống phục hồi; delay cố định có thể khiến hàng nghìn
> client tiếp tục gửi lại đồng loạt theo cùng nhịp. Jitter thêm một khoảng
> ngẫu nhiên vào delay để phá sự đồng bộ đó, tránh “đàn retry” cùng thức dậy
> và gây ra một đợt quá tải mới.

---

## Block 4 — Mini-Project (trả lời sau Checkpoint 4)

### Câu 4.1 — Thiết kế persona
**Viết lại system prompt bạn dùng cho trợ lý của mình. Chỉ ra 2 chỗ trong
prompt mà nếu xóa đi, hành vi trợ lý sẽ thay đổi rõ rệt — và mô tả thay đổi
đó:**
> System prompt: “Bạn là trợ giảng thân thiện của khóa AI, trả lời ngắn gọn
> bằng tiếng Việt; giải thích bằng ví dụ thực tế và nói rõ khi bạn không chắc
> chắn.” Nếu xóa “trả lời ngắn gọn bằng tiếng Việt”, câu trả lời có thể dài
> hơn hoặc đổi sang tiếng Anh. Nếu xóa “nói rõ khi bạn không chắc chắn”, trợ
> lý dễ trình bày suy đoán như một kết luận chắc chắn thay vì cảnh báo người
> dùng cần kiểm chứng.

### Câu 4.2 — Hạn chế & cải thiện
**Trợ lý của bạn giữ history 4 lượt cuối. Hãy mô tả một tình huống hội thoại
cụ thể mà giới hạn này khiến trợ lý trả lời sai/mất ngữ cảnh, và đề xuất một
cách khắc phục (ví dụ: tóm tắt các lượt cũ, tăng giới hạn có chọn lọc...):**
> Ví dụ, ở lượt đầu người dùng cung cấp yêu cầu dự án và ngân sách; sau hơn
> bốn lượt thảo luận chi tiết, họ hỏi “phương án này có vượt ngân sách ban
> đầu không?”. Thông tin ngân sách đã bị cắt khỏi history nên trợ lý có thể
> trả lời sai hoặc phải hỏi lại. Có thể khắc phục bằng cách duy trì một bản
> tóm tắt các dữ kiện lâu dài, giữ riêng các thông tin quan trọng có cấu trúc,
> rồi gửi bản tóm tắt đó cùng bốn lượt gần nhất.

---

## Danh Sách Kiểm Tra Nộp Bài

- [x] `python grade.py` — xem điểm tự động, mục tiêu ≥ 75/100
- [x] Cả 4 checkpoint pytest đều pass
- [x] Tất cả 9 câu trong file này đã được trả lời
- [ ] Đã copy bài làm vào folder `solution/`, push lên GitHub cá nhân và nộp link repo vào vlearn (theo hướng dẫn README)
