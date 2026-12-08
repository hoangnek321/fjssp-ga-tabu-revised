# FJSSP · Lập lịch sản xuất nệm bằng GA–TS

Ứng dụng Streamlit để chọn dữ liệu và số đơn, chạy GA kết hợp Tabu Search, xem lịch theo máy và đánh giá độ dao động của kết quả theo seed.

## Chạy và xem kết quả

1. Chọn workbook Excel hoặc dữ liệu mẫu. Chọn số đơn và tham số GA–TS.
2. Bấm **Chạy một lần** để dùng một seed cố định hoặc để app tạo seed ngẫu nhiên. Bấm **Chạy nhiều seed** để chạy GA–TS một lượt cho mỗi seed trong danh sách, ví dụ `1, 2, 3, 4, 5`.
3. Trong **Lịch sử chạy GA–TS**, chọn cấu hình đã chạy. Các lượt có cùng workbook, số lượng đơn và tham số GA–TS được gom chung, kể cả khi chạy ở các lần bấm khác nhau. Biểu đồ hiển thị Z của từng lượt, đánh dấu Z thấp nhất và kẻ đường trung bình khi có ít nhất hai seed khác nhau.
4. Xem Z nhỏ nhất, trung bình, lớn nhất và độ lệch chuẩn mẫu. Nếu một seed được chạy lại, mọi lượt vẫn xuất hiện trong bảng và biểu đồ. Thống kê Z lấy lượt đầu tiên của mỗi seed trong cùng cấu hình.
5. Dùng **Chọn lượt để xem lịch và Gantt** để mở kết quả của lượt cũ, gồm đồ thị hội tụ, lịch theo máy, chi tiết đơn và file Excel/CSV riêng. Tổ hợp cùng seed, dữ liệu và cấu hình cho phép chạy lại cùng lịch.

**Tải Excel toàn bộ lịch sử** để lưu lại khi đóng phiên. Excel có các sheet `Runs`, `Summary`, `Schedule`, `Jobs` và `Convergence`. Cột `run_id` liên kết kết quả chi tiết với từng lượt. Cột `group_id` liên kết thống kê với cấu hình tương ứng.

Mô hình dữ liệu nằm trong `fjssp_data.py`. GA, tìm kiếm Tabu và giải mã lịch nằm trong `fjssp_ga.py`.

## Chạy trên máy cá nhân

Cài Python 3.10 trở lên. Mở PowerShell tại thư mục này và chạy:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Sau đó mở địa chỉ local mà Streamlit in ra trong cửa sổ lệnh.

## Đưa ứng dụng lên Streamlit Community Cloud

1. Đưa toàn bộ nội dung thư mục này vào một repository GitHub công khai.
2. Đăng nhập vào Streamlit Community Cloud bằng GitHub và chọn **Create app**.
3. Chọn repository vừa tạo, nhánh `main`, và file chính `streamlit_app.py`.
4. Chờ ứng dụng khởi động rồi sao chép đường dẫn `.streamlit.app` để chia sẻ.

Vì ứng dụng được đặt công khai để mọi người mở được bằng link, repository chứa mã nguồn cũng cần công khai. Không tải lên dữ liệu riêng tư hoặc thông tin đăng nhập. Các tệp Excel tải lên chỉ được dùng trong phiên làm việc hiện tại.
