# FJSSP · Điều độ bằng GA

Ứng dụng web Python để nhập dữ liệu FJSSP, chọn số đơn cho từng loại J, chỉnh tham số GA, lập lịch và xem báo cáo.

## Chức năng

- Chọn workbook Excel theo mẫu hoặc dùng bộ dữ liệu mẫu.
- Chọn các loại J có trong lần lập lịch và đặt số đơn cho mỗi loại.
- Chỉnh quần thể, tournament, elitism, số thế hệ, Pc, Pm OS, Pm MS và giới hạn dừng.
- Tự tạo ngẫu nhiên mỗi lần chạy; không cần nhập seed.
- Kết hợp Tabu để tinh chỉnh một số cá thể con tốt nhất mỗi thế hệ; có thể chỉnh số cá thể, độ dài bộ nhớ Tabu và số bước tìm kiếm.
- Xem lịch, bảng hoàn thành từng đơn, đồ thị hội tụ và Gantt setup/gia công theo máy.
- Tải kết quả thành Excel hoặc CSV.
- Giao diện sáng/tối; mỗi người dùng có phiên làm việc riêng.

Mã GA và tìm kiếm Tabu nằm trong `fjssp_ga.py`; mô hình dữ liệu nằm trong `fjssp_data.py`. Tabu cải thiện cá thể con trước khi tạo thế hệ tiếp theo, dùng chung bộ giải mã lịch và hàm mục tiêu Z.

## Chạy trên máy cá nhân

Cài Python 3.10 trở lên. Mở PowerShell tại thư mục này và chạy:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m streamlit run streamlit_app.py
```

Sau đó mở địa chỉ local mà Streamlit in ra trong cửa sổ lệnh.

## Đưa ứng dụng lên Streamlit Community Cloud

1. Đưa toàn bộ nội dung thư mục này vào một repository GitHub công khai.
2. Đăng nhập vào Streamlit Community Cloud bằng GitHub và chọn **Create app**.
3. Chọn repository vừa tạo, nhánh `main`, và file chính `streamlit_app.py`.
4. Chờ ứng dụng khởi động rồi sao chép đường dẫn `.streamlit.app` để chia sẻ.

Vì ứng dụng được đặt công khai để mọi người mở được bằng link, repository chứa mã nguồn cũng cần công khai. Không tải lên dữ liệu riêng tư hoặc thông tin đăng nhập. Các tệp Excel tải lên chỉ được dùng trong phiên làm việc hiện tại.
