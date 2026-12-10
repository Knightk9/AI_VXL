# 1. Đánh giá cac Repo về air-writing
<sub> Cập nhật: 2026-11-28 • Mục tiêu: Chọn pipeline Air-Writing '{9, 0, 2, 4}' </sub>

# 1. Lưu bằng PNG-> file ảnh 2D
## 1. air-draw
+ link: https://github.com/Abhiramrushi/air-draw
+ Abstract: Sử dụng hand-getture để nhận diện các kí tự các bàn tay, ưu tiên ngón trỏ để viết các nét trên không khí
+ Ưu điểm: 
    1. gọn, nhẹ, ít tác vụ gây nhiễu
    2. viết các nét liền với nhau do track theo id
    3. Không cần phải tắt Window Security để sử dụng
+ Nhược điểm: 
    1. Các hand-gesture có quá ít delay -> có thể lỡ xóa khi chưa vẽ xong. 
    2. Ngoài ra cơ chế đặt bút, hạ bút không rõ ràng.
## 2. virtual-painter:
+ link: https://github.com/sayyedrabeeh/virtual-painter
+ Abstract : Hơi khó hiểu, không có các nét vẽ để di chuyển theo ngón trỏ -> bỏ

## 3. AI-Virtual-Painter
+ link: https://github.com/hanessn1/AI-Virtual-Painter
+ Abstract : Sử dụng 1 tay dùng hand-gesture để điều khiển để xóa , 1 tay di chuyển để vẻ
+ Ưu điểm:
    1. Giari quyết được bài toán nhấc,đặt bút
+ Nhược điểm:
    1. Track theo Frame nên nét không liền được với nhau
    2. Việc track hand-gesture làm không được triệt để nên mỗi khi không detect được bàn tay là không thể lưu các quỹ đạo.

## 4. Air-Canvas-with-ML
+ link: https://github.com/infoaryan/Air-Canvas-with-ML
+ Abstract : Giong voi air-draw , nhung don gian hon

## 5. Air-Draw-Classifier
+ link: https://github.com/MustafaBasit521/Air_Draw_Classifier
+ Abstract: Phu hop voi bai toan hien nay nhung co van de la no khong cho toi xem duoc truc tiep offline qua camera nen chua test duoc gi nhieu
+ Uu diem:
    1. Lam tron goi
    2. Co Readme day du

+ Nhuoc diem:
    1. Chua test duoc gi, co phai modify lai bai toan
    
## Kết luận: 
    1. Phải delay cho các tác vụ khác như xoa or nhấc, hạ bút để model không bị nhầm
    2. Track theo id hiệu quả hơn track theo frame
    3. Index Finger phải được thể hiện rõ ràng. 
    4. Khi xuất ra input để detect, nên detect ra được phông đen giúp model detect Digit detect nhanh hơn.
    5.Upgrade(giả thuyết của tôi): Việc nhất bút có thể thực hiện được hoặc tối ưu hơn nếu có một mặt pharnwgr ảo 3D ở phía trước người sử dụng khoảng 20 cm. Có thể sử dụng Depthmap.
