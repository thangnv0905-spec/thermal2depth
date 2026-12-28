# MỞ ĐẦU

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

## 1. Đặt vấn đề

Robot di động và thiết bị bay không người lái (UAV) ngày càng được dùng trong những nhiệm vụ mà con người khó hoặc
không an toàn khi tiếp cận: tìm kiếm cứu nạn trong toà nhà đổ sập, chữa cháy, kiểm tra hầm mỏ và đường ống, tuần tra
ban đêm. Để tự hành, thiết bị phải **biết mình đang ở đâu** và **cảm nhận được không gian ba chiều xung quanh**. Phần
lớn hệ thống hiện nay dựa vào camera màu (RGB) cho việc này, vì camera rẻ, nhẹ và cho nhiều thông tin.

Tuy nhiên, chính những môi trường cần robot nhất lại là nơi camera màu thất bại: trong bóng tối, trong khói hoặc bụi,
khi ánh sáng thay đổi đột ngột. LiDAR không phụ thuộc ánh sáng nhưng nặng, đắt, tiêu tốn năng lượng, và cũng suy giảm
trong khói dày. **Camera nhiệt hồng ngoại sóng dài** là một lựa chọn hấp dẫn: nó thu bức xạ nhiệt do chính các vật phát
ra nên hoạt động được trong bóng tối hoàn toàn, nhìn xuyên khói tốt hơn, trong khi kích thước và khối lượng tương đương
một camera thông thường.

Loại camera nhiệt phù hợp với UAV và robot nhỏ là camera **non-radiometric** giá rẻ. Ảnh của loại camera này lại khó
dùng cho thị giác máy: giá trị pixel không ứng với nhiệt độ tuyệt đối, camera tự co giãn độ tương phản theo nội dung
cảnh (AGC) khiến cùng một bề mặt đổi độ sáng giữa các frame, ảnh định kỳ đứng hình khi camera tự hiệu chỉnh (NUC), và
cảnh trong nhà có rất ít kết cấu. Các thuật toán định vị thị giác truyền thống, vốn dựa vào điểm đặc trưng và giả thiết
độ sáng không đổi, hoạt động kém trên loại ảnh này.

Một hướng giải quyết là dùng học sâu để **ước lượng độ sâu trực tiếp từ một ảnh nhiệt**. Nếu có độ sâu, mỗi pixel trở
thành một điểm 3D: robot có thể nhận biết vật cản, dựng bản đồ, và định vị bằng hình học thay vì bằng độ sáng ảnh. Công
trình của Şahin et al. (arXiv 2603.14998) đề xuất một mạng nhẹ theo hướng này cho camera nhiệt non-radiometric trong nhà,
gồm khối tiền xử lý học được T-RefNet, encoder EfficientNet-B0 và khối hồi quy kiểu Liquid/reservoir ở đáy mạng, và
báo cáo độ chính xác cao hơn rõ rệt so với các mô hình nền tảng huấn luyện trên ảnh màu.

Từ công trình này nảy sinh ba câu hỏi mà đồ án tìm cách trả lời:

1. Kết quả của bài báo có **tái tạo được** hay không, và mô hình thực sự tốt hơn các mô hình nền tảng tới mức nào khi
   đánh giá trong cùng điều kiện?
2. Mô hình có thể đưa vào một **hệ thống robot chạy theo luồng** (ROS 2) để quan sát và sử dụng hay không?
3. Độ sâu dự đoán có **đủ chính xác về hình học để định vị camera** hay không, khi không dùng tới đặc trưng ảnh?

## 2. Mục tiêu đồ án

1. **Tái tạo và đánh giá lại** mô hình ước lượng độ sâu từ ảnh nhiệt của Şahin et al. (T-RefNet + EfficientNet-B0 +
   khối hồi quy Liquid): xác định giao thức đánh giá, tái tạo Bảng II của bài báo và so sánh với ZoeDepth, Depth
   Anything V2 trong cùng điều kiện.
2. **Xây dựng hệ thống mô phỏng trên ROS 2**: phát lại dữ liệu ghi sẵn, suy luận độ sâu theo luồng, sinh point cloud,
   hiển thị ảnh độ sâu, bản đồ sai số và quỹ đạo trên RViz2.
3. **Xây dựng visual odometry** chỉ dựa trên độ sâu dự đoán (đăng ký point cloud bằng ICP) và đánh giá quỹ đạo với hệ
   motion-capture VICON.
4. **Thử cải thiện mạng cho bài toán định vị** bằng tinh chỉnh theo ràng buộc hình học, và phân tích kết quả.

## 3. Đối tượng và phạm vi nghiên cứu

- **Đối tượng:** ảnh từ camera nhiệt LWIR non-radiometric trong môi trường trong nhà; mô hình ước lượng độ sâu đơn ảnh
  của bài báo gốc; thuật toán odometry dựa trên point cloud.
- **Dữ liệu:** bộ dữ liệu công khai của bài báo gốc gồm 24 chuỗi ghi trong nhà, có ảnh nhiệt, độ sâu thật căn theo ảnh
  nhiệt và quỹ đạo VICON.
- **Phạm vi:**
  - dùng dữ liệu ghi sẵn, hệ thống chạy trên máy tính (GPU Quadro M1200 4 GB), không thử nghiệm trên UAV hoặc robot thật;
  - dùng trọng số mô hình đã huấn luyện của bài báo, không huấn luyện lại từ đầu; chỉ tinh chỉnh ngắn;
  - odometry chưa có đóng vòng và tối ưu đồ thị pose.

## 4. Phương pháp nghiên cứu

- **Nghiên cứu lý thuyết:** tìm hiểu camera nhiệt, các phương pháp ước lượng độ sâu đơn ảnh, mạng hồi quy, đăng ký point
  cloud và các chỉ số đánh giá.
- **Thực nghiệm:** cài đặt lại toàn bộ quy trình suy luận và đánh giá, đo đạc trên tập kiểm tra và kiểm định của bộ dữ
  liệu; chạy lại các mô hình so sánh trong cùng điều kiện; dùng độ sâu thật làm **cận trên** để tách sai số do mạng với
  sai số do thuật toán định vị.
- **Xây dựng hệ thống:** phát triển gói ROS 2 và các công cụ đánh giá offline bằng Python, PyTorch và Open3D.

## 5. Đóng góp chính

1. **Tái tạo được Bảng II** của bài báo: AbsRel 0,080 / RMSE 0,420 / δ<1,25 = 0,921 trên 8891 frame, sai lệch dưới
   0,005 AbsRel so với công bố; xác định giao thức chấm và chỉ ra rằng một chuỗi kiểm tra (zoom_semi_bright) cũng nằm
   trong tập huấn luyện – bỏ chuỗi này, AbsRel tăng lên 0,187.
2. **So sánh lại với mô hình nền tảng** trong cùng điều kiện: mô hình nhẹ (4,6 triệu tham số) chính xác hơn ZoeDepth
   (344 triệu) và Depth Anything V2 khoảng 4 lần về AbsRel, và nhanh hơn ZoeDepth khoảng 10 lần.
3. **Hệ thống ROS 2 `thermal_depth_sim`** chạy theo luồng: ảnh nhiệt, độ sâu, sai số, point cloud, quỹ đạo thật và quỹ
   đạo ước lượng hiển thị đồng thời trên RViz2, đạt khoảng 10,8 FPS nhờ cache encoder.
4. **Visual odometry dựa trên hình học** từ độ sâu dự đoán (ICP point-to-plane với bản đồ cục bộ, nhiều giả thiết khởi
   tạo, kiểm tra chấp nhận và tự khởi động lại), đánh giá trên 15 chuỗi có VICON: ATE trung bình theo đoạn 0,64 m, so
   với 0,42 m khi dùng độ sâu thật – cho thấy khoảng 1/3 sai số đến từ chất lượng độ sâu, phần còn lại do
   thuật toán chưa có đóng vòng.
5. **Phân tích tinh chỉnh hình học:** tinh chỉnh giảm sai số trên các chuỗi huấn luyện còn lại nhưng không cải thiện
   trên các chuỗi dùng để tinh chỉnh và chuỗi giữ lại – kết quả âm được báo cáo trung thực, cùng nguyên nhân khả dĩ.

## 6. Bố cục báo cáo

Ngoài phần Mở đầu và Kết luận, báo cáo gồm bốn chương:

- **Chương 1 – Tổng quan:** camera nhiệt và các khó khăn của ảnh nhiệt; ước lượng độ sâu đơn ảnh trên ảnh màu và ảnh
  nhiệt; định vị thị giác với camera nhiệt; khoảng trống mà đồ án hướng tới.
- **Chương 2 – Cơ sở lý thuyết:** mạng tích chập encoder–decoder, mạng hồi quy và Liquid Time-Constant, T-RefNet, hàm
  mất mát và chỉ số đánh giá độ sâu; hình học camera, đăng ký point cloud (ICP), chỉ số đánh giá quỹ đạo; ROS 2.
- **Chương 3 – Thiết kế và xây dựng hệ thống:** kiến trúc tổng thể, dữ liệu, mạng ước lượng độ sâu, gói ROS 2, thuật
  toán visual odometry, công cụ đánh giá và thiết kế thử nghiệm tinh chỉnh.
- **Chương 4 – Thực nghiệm và đánh giá:** tái tạo Bảng II, so sánh với mô hình nền tảng, kết quả hệ thống ROS 2, kết
  quả odometry và tinh chỉnh, so sánh với bài báo gốc.

Cuối báo cáo là danh mục tài liệu tham khảo và phụ lục hướng dẫn cài đặt, chạy hệ thống.
