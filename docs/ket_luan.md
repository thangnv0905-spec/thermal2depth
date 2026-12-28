# KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

## 1. Kết luận

Đồ án đã nghiên cứu bài toán ước lượng độ sâu từ ảnh camera nhiệt non-radiometric giá rẻ và khả năng dùng độ sâu đó để
định vị camera, trên cơ sở công trình của Şahin et al. Đối chiếu với bốn mục tiêu đặt ra ở phần Mở đầu, các kết quả đạt
được như sau.

**Mục tiêu 1 – Tái tạo và đánh giá lại mô hình.**

- Đã cài đặt lại quy trình suy luận và đánh giá cho mạng T-RefNet + EfficientNet-B0 + khối Liquid (4,6 triệu tham số),
  xác định giao thức chấm và **tái tạo được Bảng II** của bài báo: AbsRel 0,080 / RMSE 0,420 / δ<1,25 = 0,921 trên
  8891 frame, so với 0,076 / 0,439 / 0,929 được công bố.
- Chạy lại ZoeDepth và Depth Anything V2 trong cùng điều kiện: mô hình nhẹ chính xác hơn khoảng 4 lần về AbsRel
  (0,080 so với 0,305 và 0,318), dự đoán trực tiếp độ sâu mét mà không cần căn tỉ lệ, và nhanh hơn ZoeDepth khoảng
  10 lần. Điều này xác nhận nhận định của bài báo rằng mô hình nền tảng ảnh màu không chuyển tốt sang ảnh nhiệt.
- Phát hiện chuỗi `zoom_semi_bright` xuất hiện ở cả tập huấn luyện và tập kiểm tra. Khi loại chuỗi này, AbsRel là
  0,187; trên tập kiểm định là 0,101. Đây là những con số phản ánh trung thực hơn khả năng khái quát của mô hình.

**Mục tiêu 2 – Hệ thống mô phỏng ROS 2.**

- Đã xây dựng gói `thermal_depth_sim`: phát lại chuỗi ảnh, suy luận độ sâu theo luồng, xuất ảnh độ sâu, bản đồ sai số,
  point cloud, quỹ đạo VICON và quỹ đạo ước lượng, hiển thị đồng thời trên RViz2.
- Bộ nhớ đệm đặc trưng encoder giúp hệ thống đạt khoảng 10,8 FPS trên GPU 4 GB (so với 5,6 FPS khi không dùng bộ nhớ đệm) mà không đổi
  kết quả; hệ thống được kiểm chứng bằng 19 bài kiểm thử tự động.

**Mục tiêu 3 – Visual odometry từ độ sâu dự đoán.**

- Đã xây dựng odometry chỉ dựa trên hình học: ICP point-to-plane hai mức thô–tinh với hàm mất mát Tukey, bản đồ cục bộ
  3 keyframe, nhiều giả thiết khởi tạo, kiểm tra chấp nhận theo độ khớp và độ lớn bước, tự dựng lại bản đồ khi thất bại
  liên tiếp; kèm hiệu chuẩn tay–mắt giữa camera và marker VICON.
- Trên 15 chuỗi có VICON, ATE theo đoạn trung bình 0,64 m, 0,16–0,28 m ở các chuỗi thuận lợi – nằm trong khoảng bài
  báo báo cáo với ORB-SLAM3. Thuật toán được cải tiến qua ba phiên bản (0,85 → 0,65 → 0,60 m trên 6 chuỗi, Bảng 4.10).
- Thí nghiệm **cận trên** với độ sâu thật cho ATE 0,42 m: khoảng 1/3 sai số do chất lượng độ sâu dự đoán, 2/3 còn lại
  do bản thân phương pháp đăng ký từng bước không có đóng vòng. Như vậy độ sâu dự đoán **đủ dùng** cho định vị hình học
  ngắn hạn, và nút thắt hiện tại nằm ở phần định vị nhiều hơn ở mạng.

**Mục tiêu 4 – Tinh chỉnh mạng theo ràng buộc hình học.**

- Đã thử ba cấu hình tinh chỉnh với hàm mất mát nhất quán hình học và pháp tuyến. Tinh chỉnh cải thiện ATE trên các
  chuỗi huấn luyện còn lại (0,75 → 0,61 m) nhưng **làm kém đi** trên các chuỗi dùng để tinh chỉnh (0,48 → 0,60 m) và
  các chuỗi giữ riêng (0,57 → 0,67 m). Kết quả âm này được báo cáo đầy đủ; mạng gốc được giữ làm mặc định.

Tóm lại, đồ án đã kiểm chứng độc lập rằng một mạng nhẹ có thể ước lượng độ sâu mét từ ảnh nhiệt non-radiometric tốt hơn
nhiều so với các mô hình nền tảng lớn, đồng thời làm rõ giới hạn của kết quả công bố; đưa mô hình vào một hệ thống ROS 2
chạy theo luồng; và cho thấy độ sâu dự đoán có thể dùng để định vị camera chỉ bằng hình học, với sai số chủ yếu đến từ
việc thiếu tối ưu toàn cục.

## 2. Hạn chế

1. **Chưa có đóng vòng và tối ưu đồ thị pose.** Sai số tích luỹ theo quãng đường (trôi theo đoạn khoảng 13 %); ATE
   trên toàn chuỗi khi không chia đoạn là 0,79 m.
2. **Chuyển động mạnh vẫn là điểm yếu.** Ở chuỗi `aggresive`, ảnh nhòe làm độ sâu kém (AbsRel 0,311) và ICP dễ thất bại.
3. **Cảnh nghèo hình học** (một mặt phẳng lớn, vùng xa) làm ICP suy biến theo một số hướng, trôi 15–21 %.
4. **Chưa chạy trên phần cứng nhúng** của UAV hoặc robot; toàn bộ thử nghiệm dùng dữ liệu ghi sẵn trên máy tính.
5. **Không tái tạo được Bảng I** của bài báo (VIVID++ và các biến thể ConvGRU) do không có trọng số và dữ liệu tương ứng.
6. **Phụ thuộc vào trọng số có sẵn:** không huấn luyện lại với cách chia dữ liệu sạch, nên chưa có con số khái quát
   hoàn toàn không bị ảnh hưởng bởi rò dữ liệu; chưa xác định chắc bộ trọng số hàm mất mát đã dùng để huấn luyện
   checkpoint.

## 3. Hướng phát triển

1. **Kết hợp với SLAM đầy đủ:** đưa ảnh sau T-RefNet và độ sâu dự đoán vào ORB-SLAM3 chế độ RGB-D, hoặc bổ sung đồ thị
   pose và phát hiện đóng vòng cho odometry hiện tại, nhằm giảm 2/3 sai số đến từ phần định vị.
2. **Kết hợp IMU** để bắc cầu qua các đoạn chuyển động mạnh, ảnh nhòe và khoảng đứng hình khi camera hiệu chỉnh NUC.
3. **Huấn luyện lại với cách chia dữ liệu sạch**, kích hoạt đúng hàm mất mát nhất quán thời gian cho khối Liquid, và
   bổ sung dữ liệu chuyển động mạnh.
4. **Tối ưu cho thiết bị nhúng** (NVIDIA Jetson): lượng tử hoá, TensorRT, và tách luồng suy luận với luồng odometry.
5. **Thử nghiệm trên robot hoặc UAV thật** trong môi trường tối và có khói để đánh giá đúng mục đích ứng dụng.
