# Bàn giao: mô phỏng phòng tối với camera nhiệt ảo

> Ghi chú lịch sử lúc bắt đầu chuyển hướng (23/12/2026). Trạng thái hiện tại: xem `README.md` cùng thư mục và `ket_qua/`.

Ghi ngày 23/12/2026 từ phiên Claude trên Windows, để làm tiếp trên Ubuntu 24.04 (ROS 2 Jazzy).

## Mục tiêu (yêu cầu của người dùng)

Thay cách phát lại dataset bằng môi trường mô phỏng, vì không có camera nhiệt thật:

1. Phòng tối, ánh sáng yếu, có thùng đồ và vật cản giống dataset. Camera nhiệt ảo chỉnh được thông số theo
   bài báo, di chuyển như một robot theo quỹ đạo định sẵn và ghi lại video. Quỹ đạo này là ground truth, **màu xanh**.
2. Các frame ghi được đưa vào mạng của dự án để tính ra quỹ đạo **màu đỏ**.
3. Hai đường càng trùng nhau càng tốt.

Bài báo: arXiv 2603.14998v1. Camera FLIR Boson+ 640x512, non-radiometric, có màn trập (NUC). Bài báo không ghi mức nhiễu.
Ba thí nghiệm: đi thẳng tới lui (sáng, sai số TB ~0,11 m), vòng tròn (tối, ~0,26 m), UAV qua hành lang (~0,39 m).
Bài báo dùng ORB-SLAM3, dự án dùng ICP, nên các số này chỉ để tham khảo.

## Đã làm: bản thử trong `sim_room/prototype/`

- `room.py`: phòng 9x7x3 m dựng bằng ray casting trên GPU (cần CUDA), camera 14-bit có nhiễu, mờ, FPN; trả về độ sâu chuẩn.
- `test_depth.py`: chấm mạng gốc trên ảnh mô phỏng, xuất `depth_test.jpg`.
- `test_trajectory.py`: chạy trọn vòng ra quỹ đạo, xuất `trajectory_test.jpg` (chạy lâu, hơn 10 phút trên Quadro M1200).
  ICP trong file này là bản đơn giản, **không phải** `odometry.py` (máy Windows thiếu open3d).

| Quỹ đạo (~9-10 m) | AbsRel mạng gốc | ATE từ mạng | ATE từ độ sâu chuẩn |
|---|---|---|---|
| Tròn, nhìn theo hướng đi | 0,178 | 2,72 m | 0,001 m |
| Tròn, gần như giữ hướng | 0,250 | 2,67 m | 0,001 m |
| Thẳng tới lui | 0,138 | 1,97 m | xem hình: gần như trùng |

Kết luận: hình học đúng; nút thắt là độ sâu của mạng trên ảnh mô phỏng (tưởng tượng vật trên tường trống,
không đều giữa các frame). Tương phản cao (gain 80-150 count/độ C) làm mạng kém hơn mức 38.

## Đề xuất, người dùng CHƯA chốt

Công cụ: tự viết bộ tạo ảnh + RViz2 (khuyên dùng) hoặc Gazebo.

1. Phòng, camera, quỹ đạo cấu hình bằng file. Quỹ đạo: tới lui, vòng tròn, hành lang.
2. Ghi ra đúng định dạng dataset (`Thermal/`, `Depth_T/`, `cam_T.txt`, `poses_T.txt`) để dùng lại công cụ sẵn có.
   Chú ý quy ước trong `core.py`: K nhân 0,5, pose là body, `pose_offset` = 1.
3. Chấm lại bằng `odometry.py` thật trước khi tinh chỉnh.
4. Tinh chỉnh mạng trên nhiều phòng ngẫu nhiên, chấm trên phòng chưa thấy. Chưa thử, chưa biết giảm được bao nhiêu.
   Kinh nghiệm cũ: phải dùng `--freeze_bn`.
5. Node ROS 2 + RViz2: phòng, robot, đường xanh, đường đỏ, ảnh nhiệt, độ sâu.

## Lỗi đã thấy khi đọc code, chưa sửa

- `sim_node.py` `reset_odometry`: VICON hỏng ở đầu chuỗi thì pose khởi đầu bị lấy từ frame sau.
- Chuỗi không có pose: camera "nhìn lên trời" do dùng ma trận đơn vị; đường đỏ vẫn được vẽ.
- `loop:=true` ghi lặp `metrics.csv` và cộng dồn AbsRel.
- `train.py:197`: loss thời gian không bao giờ bật (model không có `temporal_mode`).
- `requirements-inference.txt` thiếu `scipy`.
- Báo cáo: ATE cả chuỗi 0,79 m (`docs/chuong4_ket_qua.md`, `docs/ket_luan.md`) mâu thuẫn với 2,68 m trong `CHANGES.md`;
  kết luận "thiếu đóng vòng gây 2/3 sai số" không khớp với thử nghiệm `--loop` (gần như không giúp).

## Cần sao lưu trên Ubuntu

`checkpoints/ft_geo_c/ema_step1000.pt` và `~/t2d_out/` không có trên GitHub.
