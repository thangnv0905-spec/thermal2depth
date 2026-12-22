# Lệnh chạy demo

Dán vào terminal. Repo: `/home/nguyenvanthang_20224144/thermal_slam/thermal2depth`

Đánh giá: **Mạnh** / **Khá** / **Yếu**. Phần 1 theo AbsRel (thấp = tốt), Phần 2 theo ATE (m, thấp = tốt).

## Phần 1 – Ảnh độ sâu (không cần ROS)

```bash
cd /home/nguyenvanthang_20224144/thermal_slam/thermal2depth
```

```bash
# TEST
./run_depth.sh no_zoom_dark2             #  736 fr | phòng tối, vật cao giữa phòng      | Khá  0,075
./run_depth.sh aggresive                 # 1067 fr | rung lắc mạnh, ảnh nhoè            | Yếu  0,344
./run_depth.sh aggresive2                #  927 fr | rung lắc, người + đèn trần          | Yếu  0,135
./run_depth.sh zoom_semi_bright 100      # 6177 fr | phòng sáng vừa (trùng train)       | Mạnh 0,034

# VALID (mạng chưa thấy)
./run_depth.sh move_back                 # 1061 fr | văn phòng, người, lùi dần          | Yếu  0,106
./run_depth.sh random                    # 1006 fr | di chuyển ngẫu nhiên               | Khá  0,083
./run_depth.sh room_cold_obj_2           #  683 fr | phòng có vật lạnh                  | Yếu  0,149
./run_depth.sh no_zoom_dark 50           # 3105 fr | phòng tối                          | Khá  0,071
./run_depth.sh zoom_sixdof_bright 50     # 3824 fr | phòng sáng, xoay đủ 6 bậc tự do    | Yếu  0,122

# TRAIN (mạng đã học → luôn đẹp)
./run_depth.sh room1                     #  817 fr | văn phòng, vách ngăn               | Mạnh 0,041
./run_depth.sh room2_cold                # 1578 fr | phòng lạnh                         | Mạnh 0,045
./run_depth.sh room_cold_cam             # 1012 fr | camera lạnh (mới bật)              | Mạnh 0,044
./run_depth.sh room_cold_obj 50          # 2660 fr | phòng có vật lạnh                  | Mạnh 0,039
./run_depth.sh zoom_bright_rotation      # 1683 fr | phòng sáng, quay tại chỗ           | Khá  0,052
./run_depth.sh zoom_close_rotation 50    # 3842 fr | quay, vật ở gần                    | Mạnh 0,022
./run_depth.sh zoom_cold_camera_rotation 50  # 2830 fr | camera lạnh, quay              | Mạnh 0,031
./run_depth.sh zoom_hot_obj_dark_move 50 # 3963 fr | tối, vật nóng, đi lại             | Mạnh 0,022
./run_depth.sh zoom_hot_obj_dark_rot 50  # 3470 fr | tối, vật nóng, quay               | Mạnh 0,027
./run_depth.sh zoom_move_forward 50      # 3690 fr | đi thẳng về phía trước            | Mạnh 0,034
./run_depth.sh zoom_moving_around 100    # 6354 fr | đi vòng quanh phòng               | Mạnh 0,027
./run_depth.sh zoom_walking_far 100      # 5240 fr | đi bộ quãng xa                    | Mạnh 0,024
./run_depth.sh no_zoom_dim 50            # 3302 fr | phòng mờ tối                      | Mạnh 0,027
./run_depth.sh no_zoom_bright1 100       # 4833 fr | phòng sáng                        | Mạnh 0,029
./run_depth.sh no_zoom_bright 100        # 8057 fr | phòng sáng (dài nhất)             | Mạnh 0,030
```

Số sau tên chuỗi là stride: cứ bao nhiêu frame lưu 1 ảnh (mặc định 20).

Xem kết quả (đổi tên chuỗi):

```bash
xdg-open /home/nguyenvanthang_20224144/t2d_out/depth_demo/overview_no_zoom_dark2.jpg
xdg-open /home/nguyenvanthang_20224144/t2d_out/depth_demo/no_zoom_dark2/panels/
```

## Phần 2 – ROS 2 + odometry (RViz2)

Xanh lá = VICON, đỏ = odometry. Dừng bằng Ctrl+C.

```bash
cd /home/nguyenvanthang_20224144/thermal_slam/thermal2depth
```

```bash
./run_demo.sh zoom_hot_obj_dark_move     # 3963 fr | tối, vật nóng, đi lại             | Mạnh 0,26 m
./run_demo.sh zoom_cold_camera_rotation  # 2830 fr | camera lạnh, quay                 | Mạnh 0,26 m
./run_demo.sh zoom_close_rotation        # 3842 fr | quay, vật ở gần                   | Mạnh 0,28 m
./run_demo.sh no_zoom_dark2              #  736 fr | phòng tối (test)                  | Mạnh 0,16 m
./run_demo.sh zoom_hot_obj_dark_rot      # 3470 fr | tối, vật nóng, quay               | Khá  0,46 m
./run_demo.sh zoom_walking_far           # 5240 fr | đi bộ quãng xa                    | Khá  0,49 m
./run_demo.sh no_zoom_dim                # 3302 fr | phòng mờ tối                      | Khá  0,53 m
./run_demo.sh zoom_semi_bright           # 6177 fr | phòng sáng vừa                    | Khá  0,58 m
./run_demo.sh zoom_move_forward          # 3690 fr | đi thẳng về phía trước            | Khá  0,64 m
./run_demo.sh zoom_sixdof_bright         # 3824 fr | xoay 6 bậc tự do (valid)          | Khá  0,69 m
./run_demo.sh no_zoom_bright1            # 4833 fr | phòng sáng                        | Yếu  0,72 m
./run_demo.sh no_zoom_bright             # 8057 fr | phòng sáng                        | Yếu  0,76 m
./run_demo.sh zoom_bright_rotation       # 1683 fr | phòng sáng, quay tại chỗ          | Yếu  0,77 m
./run_demo.sh no_zoom_dark               # 3105 fr | phòng tối (valid)                 | Yếu  0,86 m
./run_demo.sh zoom_moving_around         # 6354 fr | đi vòng quanh phòng               | Yếu  2,13 m
```

9 chuỗi còn lại không có VICON: chạy được (ví dụ `./run_demo.sh room1`) nhưng không có quỹ đạo.

Thêm `ft` để dùng mạng tinh chỉnh: `./run_demo.sh zoom_hot_obj_dark_move ft`
