# Mô phỏng phòng tối với camera nhiệt ảo

![RViz2](images/rviz_room.jpg)

Hàng trên: ảnh camera nhiệt ảo ghi được. Hàng dưới: độ sâu chuẩn (tối = gần, sáng = xa).

![Camera](images/camera_views.jpg)

## 1. Mở mô phỏng

```bash
cd ~/thermal_slam/thermal2depth
./run_sim_room.sh circle base      # mạng gốc
./run_sim_room.sh circle           # mạng đã tinh chỉnh trên phòng mô phỏng (checkpoints/ft_sim/best.pt)
```

Đổi `circle` thành `line`, `loop` hoặc `square`. Chuỗi chưa ghi thì script tự ghi trước (vài phút). Dừng: Ctrl+C.
Đang huấn luyện (GPU bận) thì thêm `device:=cpu`: `./run_sim_room.sh circle base device:=cpu`

Trong RViz2: **xanh lá** = quỹ đạo thật của robot, **đỏ** = quỹ đạo tính từ mạng, khối xanh dương = robot mang camera,
chấm xám = point cloud do mạng dự đoán. Chuột trái: xoay, chuột giữa: dời, lăn chuột: phóng to.

## 2. Tạo dựng căn phòng: sửa `sim_room/room.yaml`

Gốc toạ độ ở **giữa phòng**: x từ -4,5 đến 4,5; y từ -3,5 đến 3,5; z = 0 là sàn. Đơn vị mét, độ, độ C.

Thêm một vật là thêm một dòng trong `objects`:

```yaml
  - {type: box, pos: [1.0, 2.0], size: [0.5, 0.4, 0.8], yaw: 20, temp: 21.9}
#    loại        vị trí x, y      dài, rộng, cao         xoay     nhiệt độ
```

| type | Vật | type | Vật |
|---|---|---|---|
| `box` | thùng carton kín | `table` | bàn |
| `open_box` | thùng mở nắp | `truss` / `beam` | cột khung sắt / thanh trần |
| `stack` (thêm `n: 3`) | thùng xếp chồng | `hot` | vật nóng (temp 28-40) |
| `panel` (thêm `pitch`) | tấm bìa dựng nghiêng | `lamp` (thêm `z`) | đèn trần |
| `sheet` | tấm trải sàn | `checker` | bảng ô cờ |

Nhiệt độ quyết định độ sáng: tường khoảng 20,7; thùng khoảng 21,8 nên sáng hơn tường; vật 33 độ thì trắng.
Tường (`room: walls`): `plain` (trơn), `brick` (gạch), `curtain` (rèm và cửa sổ ấm).

## 3. Quỹ đạo và camera (cùng file)

- `trajectories`: `line` (start, end), `circle` (center, radius), `waypoints` (các điểm), kèm `speed`, `height`,
  `view`: `fixed` giữ hướng, `forward` nhìn theo hướng đi, `point` nhìn vào một điểm.
- `camera`: độ phân giải, góc nhìn, `gain_counts_per_c`, `netd_mk` (nhiễu), `blur_px`, `nuc_interval_s` (màn trập)...

## 4. Sau khi sửa

```bash
./run_sim_room.sh --preview circle   # xem nhanh 6 góc nhìn, không ghi chuỗi
./run_sim_room.sh --record circle    # ghi lại chuỗi (ghi đè chuỗi circle cũ)
./run_sim_room.sh circle base        # mở mô phỏng
./run_sim_room.sh --eval circle      # sai số và hình so sánh, không mở RViz2
```

Nếu quỹ đạo đâm vào vật, script báo lỗi kèm vị trí. Video camera ghi được: `~/datasets/sim_room/circle/video.webm`.

## 5. Bộ phòng mô phỏng (`~/datasets/sim_dataset/`)

Mỗi phòng là một file trong `sim_room/rooms/`, camera dùng chung `sim_room/camera.yaml`. Bảng các phòng: `~/datasets/sim_dataset/README.md`.

```bash
./run_sim_room.sh --list                 # các chuỗi đã ghi
./run_sim_room.sh --rooms                # mở RViz2, rồi File > Open Config để chọn phòng (có khung camera)
./run_sim_room.sh --view 02_toi_vong_tron          # chỉ xem phòng 3D (không cần ghi trước)
./run_sim_room.sh --preview 02_toi_vong_tron       # xem nhanh 6 góc nhìn và bản đồ
./run_sim_room.sh --record 02_toi_vong_tron        # ghi lại quỹ đạo của phòng
./run_sim_room.sh 02_toi_vong_tron_a base          # mở RViz2
google-chrome ~/datasets/sim_dataset/02_toi_vong_tron_a/video.webm
```

Tạo phòng mới: chép một file `rooms/*.yaml` sang tên mới (dạng `11_ten`), sửa, rồi `--preview`, `--record`.
Vật mới so với mục 2: `person`, `person_sit`, `chair`, `shelf` (n = số tầng), `monitor`, `column`.

Camera khớp với ảnh thật tới đâu: `~/t2d_venv/bin/python sim_room/compare_camera.py [thư mục chuỗi ...]`

`--rooms` chỉ hiện căn phòng, camera đứng yên tại `camera_pose` trong file phòng (vị trí x, y; độ cao; hướng nhìn).
Sửa file rồi mở lại là thấy phòng và ảnh camera mới. Khi cần robot chạy:

```bash
./run_sim_room.sh --record 02_toi_vong_tron        # ghi chuỗi di chuyển của phòng
./run_sim_room.sh --rooms 02_toi_vong_tron --move  # robot chạy theo đường _a
```
