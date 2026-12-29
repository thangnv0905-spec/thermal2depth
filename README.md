# Ước lượng độ sâu từ ảnh nhiệt và định vị robot trong phòng mô phỏng tự tạo

Đồ án tốt nghiệp. Robot mang **một camera nhiệt** đi trong phòng tối. Từ ảnh nhiệt, mạng nơ-ron đoán **khoảng cách
tới từng điểm ảnh (độ sâu, đơn vị mét)**, rồi từ ảnh nhiệt và độ sâu đó tính ra **robot đã đi theo đường nào**.

![Mô phỏng phòng 4](sim_room/images/mo_phong_phong_4.png)

*Phòng 4, bản dựng video. Bên trái, từ trên xuống: ảnh nhiệt đầu vào, độ sâu mạng đoán, độ sâu đúng. Bên phải: đường thật của
robot (xanh) và đường tính được từ ảnh nhiệt (đỏ).*

> ## ⚠️ Đọc trước: "mô phỏng" trong đồ án này là gì
>
> | | |
> |---|---|
> | ✅ **Đúng** | Tự dựng phòng 3D, cho robot mang **camera nhiệt ảo** chạy trong phòng, tự sinh ảnh nhiệt mới. Nằm ở [`sim_room/`](sim_room/) |
> | ❌ **Sai hướng (bản cũ)** | Phát lại các ảnh có sẵn trong dataset của tác giả. Đó chỉ là **phát lại dữ liệu**, không phải mô phỏng |
>
> Dataset của tác giả chỉ dùng để **dạy mạng** và **chấm điểm độ sâu trên ảnh thật** (Bảng 1).

## Hệ thống chạy thế nào

```
 1. TỰ TẠO PHÒNG           2. CAMERA NHIỆT ẢO         3. MẠNG Eff-B0+RC         4. TÍNH ĐƯỜNG ĐI          5. SO SÁNH
 sim_room/rooms/*.yaml  →  robot đi theo đường    →   5 ảnh nhiệt liên tiếp →   điểm đặc trưng trên   →   đỏ:   tính được
 tường, thùng, bàn,        định sẵn, ghi ảnh          → độ sâu (mét)            ảnh nhiệt + độ sâu        xanh: đường thật
 vật nóng, nhiệt độ        nhiệt có nhiễu                                       → quỹ đạo robot
```

Độ sâu đúng và đường thật do phần mô phỏng sinh ra. Đường thật chỉ dùng để đặt vị trí xuất phát và để chấm điểm.

## Các phòng

![Bản đồ 5 phòng](sim_room/images/rooms_map.jpg)

| Phòng | Robot đi | Quãng đường | Sai số vị trí trung bình | Đồ thị |
|---|---|---|---|---|
| 1. Phòng sáng | thẳng, tới lui | 14 m | 0,124 m | [xem](sim_room/ket_qua/do_thi_01_sang_di_thang.png) |
| 2. Phòng tối | 3 vòng tròn | 28 m | 0,137 m | [xem](sim_room/ket_qua/do_thi_02_toi_vong_tron.png) |
| 3. Ba hành lang | hình chữ S | 21 m | 0,338 m | [xem](sim_room/ket_qua/do_thi_03_ba_hanh_lang.png) |
| 4. Nhiều vật cản | luồn giữa các thùng | 24 m | 0,284 m | [xem](sim_room/ket_qua/do_thi_04_vat_can_luon.png) |
| 5. Tối, có vật nóng | hình số 8 | 19 m | 0,121 m | [xem](sim_room/ket_qua/do_thi_05_vat_can_so_tam.png) |
| **Trung bình** | | | **0,201 m** | |

Phòng 6–8 (phòng đêm, văn phòng, nhà kho) chỉ dùng thêm khi chấm độ sâu của các mạng.

**Cần biết khi đọc số:** đây là quỹ đạo cuối, sau khi đã sửa lúc robot quay lại chỗ cũ. Không phòng nào trong bảng được dùng
để dạy mạng, nhưng tham số tính quỹ đạo và bản trọng số được chọn khi đã xem kết quả của một số phòng này.

So sánh 8 mô hình độ sâu (Bảng 1: ảnh thật, Bảng 2: 8 phòng mô phỏng):
[bảng kết quả](sim_room/ket_qua/2026-12-29_bang_1_bang_2_ket_qua.md). Mạng của đồ án
(Eff-B0+RC) đứng thứ 2 về AbsRel trên ảnh thật (0,116) và thứ nhất trên phòng mô phỏng (0,158). Kết quả tự dạy trên ảnh thật
chưa đạt mức của bài báo (0,076).

## Chạy thử

Cần Ubuntu 24.04, ROS 2 Jazzy và môi trường Python `~/t2d_venv`; cách cài ở [`ros2_ws/README.md`](ros2_ws/README.md), mục 1.
Nên có GPU NVIDIA. Các lệnh chạy từ thư mục gốc của dự án.

```bash
# Xem căn phòng 3D (chưa cần ghi, chưa cần mạng)
./run_sim_room.sh --view 01_sang_di_thang

# Cho robot chạy và ghi ảnh nhiệt -> ~/datasets/sim_dataset/01_sang_di_thang_a
./run_sim_room.sh --record 01_sang_di_thang

# Chạy mạng, tính quỹ đạo và sai số -> ~/t2d_out/sim_room/thu/
./run_sim_room.sh --eval 01_sang_di_thang_a --checkpoint checkpoints/ft_sim_avg/best.pt --tag thu --no_icp

# Vẽ đồ thị như trong bảng trên -> ~/t2d_out/sim_room/thu/paper_01_sang_di_thang_a.png
~/t2d_venv/bin/python sim_room/paper_figure.py ~/datasets/sim_dataset/01_sang_di_thang_a --tag thu
```

Xem robot chạy trong RViz2, có đường xanh và đường đỏ (chép kết quả vừa tính vào chuỗi trước):

```bash
S=~/datasets/sim_dataset/01_sang_di_thang_a
cp ~/t2d_out/sim_room/thu/01_sang_di_thang_a_pred/traj_est.txt $S/red_path.txt
cp $S/cache/ft_sim_avg_best/01_sang_di_thang_a_pred_0_*.npy $S/pred_depth.npy
./run_sim_room.sh --rooms 01_sang_di_thang --move
```

Màn hình này chiếu lại kết quả **đã tính ở bước trên**, không chạy mạng trực tiếp.
Sửa phòng, camera hoặc đường đi: xem [`sim_room/README.md`](sim_room/README.md).

## Thư mục nào chứa gì

| Thư mục / file | Nội dung |
|---|---|
| [`sim_room/`](sim_room/) | **Phần mô phỏng**: các phòng, camera nhiệt ảo, ghi chuỗi, RViz2, đồ thị, kết quả |
| `run_sim_room.sh` | Lệnh chung để chạy mô phỏng |
| `ros2_ws/.../feature_odometry.py` | Tính quỹ đạo từ điểm đặc trưng trên ảnh nhiệt và độ sâu |
| `liquid_network/`, `gru/` | Mạng độ sâu: khối hồi quy RC (dùng trong đồ án) và GRU |
| `compare_models.py` | Dạy và chấm các mô hình so sánh |
| `docs/` | Bản nháp báo cáo. Phần mô phỏng trong đó **còn viết theo hướng cũ** |
| `run_demo.sh`, `sim_node.py`, `odometry.py` | **Bản cũ**: phát lại dataset, tính quỹ đạo bằng ICP |
| `predictions_out/`, `demo_*/`, `eval_*_out/` | Kết quả độ sâu trên dataset của tác giả, không phải mô phỏng |

**Trọng số mạng** (cùng kiến trúc Eff-B0+RC):

| File trong `checkpoints/` | Dùng cho |
|---|---|
| `ft_sim_avg/best.pt` | **Bản chính của mô phỏng**, tạo ra các số ở bảng 5 phòng. Bắt đầu từ trọng số tác giả, học thêm trên các phòng ngẫu nhiên khác và ảnh thật |
| `eff_liq_rat_64/best_model_ema.pt` | Trọng số gốc của tác giả |
| `ft_sim/best.pt` | Bản tinh chỉnh đầu tiên, còn là mặc định khi chạy `./run_sim_room.sh <chuỗi>` |

## Phần nào của tác giả, phần nào của đồ án

- **Của tác giả bài báo:** kiến trúc mạng, trọng số gốc và dataset ảnh nhiệt.
  Bài báo: *Thermal Image Refinement with Depth Estimation using Recurrent Networks for Monocular ORB-SLAM3*
  ([arXiv 2603.14998](https://arxiv.org/abs/2603.14998)). README gốc: [`README_tac_gia.md`](README_tac_gia.md).
- **Của đồ án:** phòng mô phỏng và camera nhiệt ảo, dạy thêm mạng trên phòng mô phỏng, tính quỹ đạo, tích hợp ROS 2,
  so sánh 8 mô hình. Các lỗi đã sửa trong code gốc: [`CHANGES.md`](CHANGES.md).
