# PHỤ LỤC

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

## Phụ lục A. Hướng dẫn cài đặt và chạy hệ thống

### A.1. Yêu cầu

| Thành phần | Phiên bản đã thử nghiệm |
|---|---|
| Hệ điều hành | Ubuntu 24.04 |
| ROS 2 | Jazzy (Python 3.12 hệ thống) |
| GPU | NVIDIA Quadro M1200 4 GB (Maxwell); chạy được trên CPU nhưng chậm |
| Thư viện Python | PyTorch 2.5.1 + CUDA 12.1, torchvision 0.20.1, timm, Open3D 0.20, OpenCV, NumPy < 2 |

Bố trí thư mục:

```
~/thermal_slam/thermal2depth/               # mã nguồn (liquid_network/, checkpoints/, ros2_ws/, ...)
~/datasets/thermal-to-depth/dataset/train/  # bộ dữ liệu, mỗi chuỗi một thư mục
                                            # (Thermal/*.png, Depth_T/*.npy, cam_T.txt, poses_T.txt)
```

Trọng số mặc định: `checkpoints/eff_liq_rat_64/best_model_ema.pt` (bản EMA của mạng gốc).

### A.2. Tạo môi trường Python

ROS 2 cần `rclpy` của hệ thống, vì vậy môi trường ảo được tạo với tuỳ chọn thấy gói hệ thống:

```bash
sudo apt install python3-venv python3-opencv python3-numpy python3-colcon-common-extensions
python3 -m venv --system-site-packages ~/t2d_venv
source ~/t2d_venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install timm open3d "numpy<2"
python -c "import torch, timm, cv2, rclpy, open3d; print(torch.__version__, torch.cuda.is_available())"
```

Ghi chú:
- GPU đời Maxwell chỉ được hỗ trợ tới PyTorch 2.5.1 + cu121.
- `numpy<2` cần thiết để giữ tương thích với OpenCV của apt, `cv_bridge` và PyTorch 2.5.1.

### A.3. Build gói ROS 2

```bash
source /opt/ros/jazzy/setup.bash
source ~/t2d_venv/bin/activate
cd ~/thermal_slam/thermal2depth/ros2_ws
colcon build
source install/setup.bash
```

Không dùng `--symlink-install`: ở chế độ này shebang của node bị ghi cứng là `/usr/bin/python3`, node chạy bằng Python
hệ thống và báo thiếu `torch`.

### A.4. Chạy mô phỏng

**Cách nhanh** – script `run_demo.sh` ở thư mục gốc tự nạp môi trường ROS 2, venv và workspace, rồi chạy node,
odometry và RViz2:

```bash
cd ~/thermal_slam/thermal2depth
./run_demo.sh --list                        # liệt kê 15 chuỗi có VICON
./run_demo.sh                               # chuỗi no_zoom_dark2, mạng gốc
./run_demo.sh zoom_walking_far              # chuỗi khác
./run_demo.sh zoom_hot_obj_dark_rot ft      # dùng checkpoint tinh chỉnh C-1000
./run_demo.sh zoom_walking_far base end:=1500 rate:=8.0   # thêm tham số launch
```

**Chạy thủ công:**

```bash
export DATA=~/datasets/thermal-to-depth
ros2 launch thermal_depth_sim sim.launch.py \
    sequence_dir:=$DATA/dataset/train/zoom_hot_obj_dark_move \
    odom:=true rate:=5.0 output_dir:=~/t2d_out/odom_demo
```

**Bảng A.1.** Các tham số launch chính

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `sequence_dir` | (bắt buộc) | Thư mục chuỗi chứa `Thermal/` và `Depth_T/` |
| `checkpoint` | `checkpoints/eff_liq_rat_64/best_model_ema.pt` | Trọng số mạng |
| `device` | `auto` | `cuda` hoặc `cpu` |
| `rate` | `5.0` | Số frame phát mỗi giây |
| `start`, `end` | `0`, `-1` | Chạy một đoạn của chuỗi |
| `loop` | `true` | Phát lại từ đầu khi hết chuỗi |
| `cloud_stride` | `2` | Lấy mẫu pixel cho point cloud |
| `publish_gt_cloud` | `false` | Phát thêm point cloud từ độ sâu thật |
| `output_dir` | rỗng | Ghi `metrics.csv` (AbsRel, RMSE, δ1, thời gian từng frame) |
| `odom` | `false` | Bật visual odometry, phát `/odom/path` |
| `odom_local_map` | `3` | Số keyframe trong bản đồ cục bộ |
| `odom_reanchor` | `false` | Đặt lại odometry về VICON sau mỗi chỗ đứt bản ghi |
| `encoder_cache` | `true` | Dùng lại đặc trưng encoder của 4 frame trước |
| `pose_convention`, `pose_offset` | `body`, `1` | Cách hiểu `poses_T.txt` (đã hiệu chuẩn tay–mắt) |
| `rviz` | `true` | Mở RViz2 với cấu hình `rviz/thermal_depth.rviz` |

### A.5. Kiểm tra nhanh

```bash
ros2 topic list
ros2 topic hz /depth/predicted
ros2 run tf2_ros tf2_echo world thermal_optical
~/t2d_venv/bin/python -m pytest ros2_ws/src/thermal_depth_sim/test -q   # 19 bài kiểm thử, ~7 s
```

### A.6. Tái tạo các kết quả của Chương 4

| Kết quả | Lệnh |
|---|---|
| Bảng II, so sánh ZoeDepth / Depth Anything V2 | `python eval_table2.py run --every 5`, sau đó `python eval_table2.py table` và `python eval_table2.py figure` |
| Độ chính xác theo chuỗi (valid/test) | `python liquid_network/eval_valid.py --ckpts <a.pt>,<b.pt> --list test.txt` |
| Odometry một chuỗi | `python eval_odometry.py --seq <chuỗi> --depth pred --reanchor` (`--depth gt` cho cận trên) |
| So sánh nhiều cấu hình odometry | `python sweep_odometry.py --seqs <c1>,<c2> --config "ten=<tham số>"` |
| Dò tham số odometry | `python tune_odometry.py` |
| Tinh chỉnh hình học | `python liquid_network/finetune_geo.py --root <dataset> --init_checkpoint <ckpt> --lambda_geo 15 --lambda_normal 1.0 --freeze_bn --steps 1500` |

Các lệnh Python chạy bằng `~/t2d_venv/bin/python`. Kết quả ghi vào `~/t2d_out/`; thư mục cache độ sâu
`~/t2d_out/cache/` có thể xoá, sẽ được tạo lại khi cần.

### A.7. Lỗi thường gặp

| Hiện tượng | Nguyên nhân và cách xử lý |
|---|---|
| `ModuleNotFoundError: torch` | Chưa bật venv trước khi build/launch, hoặc build với `--symlink-install`. Bật venv và build lại. |
| `size mismatch` khi nạp checkpoint | Checkpoint khác cấu hình mạng; dùng đúng `eff_liq_rat_64`. |
| RViz2: "No transform from thermal_optical to world" | Node chưa chạy hoặc Fixed Frame không phải `world`. |
| RViz2 crash với `symbol lookup error ... /snap/core20/...` | Terminal VS Code bản snap rò biến môi trường; chạy bằng `run_demo.sh` hoặc từ terminal thường. |
| `odom:=true` báo thiếu `open3d` | `pip install open3d "numpy<2"` trong venv. |
| Chạy chậm | Đặt `device:=cuda`, tăng `cloud_stride`, giảm `rate`. |

---

## Phụ lục B. Danh sách mã nguồn

**Bảng B.1.** Các thành phần chính của mã nguồn

| Nhóm | Tệp | Chức năng |
|---|---|---|
| Mạng (của tác giả bài báo) | `liquid_network/DispNet.py`, `temporal_liquid.py` | T-RefNet, EfficientNet-B0, khối Liquid, decoder |
| | `liquid_network/train.py`, `train.sh`, `test.py`, `test.sh` | Huấn luyện và kiểm tra |
| Gói ROS 2 | `ros2_ws/src/thermal_depth_sim/thermal_depth_sim/sim_node.py` | Node phát lại dữ liệu, suy luận, phát topic |
| | `.../core.py` | Đọc dữ liệu, nạp mạng, chiếu point cloud, quy ước pose |
| | `.../odometry.py` | Visual odometry ICP, phát hiện chỗ đứt bản ghi |
| | `.../launch/sim.launch.py`, `rviz/thermal_depth.rviz` | Tệp launch và cấu hình RViz2 |
| | `.../test/` | 19 bài kiểm thử tự động (pytest) |
| Đánh giá độ sâu | `eval_table2.py` | Tái tạo Bảng II, so sánh với mô hình nền tảng |
| | `liquid_network/eval_valid.py` | Chỉ số theo từng chuỗi, nhiều checkpoint |
| | `predict_dataset.py`, `eval_weak.py`, `eval_full.py`, `summarize_subset.py` | Ảnh minh hoạ và chỉ số trên toàn bộ dữ liệu |
| Odometry | `eval_odometry.py` | Chấm odometry với VICON (ATE, trôi, RPE) |
| | `sweep_odometry.py`, `tune_odometry.py` | So sánh cấu hình, dò tham số trên tập train |
| | `precompute_depth.py` | Tạo cache độ sâu dự đoán |
| Tinh chỉnh | `liquid_network/finetune_geo.py`, `geo_losses.py` | Tinh chỉnh theo ràng buộc hình học |
| | `liquid_network/finetune.py` | Tinh chỉnh với tăng cường chuyển động |
| Demo | `run_demo.sh`, `local_demo.py`, `liquid_network/infer_one.py` | Chạy nhanh trên một chuỗi |
| Hình của báo cáo | `docs/figures/make_*.py` | Sinh các hình minh hoạ trong Chương 2–4 |

Mã nguồn đầy đủ: **[Điền đường dẫn kho GitHub]**.
