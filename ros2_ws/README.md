# Mô phỏng Thermal-to-Depth trên ROS 2 Jazzy / RViz2

Package `thermal_depth_sim` phát lại một chuỗi ảnh nhiệt trong dataset qua mô hình
(T-RefNet → EfficientNet-B0 → khối hồi quy Liquid → decoder), rồi publish kết quả lên ROS 2 để xem trong RViz2.

```
Dataset (Thermal/*.png, Depth_T/*.npy, cam_T.txt, poses_T.txt)
   │
   ▼  sim_node  (cửa sổ trượt 5 frame, giống lúc train)
   ├── /thermal/image, /thermal/image_raw         ảnh nhiệt gốc
   ├── /thermal/refined                           đầu ra T-RefNet (PreNormalizeNet)
   ├── /depth/predicted (32FC1, mét), /depth/predicted_color
   ├── /depth/ground_truth (32FC1), /depth/ground_truth_color, /depth/error_color
   ├── /camera_info                               K lấy từ cam_T.txt
   ├── /camera/points (PointCloud2), /camera/points_gt (tuỳ chọn)
   ├── /camera/path                               quỹ đạo thật từ poses_T.txt
   └── /tf  world → thermal_optical               pose thật của camera theo từng frame
```

## 1. Chuẩn bị (làm một lần, trên Ubuntu 24.04)

### 1.1. Chép repo và dataset sang Ubuntu

Chép **cả thư mục repo** (gồm `liquid_network/`, `checkpoints/` và `ros2_ws/`) và thư mục dataset
`versions/2` vào ổ Ubuntu. Ví dụ:

```zsh
~/RBs-thermal2depth-main/                 # repo
~/datasets/thermal-to-depth/dataset/train # dataset (có room1/, no_zoom_dark2/, ...)
```

Checkpoint mặc định là `checkpoints/eff_liq_rat_64/best_model_ema.pt` (bản EMA, cho kết quả tốt nhất).
File này đã được chép vào repo trên Windows. Nếu thiếu, lấy từ dataset Kaggle:
`checkpoints/checkpoints/eff_liq_rat_64/best_model_ema.pt`.

> Dual boot có thể mount trực tiếp ổ Windows (NTFS). Nhưng nếu Windows bật Fast Startup thì ổ chỉ mount được ở chế độ chỉ đọc,
> và đọc file từ NTFS chậm hơn. Vì vậy nên chép dữ liệu sang ổ Ubuntu.

### 1.2. Môi trường Python có PyTorch

ROS 2 Jazzy dùng Python 3.12 của hệ thống. Mình tạo venv **có thấy gói hệ thống** (để dùng được `rclpy`),
rồi cài PyTorch vào venv:

```zsh
sudo apt install python3-venv python3-opencv python3-numpy python3-colcon-common-extensions
python3 -m venv --system-site-packages ~/t2d_venv
source ~/t2d_venv/bin/activate

# GPU NVIDIA (Quadro M1200 là đời Maxwell: giữ đúng torch 2.5.1 + cu121, bản mới hơn đã bỏ hỗ trợ Maxwell)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
# hoặc nếu chỉ dùng CPU:
# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

pip install timm "numpy<2"
python -c "import torch, timm, cv2, rclpy; print(torch.__version__, torch.cuda.is_available())"
```

> `numpy<2` giữ cho `python3-opencv` của apt (biên dịch với NumPy 1.x) vẫn chạy được.

### 1.3. Build package

```zsh
source /opt/ros/jazzy/setup.zsh
source ~/t2d_venv/bin/activate
cd ~/RBs-thermal2depth-main/ros2_ws
colcon build --symlink-install
source install/setup.zsh
```

`setup.cfg` đặt shebang là `/usr/bin/env python3`, nên khi venv đang bật thì node chạy bằng Python của venv (có PyTorch).

## 2. Chạy mô phỏng

Mỗi terminal mới cần:

```zsh
source /opt/ros/jazzy/setup.zsh
source ~/t2d_venv/bin/activate
source ~/RBs-thermal2depth-main/ros2_ws/install/setup.zsh
export DATA=~/datasets/thermal-to-depth
```

Chạy node và RViz2 cùng lúc:

```zsh
ros2 launch thermal_depth_sim sim.launch.py \
    sequence_dir:=$DATA/dataset/train/no_zoom_dark2 \
    rate:=5.0 output_dir:=~/t2d_out/no_zoom_dark2
```

Các tham số hay dùng:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `sequence_dir` | (bắt buộc) | Thư mục chuỗi có `Thermal/` và `Depth_T/` |
| `checkpoint` | `checkpoints/eff_liq_rat_64/best_model_ema.pt` | Đường dẫn tương đối theo repo, hoặc đường dẫn tuyệt đối |
| `repo_root` | tự dò | Thư mục chứa `liquid_network/` (hoặc đặt biến môi trường `T2D_REPO`) |
| `device` | `auto` | `cuda` / `cpu` |
| `rate` | `5.0` | Số frame publish mỗi giây; đặt thấp hơn FPS mà model đạt được |
| `start`, `end` | `0`, `-1` | Chạy một đoạn của chuỗi |
| `loop` | `true` | Chạy lại từ đầu khi hết chuỗi |
| `cloud_stride` | `2` | Lấy 1 pixel trên mỗi N pixel cho point cloud (1 = đầy đủ, 81.920 điểm) |
| `cloud_color` | `thermal` | Tô màu point cloud theo `thermal` hoặc `depth` |
| `publish_gt_cloud` | `false` | Publish thêm `/camera/points_gt` từ Depth_T để so sánh |
| `output_dir` | rỗng | Ghi `metrics.csv` (AbsRel, RMSE, MAE, δ1, thời gian suy luận cho từng frame) |
| `save_npy` | `false` | Lưu thêm depth dự đoán dạng `.npy` float32 vào `output_dir/depth_pred/` |
| `rviz` | `true` | Có mở RViz2 hay không |

Chuỗi có `poses_T.txt` (15 chuỗi, ví dụ `no_zoom_dark2`, `zoom_move_forward`, `zoom_walking_far`) sẽ hiện
cả trục camera di chuyển và quỹ đạo. Chuỗi không có pose (ví dụ `room1`, `aggresive`) thì camera đứng yên tại gốc `world`.

## 3. Xem trong RViz2

File cấu hình `rviz/thermal_depth.rviz` đã dựng sẵn:
- Fixed Frame: `world`
- Grid, TF, đám mây điểm dự đoán, quỹ đạo GT
- 4 khung ảnh: Thermal, T-RefNet, Depth dự đoán, Depth GT. Khung Abs error và Ground-truth cloud đang tắt, bật bằng checkbox.

Mẹo:
- Muốn point cloud **tích luỹ thành bản đồ** khi camera di chuyển: ở display *Predicted cloud*, đặt `Decay Time` = 5–30 (giây).
- So sánh dự đoán với thật: bật *Ground-truth cloud* (cần `publish_gt_cloud:=true`).

## 4. Kiểm tra nhanh bằng dòng lệnh

```zsh
ros2 node list
ros2 topic list
ros2 topic hz /depth/predicted
ros2 topic echo /camera_info --once
ros2 run tf2_ros tf2_echo world thermal_optical
# Ghi lại để tái lập kết quả (bước 10 của kế hoạch)
ros2 bag record -o ~/t2d_bag /thermal/image /thermal/refined /depth/predicted /depth/ground_truth /camera_info /camera/points /camera/path /tf
```

Trong terminal của node, cứ 20 frame sẽ in một dòng: thời gian suy luận (ms), FPS tối đa của model, FPS publish và AbsRel trung bình.

## 5. Những điểm đã xác minh từ mã nguồn và dữ liệu (mục 9 của kế hoạch)

| Câu hỏi | Kết quả |
|---|---|
| Cấu trúc T-RefNet | `PreNormalizeNet` trong `liquid_network/DispNet.py`: Conv3×3(1→16)–ReLU–Conv3×3(16→16)–ReLU–Conv3×3(16→8)–ReLU–Conv3×3(8→1)–Sigmoid. Một nhánh đầu ra, giá trị trong [0,1]. Repo không có nhánh color-map 8-bit riêng cho ORB. |
| Tiền xử lý | Đọc PNG 16-bit, chia cho 16383 (dữ liệu 14-bit), INTER_AREA resize về 256×320. Cửa sổ 5 frame liên tiếp. |
| Khối hồi quy | `TemporalAggregator` (Liquid / LTC) trong `temporal_liquid.py`, đặt ở bottleneck: proj_in 320→128 kênh, 64 neuron ẩn, proj_out 128→320. |
| Đơn vị độ sâu | Mét, cho cả Depth_T và depth dự đoán (khoảng 0,5–8 m). 0 = pixel không hợp lệ. |
| Intrinsics | `cam_T.txt` lưu K đã nhân 0,5 (K[2,2] = 0,5), nên node chia cho K[2,2]: fx ≈ 235, fy ≈ 235, cx ≈ 157, cy ≈ 128 cho ảnh 320×256 (FOV ngang ≈ 68,5°). |
| Ghép cặp frame | Theo tên file (`1.png` ↔ `1.npy`), sắp xếp theo số. `poses_T.txt` có đúng 1 dòng cho mỗi frame, dạng ma trận 3×4 camera→world (kiểu KITTI). Đã kiểm tra trên `zoom_move_forward`: camera tiến khoảng 5,5 m theo trục nhìn, đúng với tên chuỗi. |
| Frame lặp | Dataset có các frame nhiệt bị lặp liên tiếp (ví dụ `zoom_move_forward` 1 = 2 = 3), do dữ liệu được ghi nhanh hơn tốc độ của camera nhiệt. Không phải lỗi pipeline. |

## 6. Gỡ lỗi

- `ModuleNotFoundError: torch`: venv chưa được bật trước khi `colcon build` / `ros2 launch`. Bật venv, rồi build lại.
- `repo_root ... has no liquid_network/`: truyền `repo_root:=$HOME/RBs-thermal2depth-main` hoặc `export T2D_REPO=...`.
- `size mismatch` khi nạp checkpoint: checkpoint khác cấu hình (temporal_ch, liquid_hidden). Dùng đúng `eff_liq_rat_64`.
- RViz báo "No transform from thermal_optical to world": node chưa chạy, hoặc Fixed Frame không phải `world`.
- Chạy chậm: đặt `device:=cuda`, tăng `cloud_stride`, giảm `rate`.
