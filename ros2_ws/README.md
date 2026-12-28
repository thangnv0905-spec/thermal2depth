# Mô phỏng Thermal-to-Depth trên ROS 2 Jazzy / RViz2

> ⚠️ File này hướng dẫn cài đặt (mục 1, vẫn dùng) và cách **phát lại dataset** của tác giả (bản cũ, không phải mô phỏng của đồ án).
> Mô phỏng trong phòng tự tạo: xem [`sim_room/README.md`](../sim_room/README.md).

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
~/thermal_slam/thermal2depth/             # repo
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
cd ~/thermal_slam/thermal2depth/ros2_ws
colcon build
source install/setup.zsh
```

`setup.cfg` đặt shebang là `/usr/bin/env python3`, nên khi venv đang bật thì node chạy bằng Python của venv (có PyTorch).

> **Không dùng `--symlink-install`**: ở chế độ đó setuptools bỏ qua `[build_scripts]` và ghi shebang cứng `#!/usr/bin/python3`,
> nên node chạy bằng Python hệ thống và báo `ModuleNotFoundError: torch`. Kiểm tra: `head -1 install/thermal_depth_sim/lib/thermal_depth_sim/sim_node`
> phải là `#!/usr/bin/env python3`. Sửa code Python trong `src/` thì chạy lại `colcon build`.

## 2. Chạy mô phỏng

### Cách nhanh nhất: `run_demo.sh`

Script ở thư mục gốc repo tự `source` ROS 2, venv và workspace, tự gỡ các biến môi trường snap làm RViz2 crash,
rồi chạy node, odometry và RViz2:

```zsh
cd ~/thermal_slam/thermal2depth
./run_demo.sh --list                               # 15 chuỗi có VICON
./run_demo.sh                                      # no_zoom_dark2, mạng gốc, odometry thuần (không re-anchor)
./run_demo.sh zoom_walking_far                     # chuỗi khác, có re-anchor ở chỗ đứt bản ghi
./run_demo.sh zoom_hot_obj_dark_rot ft             # dùng checkpoint fine-tune C-1000
./run_demo.sh zoom_walking_far base end:=1500 rate:=8.0   # thêm tham số launch bất kỳ
```

### Chạy thủ công

Mỗi terminal mới cần:

```zsh
source /opt/ros/jazzy/setup.zsh
source ~/t2d_venv/bin/activate
source ~/thermal_slam/thermal2depth/ros2_ws/install/setup.zsh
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
| `rate` | `5.0` | Số frame publish mỗi giây; đặt thấp hơn FPS mà hệ thống đạt được (khoảng 10 FPS trên Quadro M1200, xem mục 4) |
| `start`, `end` | `0`, `-1` | Chạy một đoạn của chuỗi |
| `loop` | `true` | Chạy lại từ đầu khi hết chuỗi |
| `cloud_stride` | `2` | Lấy 1 pixel trên mỗi N pixel cho point cloud (1 = đầy đủ, 81.920 điểm) |
| `cloud_color` | `thermal` | Tô màu point cloud theo `thermal` hoặc `depth` |
| `publish_gt_cloud` | `false` | Publish thêm `/camera/points_gt` từ Depth_T để so sánh |
| `output_dir` | rỗng | Ghi `metrics.csv` (AbsRel, RMSE, MAE, δ1, thời gian suy luận cho từng frame) |
| `save_npy` | `false` | Lưu thêm depth dự đoán dạng `.npy` float32 vào `output_dir/depth_pred/` |
| `rviz` | `true` | Có mở RViz2 hay không |
| `pose_convention` | `body` | Cách hiểu `poses_T.txt` (xem mục 5): `body` = phép đổi trục đã hiệu chỉnh (có lệch tâm 20 cm); `body_axes` = chỉ đổi trục; `optical` = cách hiểu cũ |
| `pose_offset` | `1` | Dòng k của `poses_T.txt` ứng với frame k+1 (khớp odometry tốt nhất) |
| `odom` | `false` | Bật visual odometry từ depth dự đoán, publish `/odom/path` (đường đỏ) và TF `world → thermal_odom` |
| `odom_method` | `icp` | `icp` (point-to-plane, ~20–30 ms/frame) hoặc `rgbd` (Open3D hybrid, ~120 ms/frame) |
| `odom_local_map` | `3` | Số keyframe trong bản đồ cục bộ của odometry (1 = chỉ keyframe gần nhất) |
| `odom_reanchor` | `false` | Sau mỗi chỗ **đứt bản ghi** (mất frame / VICON mất dấu), đặt lại đường đỏ về VICON; các đoạn cũ giữ lại trên `/odom/segments` (đỏ) với chấm vàng ở chỗ đặt lại. Công cụ quan sát: khi bật, đường đỏ không còn là quỹ đạo tự tính thuần tuý |
| `cloud_frame` | `gt` | Gắn point cloud vào pose VICON (`gt`) hay pose odometry (`odom`) |
| `encoder_cache` | `true` | Chỉ chạy encoder cho frame mới, dùng lại đặc trưng của 4 frame trước. Kết quả giống hệt (lệch < 0,03 mm), mạng nhanh gấp 2,7 lần (127 → 46 ms). `false` = chạy lại cả cửa sổ 5 frame như code gốc |
| `refined_stretch` | `true` | Kéo giãn độ tương phản ảnh T-RefNet khi hiển thị. Giá trị gốc chỉ nằm trong khoảng 0,566–0,583, nhân 255 thì gần như xám trơn |

Chuỗi có `poses_T.txt` (15 chuỗi, ví dụ `no_zoom_dark2`, `zoom_move_forward`, `zoom_walking_far`) sẽ hiện
cả trục camera di chuyển và quỹ đạo. Chuỗi không có pose (ví dụ `room1`, `aggresive`) thì camera đứng yên tại gốc `world`.

### 2.1. Visual odometry: tự tính quỹ đạo từ depth dự đoán

Mặc định quỹ đạo xanh lá (`/camera/path`) được đọc từ VICON (`poses_T.txt`). Khi bật `odom:=true`, node tự tính
quỹ đạo **chỉ từ depth dự đoán** (`thermal_depth_sim/odometry.py`, cần `pip install open3d "numpy<2"` trong venv).
Quỹ đạo này là đường **đỏ** `/odom/path`, bắt đầu từ pose VICON của frame đầu để hai đường so sánh được trực tiếp.

Thuật toán (mỗi frame):
1. Frame nhiệt **lặp lại y hệt** frame trước (camera nhiệt chậm hơn tốc độ ghi, khoảng 50 % số frame) thì giữ nguyên pose.
2. Chiếu depth thành point cloud (voxel 5 cm, độ sâu 0,3–5 m).
3. Khớp **ICP point-to-plane** với **bản đồ cục bộ** gồm 3 keyframe gần nhất: một lượt thô (voxel 10 cm, bán kính 25 cm,
   bắt được chuyển động nhanh) rồi một lượt mịn (bán kính 8 cm), hàm mất mát **Tukey** để bỏ qua điểm depth sai.
   Thử hai điểm xuất phát (đứng yên / giữ vận tốc cũ), lấy kết quả khớp tốt hơn.
4. Loại kết quả vô lý (fitness < 0,3, hoặc bước > 15 cm / 10° mỗi frame, nới tối đa ×3 sau các frame lặp). Mất bám 3 frame liên tiếp thì dựng lại bản đồ.
5. Thêm keyframe khi đi được 40 cm hoặc quay 5° (chọn bằng dò tham số trên train, xem bên dưới).

Tuỳ chọn `--loop` (chỉ ở `eval_odometry.py`): đồ thị pose + đóng vòng bằng ICP giữa keyframe cũ và mới (Open3D).
Trên 4 chuỗi train nó chỉ giảm ATE trung bình 1,95 → 1,88 m mà tốn gấp đôi thời gian, nên không bật mặc định.

```zsh
ros2 launch thermal_depth_sim sim.launch.py \
    sequence_dir:=$DATA/dataset/train/zoom_hot_obj_dark_move \
    odom:=true loop:=false rate:=5.0 output_dir:=~/t2d_out/odom_demo
```

`metrics.csv` có thêm cột `odom_ok, odom_ms, odom_x/y/z, gt_x/y/z`. Dòng log in thêm thời gian odometry,
số lần mất bám (`lost`) và khoảng cách tới VICON.

Đánh giá offline (không cần ROS, nhanh hơn), và so sánh nhiều cấu hình song song:

```zsh
~/t2d_venv/bin/python eval_odometry.py --seq zoom_hot_obj_dark_move --depth pred   # hoặc --depth gt
~/t2d_venv/bin/python eval_odometry.py --seq no_zoom_dim --reanchor                # chấm từng đoạn liền mạch
~/t2d_venv/bin/python sweep_odometry.py --seqs zoom_hot_obj_dark_move,no_zoom_dark --config "moi=" \
    --config "cu=--local_map 1 --no_coarse --no_robust --no_velocity --keep_duplicates"
```

Kết quả ghi vào `~/t2d_out/odom/<chuỗi>_<depth>_<method>[_<tag>]/`: `traj_est.txt`, `summary.json`, `trajectory.png`.
Depth dự đoán được cache ở `~/t2d_out/cache/`. Frame VICON bị nhảy vị trí (> 0,15 m so với trung vị ±5 frame) hoặc
lật hướng (> 15° so với đa số ±5 frame) bị loại khỏi phép đo, và odometry bắt đầu ở frame VICON hợp lệ đầu tiên.

#### Các chỉ số

Mọi khoảng cách tính bằng **mét** trong hệ toạ độ VICON của phòng; góc tính bằng **độ**.

| Chỉ số | Ý nghĩa | Tốt khi |
|---|---|---|
| ATE (RMSE) | Sai số vị trí tuyệt đối: ở mỗi frame đo khoảng cách giữa điểm đỏ (odometry) và điểm xanh (VICON), rồi lấy căn trung bình bình phương trên cả chuỗi. Hai đường xuất phát cùng một điểm, không căn chỉnh gì thêm. | nhỏ |
| Lệch cuối | Khoảng cách đỏ–xanh ở frame hợp lệ cuối cùng. | nhỏ |
| Trôi (%) | Lệch cuối chia cho quãng đường VICON. 5 % = đi 10 m thì lệch 0,5 m. | nhỏ |
| ATE sau căn chỉnh | ATE sau khi xoay/dịch cả đường đỏ cho khớp đường xanh nhất (Umeyama). Phần chênh với ATE cho biết bao nhiêu sai số chỉ là lệch hướng ban đầu. | nhỏ |
| Lệch hướng cuối | Góc giữa hướng camera theo odometry và theo VICON ở frame cuối. | nhỏ |
| RPE50 tịnh tiến / quay | Sai số **tương đối** trên mỗi đoạn 50 frame (trung vị): odometry đo chuyển động của đoạn đó sai bao nhiêu. Đây là độ chính xác **cục bộ**, không bị cộng dồn. | nhỏ |
| Mất bám | Số frame ICP thất bại (khớp kém hoặc bước nhảy vô lý); pose được giữ nguyên ở các frame này. | nhỏ |

**Depth dự đoán** = depth do mạng (T-RefNet + EfficientNet + Liquid) tính từ ảnh nhiệt: đây là kết quả thật của dự án.
**Depth thật** = `Depth_T/*.npy` của dataset (đo bằng cảm biến depth): dùng làm **cận trên**, cho biết odometry
đạt được đến đâu nếu mạng hoàn hảo. Nếu hai cột gần nhau, sai số đến từ thuật toán odometry chứ không phải từ mạng.

#### Chỗ đứt bản ghi

Dataset có những chỗ **mất frame**: giữa hai frame liền nhau camera nhảy hơn 1 m và quay 50–70°
(ví dụ `no_zoom_dim` frame 1002→1005: khung cảnh đổi gần hết). Tay người không di chuyển nhanh vậy
(99 % số frame < 3 cm và < 5°). Hai ảnh hai bên chỗ đứt gần như không có phần chung, nên **không odometry nào
bắc cầu được**; đã thử đăng ký toàn cục FPFH + RANSAC và thất bại (khớp sai 45–95°). Một chỗ đứt làm hướng lệch
vĩnh viễn (`no_zoom_dim`: 61°), nên phần lớn ATE toàn chuỗi đến từ vài chỗ đứt chứ không phải từ odometry.

`odometry.detect_gaps()` tìm các chỗ này từ VICON (bước nhảy > 20 cm + 3 cm/frame hoặc > 20° + 4°/frame giữa hai
mẫu hợp lệ, hoặc > 10 mẫu VICON hỏng liên tiếp; các bước nhảy cách nhau < 30 frame gộp thành một sự kiện).
Số sự kiện: `zoom_hot_obj_dark_move` 1, `zoom_walking_far` 2, `zoom_sixdof_bright` 2, `zoom_move_forward` 5,
`no_zoom_dark` 5, `no_zoom_dim` 8, `no_zoom_dark2` 2 (trong đó một đoạn VICON hỏng dài 316 frame).

`eval_odometry.py --reanchor` đặt lại odometry về VICON sau mỗi chỗ đứt và chấm điểm **từng đoạn liền mạch**
(≥ 50 frame, ≥ 0,5 m). Đây là cách đo đúng chất lượng odometry; frame nằm trong chỗ đứt không được tính.

#### Kết quả theo đoạn liền mạch (cách đo chính, trước khi dò tham số)

Mỗi ô: ATE trung bình các đoạn / trôi (tổng lệch cuối các đoạn ÷ tổng quãng đường các đoạn) / RPE50 tịnh tiến, quay / mất bám.

| Chuỗi (tập) | Đoạn / quãng đường được chấm | Depth dự đoán, bản cũ | Depth dự đoán, **bản mới** | Depth thật, bản mới |
|---|---|---|---|---|
| zoom_hot_obj_dark_move (train) | 2 / 15,3 m | 0,51 m / 5,4 % / 4,8 cm, 2,4° / 0 | **0,32 m / 4,3 % / 4,8 cm, 2,4° / 0** | 0,11 m / 1,9 % / 2,9 cm, 1,8° / 0 |
| zoom_walking_far (train) | 3 / 40,0 m | 1,27 m / 6,3 % / 7,6 cm, 1,6° / 13 | **0,52 m / 2,6 % / 7,7 cm, 1,5° / 4** | 0,87 m / 3,9 % / 5,7 cm, 1,1° / 6 |
| no_zoom_dim (train) | 5 / 21,5 m | 0,55 m / 15,7 % / 11,3 cm, 2,6° / 0 | **0,55 m / 15,0 % / 10,7 cm, 2,6° / 0** | 0,59 m / 15,5 % / 8,8 cm, 2,5° / 0 |
| zoom_move_forward (train) | 5 / 37,1 m | 0,94 m / 15,3 % / 13,1 cm, 3,4° / 0 | **0,76 m / 12,7 % / 12,4 cm, 3,2° / 0** | 0,60 m / 11,6 % / 8,2 cm, 2,7° / 0 |
| zoom_sixdof_bright (valid) | 3 / 30,3 m | 0,78 m / 10,5 % / 24,3 cm, 5,4° / 13 | **0,85 m / 13,0 % / 24,3 cm, 5,2° / 3** | 0,20 m / 3,5 % / 4,5 cm, 2,9° / 0 |
| no_zoom_dark (valid) | 4 / 25,1 m | 1,05 m / 22,2 % / 20,8 cm, 3,8° / 1 | **0,87 m / 19,8 % / 19,2 cm, 3,8° / 0** | 0,73 m / 14,0 % / 10,3 cm, 3,0° / 0 |
| no_zoom_dark2 (test) | 1 / 0,8 m* | 0,15 m / – / 8,3 cm, 3,6° / 5 | 0,52 m / – / 8,3 cm, 3,6° / 1 | 0,33 m / – / 3,3 cm, 3,6° / 3 |
| **Trung bình 6 chuỗi đầu** | 18 / 169 m | 0,85 m / 12,6 % | **0,65 m / 11,2 %** | 0,52 m / 8,4 % |

\* `no_zoom_dark2` chỉ còn 1 đoạn chấm được (207 frame, 0,8 m) vì VICON hỏng liền 316 frame: không đủ để kết luận.

#### Dò tham số (chỉ trên train) và bộ chọn tự động

`tune_odometry.py` dò lần lượt 8 tham số (`max_corr, voxel, coarse_corr, max_depth, kf_trans, kf_rot, min_fitness,
local_map`, mỗi tham số 3 giá trị, 2 vòng, 37 cấu hình) **chỉ trên 4 chuỗi train**, điểm = ATE đoạn + 0,02 × trôi đoạn.
Tốt nhất: `kf_trans 0,4 m` + `kf_rot 5°` (keyframe mới khi quay ít hơn, nhưng thưa hơn khi chỉ tịnh tiến); các tham số
khác giữ nguyên. `max_depth 7 m` kém rõ (0,55 → 0,78 m): depth dự đoán ở xa kém chính xác. Sau đó kiểm tra **một lần**
trên 3 chuỗi chưa dùng để chọn:

| Chuỗi (tập) | ATE đoạn, tham số cũ | ATE đoạn, **tham số mới (mặc định)** |
|---|---|---|
| zoom_hot_obj_dark_move (train) | 0,32 m / 4,3 % | **0,26 m** / 5,3 % |
| zoom_walking_far (train) | 0,55 m / 2,7 % | **0,49 m** / 2,4 % |
| no_zoom_dim (train) | 0,55 m / 15,0 % | **0,53 m** / 16,3 % |
| zoom_move_forward (train) | 0,76 m / 12,7 % | **0,64 m** / 11,9 % |
| zoom_sixdof_bright (valid) | 0,87 m / 14,7 % | **0,81 m** / 14,8 % |
| no_zoom_dark (valid) | 0,87 m / 19,8 % | **0,86 m** / 18,9 % |
| no_zoom_dark2 (test, 1 đoạn 0,8 m) | 0,52 m | **0,16 m** |
| **Trung bình 6 chuỗi đầu** | 0,65 m / 11,5 % | **0,60 m** / 11,6 % |

ATE giảm khoảng 8 % trên train và giảm trên cả 3 chuỗi giữ riêng, nên được đặt làm mặc định; trôi trung bình không đổi.
Lưu ý: chạy lại cùng cấu hình có thể lệch ±0,03 m (ICP đa luồng không tất định), nên các chênh lệch nhỏ hơn mức đó
chỉ là nhiễu.

Bộ chọn tự động (`--select`: mỗi frame chạy thêm ICP kiểu cũ, giữ pose khớp local map tốt hơn) **không** giúp:
trung bình 0,65 → 0,69–0,74 m và chậm hơn 30 %. Khi depth méo, pose sai vẫn có thể khớp đẹp, nên điểm khớp
từng frame không chọn được pose đúng. Tuỳ chọn vẫn giữ trong code, tắt mặc định.

#### Kết quả cả chuỗi, không đặt lại (đường đỏ thuần tuý như khi chạy `odom:=true`)

| | ATE trung bình 7 chuỗi | Trôi trung bình |
|---|---|---|
| Depth dự đoán, bản cũ | 2,98 m | 16,8 % |
| Depth dự đoán, bản mới | 2,68 m | 14,6 % |
| Depth thật, bản mới | 2,42 m | 14,0 % |

Nhận xét:
- Trên các đoạn liền mạch, bản mới giảm ATE **24 %** (0,85 → 0,65 m) và số lần mất bám ×4 so với bản cũ.
  Lớn nhất ở `zoom_walking_far` (1,27 → 0,52 m) và `zoom_hot_obj_dark_move` (0,51 → 0,32 m).
- Depth dự đoán chỉ kém depth thật 0,13 m ATE và 2,8 điểm % trôi. Riêng `zoom_sixdof_bright` (valid, phòng sáng,
  6 bậc tự do) là ngoại lệ: RPE 24 cm so với 4,5 cm, **mạng là nút thắt** ở loại cảnh này.
- `no_zoom_dim`, `no_zoom_dark`, `zoom_move_forward` trôi 12–20 % kể cả với depth thật: còn những chỗ đứt nhỏ
  hơn ngưỡng, VICON nhiễu, và đoạn camera chỉ nhìn sàn/tường phẳng.
- Mức sàn: ICP trực tiếp (depth thật) so với VICON vẫn lệch khoảng 1–2° trên cặp frame cách 5–30 frame: nhiễu của
  VICON + đồng bộ thời gian.
- Đã thử và **không** giúp: điểm đặc trưng ORB trên ảnh nhiệt (sai 1,6–5,2°, kém ICP), đăng ký toàn cục FPFH để bắc
  qua chỗ đứt, đóng vòng `--loop` (0,57 → 0,58 m), bản đồ 5 hoặc 10 keyframe, siết ngưỡng bước nhảy về 6–10 cm.

## 3. Xem trong RViz2

File cấu hình `rviz/thermal_depth.rviz` đã dựng sẵn:
- Fixed Frame: `world`
- Grid, TF, đám mây điểm dự đoán, quỹ đạo GT
- 4 khung ảnh: Thermal, T-RefNet (đã kéo giãn độ tương phản), Depth dự đoán, Depth GT. Khung Abs error và Ground-truth cloud đang tắt, bật bằng checkbox.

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

Tốc độ đo trên Quadro M1200 (`no_zoom_dark2`, 200 frame, `rate:=0`, có odometry, không mở RViz):

| | Mạng (ms) | Odometry (ms) | Tổng mỗi frame (ms) | FPS cả hệ thống |
|---|---|---|---|---|
| Chạy lại cả cửa sổ 5 frame (`encoder_cache:=false`) | 135 | 27 | 180 | 5,6 |
| Bộ nhớ đệm encoder (mặc định) | 49 | 26 | 92 | 10,8 |

Kiểm thử tự động (không cần ROS, khoảng 7 giây). Gồm 19 test: đọc dữ liệu, quy ước pose, chiếu point cloud,
các chỉ số, bộ nhớ đệm encoder so với bản gốc, và odometry trên một căn phòng giả có chuyển động biết trước.

```zsh
~/t2d_venv/bin/python -m pytest ros2_ws/src/thermal_depth_sim/test -q
```

## 5. Những điểm đã xác minh từ mã nguồn và dữ liệu (mục 9 của kế hoạch)

| Câu hỏi | Kết quả |
|---|---|
| Cấu trúc T-RefNet | `PreNormalizeNet` trong `liquid_network/DispNet.py`: Conv3×3(1→16)–ReLU–Conv3×3(16→16)–ReLU–Conv3×3(16→8)–ReLU–Conv3×3(8→1)–Sigmoid. Một nhánh đầu ra, giá trị trong [0,1]. Repo không có nhánh color-map 8-bit riêng cho ORB. |
| Tiền xử lý | Đọc PNG 16-bit, chia cho 16383 (dữ liệu 14-bit), INTER_AREA resize về 256×320. Cửa sổ 5 frame liên tiếp. |
| Khối hồi quy | `TemporalAggregator` (Liquid / LTC) trong `temporal_liquid.py`, đặt ở bottleneck: proj_in 320→128 kênh, 64 neuron ẩn, proj_out 128→320. |
| Đơn vị độ sâu | Mét, cho cả Depth_T và depth dự đoán (khoảng 0,5–8 m). 0 = pixel không hợp lệ. |
| Intrinsics | `cam_T.txt` lưu K đã nhân 0,5 (K[2,2] = 0,5), nên node chia cho K[2,2]: fx ≈ 235, fy ≈ 235, cx ≈ 157, cy ≈ 128 cho ảnh 320×256 (FOV ngang ≈ 68,5°). |
| Ghép cặp frame | Theo tên file (`1.png` ↔ `1.npy`), sắp xếp theo số. `poses_T.txt` có 1 dòng cho mỗi frame, dạng ma trận 3×4 → world, nhưng là pose của **thân (body) VICON theo quy ước ROS** (x tiến, y trái, z lên), không phải khung quang học. Node nhân thêm `BODY_FROM_OPTICAL` (`core.py`), ước lượng bằng hiệu chỉnh hand-eye trên 4 chuỗi train: đổi trục, camera nghiêng khoảng 2,8°, tâm quang học nằm sau 20 cm và lệch phải 8 cm so với gốc VICON. Dòng k ứng với frame k+1 (`pose_offset:=1`). Kiểm tra: sai số quay tương đối 2,2° khi đổi trục, 14,5° khi không; phần lệch tâm giảm sai số tịnh tiến tương đối 15–25 % trên các chuỗi valid. |
| Frame lặp | Dataset có các frame nhiệt bị lặp liên tiếp (ví dụ `zoom_move_forward` 1 = 2 = 3), do dữ liệu được ghi nhanh hơn tốc độ của camera nhiệt. Không phải lỗi pipeline. |

## 6. Gỡ lỗi

- `ModuleNotFoundError: torch`: venv chưa được bật trước khi `colcon build` / `ros2 launch`. Bật venv, rồi build lại.
- `repo_root ... has no liquid_network/`: truyền `repo_root:=$HOME/thermal_slam/thermal2depth` hoặc `export T2D_REPO=...`.
- `size mismatch` khi nạp checkpoint: checkpoint khác cấu hình (temporal_ch, liquid_hidden). Dùng đúng `eff_liq_rat_64`.
- RViz báo "No transform from thermal_optical to world": node chưa chạy, hoặc Fixed Frame không phải `world`.
- Chạy chậm: đặt `device:=cuda`, tăng `cloud_stride`, giảm `rate`.
- RViz2 crash ngay với `symbol lookup error ... /snap/core20/...` khi chạy từ terminal của VS Code (bản snap): terminal đó rò biến môi trường của snap. Chạy từ terminal thường, hoặc thêm trước lệnh:
  `env -u GTK_PATH -u GTK_EXE_PREFIX -u GTK_IM_MODULE_FILE -u GIO_MODULE_DIR -u GDK_PIXBUF_MODULEDIR -u GDK_PIXBUF_MODULE_FILE -u GSETTINGS_SCHEMA_DIR -u LOCPATH -u SNAP -u SNAP_LIBRARY_PATH ros2 launch ...`
- `odom:=true` báo thiếu `open3d`: `pip install open3d "numpy<2"` trong venv (numpy 2 làm hỏng torch 2.5.1 / cv_bridge).
