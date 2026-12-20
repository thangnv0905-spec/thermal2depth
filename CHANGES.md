# Nhật ký thay đổi (review dự án, 12/2026)

Tài liệu này ghi lại mọi chỉnh sửa trong đợt review: sửa gì, ở đâu, vì sao, và kết quả đo được.

## 1. Lỗi đã sửa

| # | File | Vấn đề | Cách sửa |
|---|---|---|---|
| 1 | `local_demo.py`, `local_demo_eval.py`, `eval_full.py`, `predict_dataset.py`, `diagnose_split.py`, `liquid_network/infer_one.py`, `liquid_network/thermal_to_depth_node.py` | Mặc định dùng `eff_liq_rat_64/best_model.pt` (trọng số thô). Bản EMA cùng cấu hình tốt hơn hẳn, nhất là trên chuỗi tối (xem mục 4). | Đổi mặc định sang `checkpoints/eff_liq_rat_64/best_model_ema.pt` (lấy từ checkpoint Kaggle). Vẫn truyền được `--checkpoint` như cũ. |
| 2 | `gru/dataset.py` | Sắp xếp frame theo chuỗi ký tự (`1, 10, 100, 1000, 1001, …`), nên **chuỗi 5 frame đưa vào mạng ConvGRU không liên tiếp theo thời gian**. `liquid_network/dataset.py` đã sửa lỗi này trước đó, nhưng `gru/` thì chưa. | Sắp xếp theo số (natural sort) như `liquid_network/dataset.py`. Model GRU nào đã train bằng code cũ thì nên train lại. |
| 3 | `local_demo_eval.py` (`sorted_thermal_files`) | Hàm dùng chung sắp xếp theo chuỗi ký tự. Các script hiện tại không bị ảnh hưởng vì `pair_by_stem` sắp xếp lại, nhưng script mới gọi trực tiếp hàm này sẽ nhận sai thứ tự. | Sắp xếp theo số. `diagnose_eval.py`, script cố ý so sánh hai kiểu sắp xếp, giờ tự sắp xếp theo chuỗi ký tự cho nhánh "lexicographic". |
| 4 | `local_demo.py` | File output đặt tên theo số thứ tự cửa sổ (`depth_0001`), trong khi đó là độ sâu của **frame cuối** cửa sổ (`5.png`). | Đặt tên theo frame được dự đoán: `depth_5.npy` / `depth_5.png`. Đã chạy lại demo với checkpoint EMA. |
| 5 | `predict_dataset.py` | (a) Cache ảnh nhiệt không bao giờ được giải phóng: với stride 20, lệnh `pop` không xóa được gì, nên RAM tăng theo độ dài chuỗi. (b) Mọi panel được giữ trong RAM chỉ để ghép ảnh overview 8 frame. (c) Chạy từng cửa sổ một. (d) Panel PNG khoảng 390 KB/ảnh, chạy cả dataset ra 2,5 GB. | (a) Chỉ đọc các frame batch hiện tại cần, không cache qua batch. (b) Chỉ giữ 8 panel dùng cho overview. (c) Gom 8 cửa sổ/batch. (d) Panel lưu JPEG chất lượng 90 (khoảng 90 KB/ảnh, `--panel_format png` nếu cần ảnh không nén), thêm `--no_npy`. Thêm cột `split` vào `summary.csv`, in trung bình theo split, và cho chọn root dataset bằng biến `T2D_DATA`. |
| 6 | `eval_weak.py` | Đường dẫn dataset cố định theo máy Windows. | Đọc biến môi trường `T2D_DATA` (vẫn giữ mặc định cũ), sửa ví dụ trong docstring. |

## 2. Bổ sung

- `predict_dataset.py --save_refined`: lưu ảnh đầu ra của **T-RefNet** (`PreNormalizeNet`) và thêm cột "T-RefNet" vào panel, thành 5 cột:
  - `refined/<frame>.png`: lưu đúng như `results/*/thermal_prenorm` của tác giả (giá trị [0,1] × 255, ảnh xám). Mình đã so với `results/rat_liq_64/thermal_prenorm`: hơn 98% pixel giống hệt, số còn lại chỉ lệch 1 mức xám do làm tròn. Điều này cũng xác nhận kết quả của tác giả được tạo bằng chính checkpoint `eff_liq_rat_64/best_model_ema.pt`.
  - `refined_stretched/<frame>.png`: cùng ảnh đó nhưng kéo giãn độ tương phản 2–98%. Ảnh gốc của T-RefNet chỉ nằm trong khoảng hẹp (khoảng 0,46–0,84, phần lớn quanh 0,5), nên nếu lưu thẳng thì trông gần như xám trơn.

- `liquid_network/dataset.py`, `liquid_network/train.py`: thêm augmentation tùy chọn `--max_frame_skip` (bỏ frame ngẫu nhiên để giả lập chuyển động nhanh) và `--aug_photometric` (trôi gain/offset kiểu AGC, mờ chuyển động, nhiễu). **Mặc định tắt**, nên lệnh train cũ cho kết quả như trước.
- `liquid_network/finetune.py`: fine-tune ngắn, chạy được trên GPU 4 GB.
- `eval_weak.py`: đánh giá nhiều checkpoint (kèm flip TTA nếu muốn) trên 8 chuỗi yếu.
- `predict_dataset.py`: tạo ảnh panel *thermal | GT | dự đoán | sai số*, file `.npy` float32 (mét), `metrics.csv` từng chuỗi, `overview_<chuỗi>.jpg` và `summary.csv`.
- `requirements-inference.txt`: danh sách gói tối thiểu để chạy suy luận. `requirements.txt` cũ là pip freeze của máy ROS 1 (có `actionlib`, …) nên không cài được trực tiếp.
- `ros2_ws/`: package ROS 2 Jazzy `thermal_depth_sim` để mô phỏng trên RViz2 (xem `ros2_ws/README.md`).
- Visual odometry từ depth dự đoán: `ros2_ws/src/thermal_depth_sim/thermal_depth_sim/odometry.py` (ICP point-to-plane theo keyframe, Open3D), bật trong node bằng `odom:=true` (đường đỏ `/odom/path` trong RViz), và `eval_odometry.py` để đo ATE/drift so với VICON.

- Mô phỏng ROS 2 (đợt rà soát thứ hai):
  - **Bộ nhớ đệm encoder** (`core.DepthEstimator`, tham số `encoder_cache`): mỗi frame chỉ chạy T-RefNet và encoder một lần, lưu đặc trưng bottleneck của 5 frame gần nhất. Depth giống hệt (lệch tối đa 2,6·10⁻⁵ m trên 80 frame thật). Mạng giảm 127 → 46 ms; cả hệ thống tăng 5,6 → 10,8 FPS.
  - **Ảnh T-RefNet trên RViz** được kéo giãn theo phân vị (`core.refined_to_u8`, tham số `refined_stretch`). Trước đây ảnh gần như xám trơn: độ lệch chuẩn 6,6 so với 52,8 hiện nay.
  - `run_demo.sh`: chạy demo bằng một lệnh.
  - 19 kiểm thử pytest trong `ros2_ws/src/thermal_depth_sim/test/`.
  - `requirements-inference.txt` thêm `open3d`, `matplotlib`, `pytest`.

## 3. Thay đổi trong git

- `.gitignore`: bỏ qua file `.npy` của từng frame (`predictions_out/*/depth_pred/`, khoảng 1,2 GB, tạo lại bằng `predict_dataset.py`). Ảnh panel của từng frame (3.608 ảnh JPG, khoảng 340 MB), ảnh overview, `metrics.csv` và `summary.csv` **có** trong git, nên clone về là xem được ngay. Bỏ qua thêm thư mục build của colcon và `.venv/`.
- Bỏ khỏi git hai trọng số fine-tune `checkpoints/finetune_motion_aug/*.pt` (37 MB) vì chúng kém hơn bản EMA. File vẫn còn trên máy, `log.csv` vẫn được giữ trong git.
- `demo_out/depth_0001.*` được thay bằng `demo_out/depth_5.*`.
- Bỏ khỏi git các file `__pycache__/*.pyc` đã lỡ commit trước đó (file sinh tự động khi chạy Python).

## 4. Kết quả đo được

Ảnh độ sâu của cả 24 chuỗi đã được tạo lại bằng checkpoint EMA (`predict_dataset.py --split all --stride 20`, khoảng 11 phút trên Quadro M1200). AbsRel trung bình theo split, xem `predictions_out/summary.csv`:

| Split | Số chuỗi | `best_model.pt` (cũ) | `best_model_ema.pt` (mới) |
|---|---|---|---|
| test | 4 | 0.195 | **0.147** |
| valid | 5 | 0.126 | **0.106** |
| train | 15 | 0.042 | **0.033** |

Không chuỗi nào kém đi. Chuỗi cải thiện nhiều nhất là `no_zoom_dark2` (0.228 → 0.075) và `no_zoom_dark` (0.130 → 0.071).
Chuỗi còn yếu: `aggresive` 0.344, `room_cold_obj_2` 0.150, `aggresive2` 0.135, `zoom_sixdof_bright` 0.122.

Bảng dưới là AbsRel trên 8 chuỗi yếu, cứ 30 frame lấy 1 (xem `eval_weak_baseline.csv`):

| | `best_model.pt` (cũ) | `best_model_ema.pt` (mới) |
|---|---|---|
| 3 chuỗi test yếu (aggresive, aggresive2, no_zoom_dark2) | 0.239 | **0.173** |
| 5 chuỗi valid (room_cold_obj_2, zoom_sixdof_bright, no_zoom_dark, move_back, random) | 0.124 | **0.104** |
| no_zoom_dark2 | 0.236 | **0.072** |

Các thử nghiệm **không** giúp được:
- Flip TTA: ±0.002.
- Fine-tune 3.000 bước có augmentation chuyển động/AGC: AbsRel trên tập valid tăng từ 0.0993 lên 0.1008 ở bước 2.000. Lần chạy dừng ở khoảng bước 2.300 (exit code 4) và bị bỏ.

### Lỗi sửa kèm: hướng camera trong mô phỏng

Node từng dùng `poses_T.txt` như pose camera quang học, nên trong RViz camera "nhìn lên trời" và point cloud dựng đứng phía trên lưới. Nay mặc định đổi khung body → optical (`pose_convention:=body`).

### Visual odometry từ depth dự đoán

Chi tiết thuật toán, ý nghĩa các chỉ số và bảng đầy đủ: `ros2_ws/README.md` mục 2.1.

Dataset có những chỗ **đứt bản ghi** (mất frame: camera nhảy > 1 m, quay 50–70° giữa hai frame liền nhau). Không odometry nào bắc cầu được, và mỗi chỗ đứt làm hướng lệch vĩnh viễn. `odometry.detect_gaps()` tìm chúng từ VICON; `eval_odometry.py --reanchor` chấm từng đoạn liền mạch; `odom_reanchor:=true` hiển thị từng đoạn trong RViz.

| Depth dự đoán, 6 chuỗi (trừ no_zoom_dark2) | ATE theo đoạn | Trôi theo đoạn | ATE cả chuỗi (7 chuỗi) |
|---|---|---|---|
| Bản đầu (frame-to-keyframe) | 0,85 m | 12,6 % | 2,98 m |
| Bản mới (bỏ frame lặp, ICP thô→mịn, Tukey, bản đồ 3 keyframe, chặn bước nhảy) | 0,65 m | 11,2 % | 2,68 m |
| Bản mới với depth thật (cận trên) | 0,52 m | 8,4 % | 2,42 m |
| Bản mới + tham số dò trên train (`kf_trans 0,4`, `kf_rot 5`, mặc định hiện tại) | 0,60 m | 11,6 % | – |

Tham số được dò bằng `tune_odometry.py` **chỉ trên 4 chuỗi train**, rồi kiểm tra một lần trên `zoom_sixdof_bright`, `no_zoom_dark`, `no_zoom_dark2`: cả 3 đều tốt lên (0,87 → 0,81, 0,87 → 0,86, 0,52 → 0,16 m). Bộ chọn tự động `--select` (thêm ICP kiểu cũ mỗi frame) làm kém đi nên tắt mặc định.

Đã thử fine-tune mạng depth cho odometry (`liquid_network/finetune_geo.py`, `geo_losses.py`). Hàm loss gồm nhất quán hình học giữa cặp frame (dùng pose VICON) và pháp tuyến. Bắt buộc dùng `--freeze_bn`: không đóng băng BatchNorm thì cả depth lẫn odometry đều kém đi. Kết quả với `checkpoints/ft_geo_c/ema_step1000.pt` trên cả 15 chuỗi có pose (ATE theo đoạn):

| Nhóm | Mạng gốc | Fine-tune C-1000 | Depth thật |
|---|---|---|---|
| 4 chuỗi dùng để dò tham số | 0,48 m | 0,60 m | 0,56 m |
| 8 chuỗi train còn lại | 0,75 m | 0,61 m | 0,37 m |
| 3 chuỗi giữ riêng (valid/test) | 0,57 m | 0,67 m | 0,36 m |
| Cả 15 chuỗi | 0,64 m | 0,62 m | 0,42 m |

Trên valid, depth tốt hơn rất ít (AbsRel 0,1013 → 0,1009, RMSE 0,511 → 0,502). Tuy vậy, ở 3 chuỗi giữ riêng, odometry kém đi; riêng `no_zoom_dark2` trôi 19 % → 49 %. Vì thế **giữ mạng gốc làm mặc định**.

Sửa kèm trong cách đo: phép đổi trục body→camera được hiệu chỉnh (lệch tâm 20 cm, nghiêng 2,8°), `pose_offset` = 1, loại thêm các frame VICON lật hướng, bắt đầu ở frame VICON hợp lệ đầu tiên.

### Tái tạo Bảng II của bài báo

Bài báo không ghi Bảng II chấm trên tập nào. Chấm lại `eff_liq_rat_64/best_model_ema.pt` trên cả 8.891 frame của `test.txt`, lấy trung bình theo frame (`liquid_network/eval_valid.py --list test.txt --stride 1`), thì ra AbsRel 0,080, RMSE 0,420, a1 0,921. Bài báo ghi 0,076 / 0,439 / 0,929, nên Bảng II gần như chắc chắn được chấm như vậy. Khoảng cách giữa các frame trong clip (`--clip_stride` 1 hay 3) không làm đổi kết quả.

`eval_table2.py` chấm thêm hai mạng train trên ảnh RGB, dùng cùng frame, cùng depth thật 256×320 và cùng `utils.evaluate_metrics`. Hai mạng là `Intel/zoedepth-nyu` và `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`. Để chạy được cần `pip install transformers==4.48.3`; bản 5.x đòi PyTorch ≥ 2.6. Ảnh nhiệt được kéo giãn theo phân vị 1–99 % thành ảnh 8-bit, rồi đưa vào mạng dưới dạng ảnh xám 3 kênh hoặc tô bảng màu inferno. Bảng dưới lấy biến thể tốt hơn cho mỗi mạng (inferno cho cả hai). Kết quả trên 1.779 frame (lấy 1 trên 5 frame):

| Mô hình | AbsRel | RMSE | a1 | a2 | a3 | Tham số | ms/frame (M1200) |
|---|---|---|---|---|---|---|---|
| ZoeDepth | 0,305 | 1,743 | 0,379 | 0,673 | 0,856 | 343,8 M | 1302 |
| DepthAnything-V2 | 0,318 | 1,310 | 0,555 | 0,800 | 0,888 | 24,8 M | 170 |
| Eff-B0+RC | **0,080** | **0,419** | **0,921** | **0,958** | **0,977** | 4,6 M | 125 |

- Bỏ `zoom_semi_bright` (chuỗi này có cả trong train) thì AbsRel là 0,319 / 0,471 / 0,187.
- Nếu căn tỉ lệ theo median cho từng frame, số của hai mạng RGB (0,267 và 0,246) gần với số bài báo ghi (0,243 và 0,267). Có thể bài báo đã căn tỉ lệ nhưng không nói ra.
- Toàn bộ bảng nằm ở `~/t2d_out/table2/tables.md`; hình kiểu Fig. 4 là `fig_table2.png`.
- Các dòng Shin [13] và các bản GRU không chấm lại được, vì không có checkpoint tương ứng. Code ConvGRU có trong `gru/`, nhưng muốn có các dòng đó phải train lại.

## 5. Những điều cần biết về dữ liệu

- `zoom_semi_bright` có trong cả `train.txt` và `test.txt`, nên điểm test của chuỗi này (khoảng 0.04) đẹp hơn thực tế.
- Dataset có các frame nhiệt bị lặp liên tiếp (ví dụ `zoom_move_forward`: 1 = 2 = 3, 10 = 11). Lý do có thể là dữ liệu được ghi nhanh hơn tốc độ chụp của camera nhiệt.
- `cam_T.txt` lưu ma trận K đã nhân 0,5 (K[2,2] = 0,5), nên phải chia cho K[2,2] trước khi dùng.
- `poses_T.txt`: mỗi frame 1 pose, dạng ma trận 3×4 → world, nhưng là pose **body theo quy ước ROS** (x tiến, y trái, z lên), không phải khung camera quang học. Phải nhân thêm `BODY_FROM_OPTICAL` (xem `ros2_ws/.../core.py`). VICON có lúc nhảy vọt (`no_zoom_dark2`: 54 frame nhảy > 0,2 m, lớn nhất 4,9 m). File không có ký tự xuống dòng ở cuối nên `wc -l` đếm thiếu 1 dòng.
- Thư mục `results/` trên Kaggle là ảnh test của tác giả, tạo bằng `liquid_network/test.py` (`STRIDE=3`) trên 4 chuỗi test. Ảnh được **xếp theo thứ tự chữ cái** của tên file (1, 10, 100, 1000, …) vì code gốc sắp xếp bằng `files.sort()`. Dự án không dùng thư mục này.
- `checkpoints/best_model_ema.pt` ở thư mục gốc có cấu hình **khác** (temporal_ch 32), dùng cho các script `diagnose_*`, `eval_fixed.py`, `scan_contrast.py`. Không dùng được thay cho `eff_liq_rat_64`.
- Các kết quả cũ trong `eval_all_out/`, `eval_indoor_out/`, `eval_test_out/`, `demo_out_eval/` được tính bằng `best_model.pt` cũ và chưa được chạy lại.
- Chuỗi `aggresive` vẫn yếu (AbsRel khoảng 0.31–0.34) do chuyển động camera quá mạnh so với dữ liệu train. Bài báo cũng nêu đây là hạn chế.

## 6. Các script trong repo

| Nhóm | Script | Dùng để |
|---|---|---|
| Train / test (gốc của tác giả) | `liquid_network/train.py`, `train.sh`, `test.py`, `test.sh`; bản ConvGRU trong `gru/` | Train và test mạng |
| Đánh giá depth | `liquid_network/eval_valid.py` | AbsRel / RMSE / a1–a3 của nhiều checkpoint, theo từng chuỗi, trên `valid.txt` hoặc `test.txt` |
| | `eval_table2.py` | Tái tạo Bảng II: so với ZoeDepth và DepthAnything-V2, kèm hình kiểu Fig. 4 |
| | `predict_dataset.py`, `eval_weak.py`, `eval_full.py`, `summarize_subset.py` | Ảnh panel và metric của cả dataset, các chuỗi yếu, từng frame |
| Fine-tune | `liquid_network/finetune.py` (motion aug), `finetune_geo.py` + `geo_losses.py` (nhất quán hình học) | Thử nghiệm, cả hai đều **không** tốt hơn `eff_liq_rat_64` |
| Odometry | `eval_odometry.py`, `sweep_odometry.py`, `tune_odometry.py`, `precompute_depth.py` | Chấm odometry với VICON, so nhiều cấu hình, dò tham số trên train, tạo cache depth |
| ROS 2 | `ros2_ws/src/thermal_depth_sim/` | Mô phỏng và RViz2, xem `ros2_ws/README.md` |
| Demo | `run_demo.sh` (RViz2 + odometry, một lệnh), `local_demo.py`, `local_demo_eval.py`, `liquid_network/infer_one.py` | Chạy nhanh trên một chuỗi |
| Kiểm thử | `ros2_ws/src/thermal_depth_sim/test/` | `python -m pytest ros2_ws/src/thermal_depth_sim/test -q` |
| Chẩn đoán cũ (giữ để tham khảo) | `check_checkpoint.py`, `check_thermal.py`, `inspect_checkpoints.py`, `diagnose_*.py`, `eval_fixed.py`, `scan_contrast.py`, `preview_thermal.py` | Dùng khi điều tra lỗi checkpoint, thứ tự frame, độ tương phản. Một số script dùng `checkpoints/best_model_ema.pt` (temporal_ch 32), xem mục 5 |

Kết quả và cache của các script odometry / đánh giá ghi vào `~/t2d_out/` (ngoài repo). Thư mục cache depth `~/t2d_out/cache/` xoá được bất cứ lúc nào, vì sẽ được tạo lại khi cần.
