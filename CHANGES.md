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

## 5. Những điều cần biết về dữ liệu

- `zoom_semi_bright` có trong cả `train.txt` và `test.txt`, nên điểm test của chuỗi này (khoảng 0.04) đẹp hơn thực tế.
- Dataset có các frame nhiệt bị lặp liên tiếp (ví dụ `zoom_move_forward`: 1 = 2 = 3, 10 = 11). Lý do có thể là dữ liệu được ghi nhanh hơn tốc độ chụp của camera nhiệt.
- `cam_T.txt` lưu ma trận K đã nhân 0,5 (K[2,2] = 0,5), nên phải chia cho K[2,2] trước khi dùng.
- `poses_T.txt`: mỗi frame 1 pose, dạng ma trận 3×4 camera→world (kiểu KITTI). File không có ký tự xuống dòng ở cuối nên `wc -l` đếm thiếu 1 dòng.
- Thư mục `results/` trên Kaggle là ảnh test của tác giả, tạo bằng `liquid_network/test.py` (`STRIDE=3`) trên 4 chuỗi test. Ảnh được **xếp theo thứ tự chữ cái** của tên file (1, 10, 100, 1000, …) vì code gốc sắp xếp bằng `files.sort()`. Dự án không dùng thư mục này.
- `checkpoints/best_model_ema.pt` ở thư mục gốc có cấu hình **khác** (temporal_ch 32), dùng cho các script `diagnose_*`, `eval_fixed.py`, `scan_contrast.py`. Không dùng được thay cho `eff_liq_rat_64`.
- Các kết quả cũ trong `eval_all_out/`, `eval_indoor_out/`, `eval_test_out/`, `demo_out_eval/` được tính bằng `best_model.pt` cũ và chưa được chạy lại.
- Chuỗi `aggresive` vẫn yếu (AbsRel khoảng 0.31–0.34) do chuyển động camera quá mạnh so với dữ liệu train. Bài báo cũng nêu đây là hạn chế.
