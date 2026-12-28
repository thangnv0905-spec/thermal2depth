# Dàn ý báo cáo đồ án

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

**Tên đề tài (gợi ý):** Ước lượng độ sâu từ ảnh nhiệt bằng mạng hồi quy và ứng dụng cho định vị trong mô phỏng ROS 2

Ký hiệu trong dàn ý:
- ✅ đã có số liệu/hình
- 🟡 cần làm thêm (nhóm B)
- 📄 vị trí file trong repo hoặc `~/t2d_out/`

Số trang ghi cho mỗi chương chỉ là ước lượng, tổng khoảng 60–70 trang.

---

## Mở đầu (2–3 trang)

✅ Bản nháp: 📄 `docs/mo_dau.md`.

- **Đặt vấn đề:**
  - UAV và robot hoạt động trong bóng tối, khói, bụi thì camera RGB thất bại.
  - Camera nhiệt không cần ánh sáng.
  - Camera nhiệt non-radiometric rẻ, nhưng ảnh khó dùng: dải động lớn, độ sáng tự co giãn (AGC), ít kết cấu.
- **Mục tiêu đồ án:**
  1. Tái tạo và đánh giá lại mô hình thermal-to-depth (EfficientNet-B0 + khối hồi quy RC + T-RefNet) của bài báo Şahin et al. (arXiv 2603.14998).
  2. Xây dựng hệ thống mô phỏng ROS 2: phát lại dữ liệu, suy luận depth, point cloud, hiển thị trên RViz2.
  3. Tự tính quỹ đạo camera (visual odometry) từ depth dự đoán, đánh giá với VICON.
  4. Thử cải thiện mạng cho odometry (fine-tune hình học) và phân tích kết quả.
- **Phạm vi:** dữ liệu ghi sẵn, chạy offline. Không bay UAV thật, không train lại từ đầu.
- **Đóng góp chính** (tóm tắt 4–5 gạch đầu dòng, lấy từ phần Kết luận).
- **Bố cục báo cáo.**

## Chương 1. Tổng quan (8–10 trang)

✅ Bản nháp: 📄 `docs/chuong1_tong_quan.md` (còn các mục **[CẦN KIỂM TRA]** cần đối chiếu với bài báo gốc).

1.1. **Camera nhiệt**
- Nguyên lý LWIR.
- Radiometric và non-radiometric, có thể dùng lại Fig. 3a của bài báo.
- Các khó khăn: AGC, NUC, nhiễu, ít đặc trưng.

1.2. **Ước lượng độ sâu đơn ảnh**
- Có giám sát và tự giám sát.
- Mạng nền tảng train trên RGB: ZoeDepth, DepthAnything-V2.

1.3. **Ước lượng độ sâu từ ảnh nhiệt**
- Shin et al. (tự giám sát), MSDFNet, Ye et al.
- Bài báo gốc: T-RefNet + khối hồi quy (ConvGRU / RC).

1.4. **Định vị thị giác với ảnh nhiệt**
- ORB-SLAM3, thermal-depth odometry, các hướng xử lý NUC (tóm tắt Fig. 2 của bài báo).
- Odometry dựa trên ICP / point cloud.

1.5. **Kết luận chương:** khoảng trống mà đồ án giải quyết.

## Chương 2. Cơ sở lý thuyết (10–12 trang)

✅ Bản nháp đầy đủ: 📄 `docs/chuong2_co_so_ly_thuyet.md` (10 mục, phương trình (2.1)–(2.6), 24 tài liệu tham khảo).

2.1. **Mạng tích chập và encoder–decoder**
- EfficientNet-B0.
- Decoder kiểu DispNet, nhiều tỉ lệ.

2.2. **Mạng hồi quy cho chuỗi ảnh**
- ConvGRU.
- Reservoir computing và nơ-ron LIF / liquid time-constant. Phương trình (1)–(3) trong bài báo.

2.3. **T-RefNet:** mạng 3 lớp tích chập làm sạch và chuẩn hoá ảnh nhiệt.

2.4. **Hàm mất mát**
- SILog (0,9), SSIM (0,4), ordinal (0,1), smoothness (0,1).

2.5. **Chỉ số đánh giá depth:** AbsRel, RMSE, a1/a2/a3, kèm công thức.

2.6. **Hình học camera**
- Mô hình pinhole, ma trận K.
- Chiếu depth thành point cloud.
- Phép biến đổi SE(3).

2.7. **Đăng ký point cloud**
- ICP point-to-point và point-to-plane.
- Hàm robust Tukey.
- Keyframe, bản đồ cục bộ.

2.8. **Chỉ số đánh giá quỹ đạo**
- ATE (căn chỉnh Umeyama), RPE, drift %.

2.9. **ROS 2:** node, topic, TF, `PointCloud2`, RViz2.

## Chương 3. Thiết kế và xây dựng hệ thống (12–15 trang)

✅ Bản nháp đầy đủ: 📄 `docs/chuong3_thiet_ke.md` (10 bảng, 5 hình).

3.1. **Tổng quan kiến trúc**
- ✅ Sơ đồ hệ thống. 📄 `docs/figures/so_do_kien_truc.png` (bản vector: `.pdf`, `.svg`; vẽ lại bằng `docs/figures/make_architecture.py`).

3.2. **Dữ liệu**
- Dataset thermal-to-depth: FLIR Boson+ 640×512, depth căn theo ảnh nhiệt, VICON.
- 24 chuỗi. Train: 16 chuỗi khoảng 59,5 nghìn frame (một chuỗi trong `train.txt` không có dữ liệu). Valid: 5 chuỗi, 9.679 frame. Test: 4 chuỗi, 8.907 frame. 15 chuỗi có pose VICON.
- ✅ Các điểm cần lưu ý: `zoom_semi_bright` nằm ở cả train và test; frame nhiệt bị lặp; K đã nhân 0,5; pose là pose body chứ không phải optical. 📄 `CHANGES.md` mục 5.

3.3. **Mạng depth**
- Cấu hình `eff_liq_rat_64`: EfficientNet-B0, khối liquid 64 nơ-ron, T-RefNet, đầu vào 256×320, clip 5 frame.
- 4,56 triệu tham số, riêng khối hồi quy khoảng 58 nghìn.
- ✅ Chọn bản EMA thay cho bản thô: AbsRel trên các chuỗi test yếu giảm từ 0,239 xuống 0,173. 📄 `CHANGES.md` mục 4.

3.4. **Gói ROS 2 `thermal_depth_sim`**
- Node phát lại chuỗi ảnh, suy luận, publish ảnh nhiệt, ảnh T-RefNet, depth, `CameraInfo`, `PointCloud2`, TF, quỹ đạo VICON.
- Bảng tham số launch. 📄 `ros2_ws/README.md` mục 2.
- Hiệu chỉnh phép đổi trục body→camera: lệch tâm 20 cm, nghiêng 2,8°, `pose_offset` = 1.

3.5. **Visual odometry từ depth**
- Thuật toán 5 bước: bỏ frame lặp → point cloud → ICP thô–mịn với bản đồ 3 keyframe, hàm Tukey → loại bước vô lý → thêm keyframe khi đi 40 cm hoặc quay 5°.
- ✅ Mã giả (Algorithm) như bài báo. 📄 `docs/ma_gia_odometry.md` (3 thuật toán, lời giải thích, bản LaTeX).
- ✅ Lưu đồ thuật toán. 📄 `docs/figures/luu_do_odometry.png` (bản vector: `.pdf`, `.svg`; vẽ lại bằng `docs/figures/make_odometry_flow.py`).
- Tối ưu khi chạy luồng: bộ nhớ đệm đặc trưng encoder (mỗi frame chỉ encode một lần).
- Xử lý **đứt bản ghi**: phát hiện từ VICON, đặt lại quỹ đạo (re-anchor), chấm theo từng đoạn.
- 📄 `ros2_ws/src/thermal_depth_sim/thermal_depth_sim/odometry.py`.

3.6. **Công cụ đánh giá offline**
- `eval_odometry.py`, `sweep_odometry.py`, `tune_odometry.py`, `eval_valid.py`, `eval_table2.py`.

3.7. **Fine-tune hình học (thử nghiệm)**
- Loss nhất quán hình học giữa cặp frame, dùng pose VICON.
- Loss pháp tuyến.
- Đóng băng BatchNorm.

## Chương 4. Thực nghiệm và đánh giá (15–18 trang)

✅ Bản nháp đầy đủ: 📄 `docs/chuong4_ket_qua.md` (15 bảng, 5 hình; còn thiếu ảnh chụp RViz – Hình 4.3).

4.1. **Môi trường thực nghiệm:** Ubuntu 24.04, ROS 2 Jazzy, PyTorch 2.5.1, GPU Quadro M1200 4 GB.

4.2. **Độ chính xác depth: tái tạo Bảng II** ✅ 📄 `CHANGES.md`, `~/t2d_out/table2/tables.md`

- Bảng chính:

  | Mô hình | AbsRel | RMSE | a1 | a2 | a3 | Tham số | ms/frame |
  |---|---|---|---|---|---|---|---|
  | ZoeDepth | 0,305 | 1,743 | 0,379 | 0,673 | 0,856 | 343,8 M | 1302 |
  | DepthAnything-V2 | 0,318 | 1,310 | 0,555 | 0,800 | 0,888 | 24,8 M | 170 |
  | Eff-B0+RC (tái tạo) | 0,080 | 0,419 | 0,921 | 0,958 | 0,977 | 4,6 M | 125 |
  | Eff-B0+RC (bài báo) | 0,076 | 0,439 | 0,929 | 0,965 | 0,981 | | |

- Bảng theo từng chuỗi, bảng bỏ `zoom_semi_bright` (AbsRel 0,187), bảng căn tỉ lệ theo median.
- ✅ Hình kiểu Fig. 4. 📄 `~/t2d_out/table2/fig_table2.png`
- Thảo luận:
  - Mạng RGB không hiểu ảnh nhiệt.
  - Hiệu ứng rò dữ liệu của `zoom_semi_bright`.
  - Bài báo có thể đã căn tỉ lệ cho mạng RGB.
  - Chuỗi `aggresive` yếu.

4.3. **Kết quả trên tập valid theo chuỗi** ✅ AbsRel 0,101, RMSE 0,511 (`final15_valid.log`).

4.4. **Mô phỏng ROS 2**
- 🟡 Ảnh chụp RViz: point cloud, đường xanh/đỏ.
- ✅ Bảng tốc độ toàn hệ thống (`ros2_ws/README.md` mục 4): mạng 49 ms + odometry 26 ms, tổng 92 ms/frame, 10,8 FPS trên Quadro M1200. Bộ nhớ đệm encoder tăng tốc gấp 2,7 lần mà kết quả không đổi.
- ✅ Kiểm thử: 19 test pytest (`ros2_ws/src/thermal_depth_sim/test/`).

4.5. **Visual odometry**
- Bảng các phiên bản thuật toán:

  | Phiên bản (6 chuỗi) | ATE đoạn | Trôi |
  |---|---|---|
  | Ban đầu | 0,85 m | 12,6 % |
  | Cải tiến | 0,65 m | 11,2 % |
  | Thêm dò tham số | 0,60 m | 11,6 % |
  | Depth thật (cận trên) | 0,52 m | 8,4 % |

- Dò tham số chỉ trên train, kiểm tra trên các chuỗi giữ riêng. Bộ chọn tự động bị loại.
- Bảng 15 chuỗi chia 3 nhóm (gốc / C-1000 / depth thật). 📄 `~/t2d_out/final15_*.log`
- ✅ Hình quỹ đạo từng chuỗi. 📄 `~/t2d_out/odom/*/trajectory.png`
- Phân tích:
  - Ngay cả với depth thật, ATE vẫn còn 0,42 m, tức thuật toán (không có đóng vòng) là giới hạn chính.
  - Chuỗi đi thẳng hoặc đi xa trôi ít; chuỗi quay mạnh trôi nhiều.

4.6. **Fine-tune hình học**
- Ba lần chạy A/B/C.
- Vai trò của BatchNorm.
- Kết quả: depth tốt hơn rất ít, odometry trên chuỗi giữ riêng kém đi → giữ mạng gốc.
- Bài học về giao thức đánh giá: chọn checkpoint chỉ trên train.

4.7. **So sánh với bài báo:** điểm giống và khác.
- Bài báo dùng ORB-SLAM3, mình dùng ICP.
- Bài báo đo ATE 0,11–0,39 m trên các chuỗi riêng của họ.

## Kết luận và hướng phát triển (2–3 trang)

✅ Bản nháp: 📄 `docs/ket_luan.md`.

- **Đã làm được:**
  - Tái tạo Bảng II: sai lệch so với bài báo dưới 0,005.
  - Hệ thống ROS 2 hoàn chỉnh.
  - Odometry đã đánh giá trên 15 chuỗi.
  - Phân tích trung thực về rò dữ liệu và giới hạn của thuật toán.
- **Hạn chế:**
  - Chưa có đóng vòng.
  - Chuyển động mạnh (`aggresive`) vẫn yếu.
  - Chưa chạy trên phần cứng nhúng.
  - Không tái tạo được Bảng I (VIVID++ / GRU).
- **Hướng phát triển:**
  - ORB-SLAM3 RGB-D với ảnh T-RefNet.
  - Đồ thị pose và đóng vòng.
  - Train lại với cách chia dữ liệu sạch.
  - Tối ưu hoá cho Jetson.

## Tài liệu tham khảo

Lấy từ danh sách tham khảo của bài báo ([11] ORB-SLAM3, [13] Shin, [21] VIVID++, [27] LTC, [29] ZoeDepth, [30] DepthAnything-V2…), cộng thêm Open3D, ROS 2, Umeyama.

## Phụ lục

✅ Bản nháp: 📄 `docs/phu_luc.md`.

- A. Hướng dẫn cài đặt và chạy (rút từ `ros2_ws/README.md`).
- B. Danh sách script. 📄 `CHANGES.md` mục 6.
- C. Bảng đầy đủ 15 chuỗi odometry, bảng Table II đầy đủ.

---

## Việc cần làm thêm để đủ hình và bảng (nhóm B)

| # | Việc | Dùng ở |
|---|---|---|
| 1 | ~~Sơ đồ kiến trúc hệ thống~~ (đã có) | 3.1 |
| 2 | ~~Sơ đồ thuật toán odometry (lưu đồ)~~ (đã có) | 3.5 |
| 3 | Ảnh chụp RViz2 (2–3 ảnh) | 4.4 |
| 4 | ~~Bảng tốc độ toàn hệ thống~~ (đã có) | 4.4 |
| 5 | Hình quỹ đạo chọn lọc: `no_zoom_dark2`, `zoom_walking_far`, `zoom_hot_obj_dark_move` | 4.5 |
| 6 | Video demo (script `run_demo.sh` đã có) | Bảo vệ |

## Câu hỏi hội đồng có thể hỏi

1. Vì sao số của em gần bài báo nhưng không bằng hẳn? (cách chấm, checkpoint, lấy mẫu)
2. `zoom_semi_bright` nằm trong cả train và test thì kết quả còn tin được không? (trình bày dòng "bỏ `semi_bright`": 0,187)
3. Vì sao không dùng ORB-SLAM3 như bài báo? (ICP dùng trực tiếp depth, dễ phân tích; ORB-SLAM3 là hướng tiếp theo)
4. Vì sao fine-tune không cải thiện? (độ lệch BatchNorm, thiếu dữ liệu pose, thuật toán odometry mới là giới hạn chính)
5. Mô hình chạy thời gian thực được không? (Trên GPU cũ Quadro M1200: mạng 46 ms, khoảng 20 FPS; cả hệ thống 10,8 FPS nhờ bộ nhớ đệm encoder)
6. RC khác GRU thế nào, vì sao chọn RC? (ít tham số, khoảng 58k so với khoảng 800k; tốt hơn trên dữ liệu non-radiometric)
