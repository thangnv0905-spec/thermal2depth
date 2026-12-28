# CHƯƠNG 3. THIẾT KẾ VÀ XÂY DỰNG HỆ THỐNG

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

Chương này trình bày thiết kế của hệ thống ước lượng độ sâu từ ảnh nhiệt và định vị camera trong môi trường
mô phỏng ROS 2. Mục 3.1 giới thiệu kiến trúc tổng thể. Các mục tiếp theo đi lần lượt qua từng thành phần: dữ liệu
(3.2), mạng ước lượng độ sâu (3.3), gói ROS 2 (3.4), thuật toán visual odometry (3.5), bộ công cụ đánh giá (3.6) và
thử nghiệm tinh chỉnh mạng theo ràng buộc hình học (3.7).

> Ghi chú cho người viết: mã nguồn nằm trong `liquid_network/` (mạng), `ros2_ws/src/thermal_depth_sim/` (gói ROS 2)
> và các script ở thư mục gốc. Hình trong `docs/figures/`. Lý thuyết nền (tích chập, LTC, ICP, SE(3), chỉ số) ở
> Chương 2; chương này chỉ trình bày cách áp dụng và các quyết định thiết kế.

---

## 3.1. Tổng quan kiến trúc

![Hình 3.1](figures/so_do_kien_truc.png)
**Hình 3.1.** Sơ đồ kiến trúc hệ thống.

Hệ thống gồm ba phần (Hình 3.1):

1. **Dữ liệu** (trái): các chuỗi ảnh nhiệt đã ghi, kèm độ sâu thật, ma trận nội tại camera và quỹ đạo VICON.
2. **Node ROS 2 `thermal_depth_sim`** (giữa): mỗi frame đi qua sáu bước –
   ① đọc và chuẩn hoá ảnh nhiệt;
   ② mạng ước lượng độ sâu (T-RefNet → EfficientNet-B0 → khối hồi quy Liquid → decoder);
   ③ chiếu độ sâu thành point cloud;
   ④ visual odometry tính pose camera từ độ sâu;
   ⑤ đánh giá độ sâu so với độ sâu thật;
   ⑥ đọc pose VICON làm tham chiếu.
   Kết quả của từng bước được phát lên một topic riêng và hiển thị trên RViz2 (phải).
3. **Công cụ đánh giá offline** (dưới): các script chạy cùng thuật toán trên toàn bộ dữ liệu, không cần ROS, để
   tính chỉ số, dò tham số và so sánh các phương án.

Nguyên tắc thiết kế quan trọng nhất là **tách lõi tính toán khỏi ROS**. Toàn bộ phần đọc dữ liệu, chạy mạng, chiếu
point cloud và odometry nằm trong hai module Python thuần (`core.py`, `odometry.py`); node ROS 2 chỉ gọi các module
này và đóng gói kết quả thành message. Nhờ vậy cùng một đoạn mã được dùng cho mô phỏng thời gian thực, cho đánh giá
offline trên hàng chục nghìn frame và cho kiểm thử tự động – kết quả của ba nơi luôn nhất quán.

---

## 3.2. Dữ liệu

### 3.2.1. Bộ dữ liệu

Hệ thống dùng bộ dữ liệu ảnh nhiệt trong nhà đi kèm bài báo gốc. Ảnh nhiệt được ghi bằng camera FLIR Boson+
(640×512, 14-bit); độ sâu thật được đo bằng cảm biến độ sâu đặt cạnh, rồi chiếu sang góc nhìn camera nhiệt; quỹ đạo
camera được đo bằng hệ VICON.

**Bảng 3.1.** Cấu trúc một chuỗi

| Thành phần | Định dạng | Nội dung |
|---|---|---|
| `Thermal/*.png` | PNG 16-bit, 640×512 | ảnh nhiệt, giá trị 14-bit |
| `Depth_T/*.npy` | float32, mét | độ sâu thật theo góc nhìn camera nhiệt, 0 = không có số đo |
| `cam_T.txt` | ma trận 3×3 | ma trận nội tại K của camera nhiệt |
| `poses_T.txt` | mỗi dòng một ma trận 3×4 | pose camera (VICON) theo từng frame |

**Bảng 3.2.** Phân chia dữ liệu (theo `train.txt`, `valid.txt`, `test.txt` của tác giả)

| Tập | Số chuỗi | Số frame |
|---|---|---|
| Huấn luyện | 16 (danh sách có 17 tên, một chuỗi không có trong bản công bố) | ≈ 59.500 |
| Kiểm định | 5 | 9.679 |
| Kiểm tra | 4 | 8.907 |
| Có quỹ đạo VICON dùng cho odometry | 15 | |

### 3.2.2. Các đặc điểm của dữ liệu phát hiện trong quá trình xây dựng

Khi xây dựng hệ thống, chúng tôi phát hiện một số đặc điểm của dữ liệu không được mô tả trong tài liệu gốc nhưng
ảnh hưởng trực tiếp tới tính đúng đắn của kết quả. Mỗi đặc điểm được xác minh bằng mã và được xử lý như sau:

**Bảng 3.3.** Đặc điểm dữ liệu và cách xử lý

| Đặc điểm | Hệ quả nếu bỏ qua | Cách xử lý |
|---|---|---|
| Tên file đánh số 1, 2, …, 10 – sắp xếp theo chuỗi ký tự cho thứ tự 1, 10, 100, … | khối thời gian nhận frame sai thứ tự | sắp xếp theo số (`natural_key`), có kiểm thử |
| `cam_T.txt` lưu K đã nhân 0,5 (phần tử K[2,2] = 0,5) | point cloud sai tỉ lệ gấp đôi | chia K cho K[2,2] khi đọc |
| K ứng với ảnh 640×512, mạng chạy ở 320×256 | point cloud lệch | co K theo tỉ lệ ảnh (`scale_intrinsics`) |
| `poses_T.txt` là pose **thân VICON** theo quy ước ROS (x tiến, y trái, z lên), không phải khung quang học camera (x phải, y xuống, z tiến) | camera trong RViz "nhìn lên trời", point cloud dựng đứng | nhân thêm phép biến đổi thân → quang học đã hiệu chuẩn (3.4.4) |
| `poses_T.txt` ít hơn số frame một dòng | lệch một frame giữa pose và ảnh | `pose_offset` = 1 (dòng k ứng với frame k+1), chọn theo sai số odometry nhỏ nhất |
| VICON có lúc nhảy vọt hoặc lật hướng (mất dấu, nhầm marker); ví dụ `no_zoom_dark2` có 54 frame nhảy > 0,2 m | quỹ đạo tham chiếu sai, chỉ số odometry vô nghĩa | lọc frame VICON lệch khỏi trung vị lân cận (`valid_gt_mask`) |
| Nhiều frame nhiệt liên tiếp giống hệt nhau (camera nhiệt chậm hơn tốc độ ghi, khoảng 50 % số frame ở một số chuỗi) | odometry thấy "đứng yên" rồi phải bù một bước lớn | phát hiện frame lặp và giữ nguyên pose (3.5) |
| Có chỗ **đứt bản ghi**: camera nhảy > 1 m hoặc quay 50–70° giữa hai frame liền nhau | odometry không thể nối qua, hướng lệch vĩnh viễn | phát hiện từ VICON, đánh giá theo đoạn liền mạch (3.5.4) |
| `zoom_semi_bright` có trong cả tập train và test | điểm test bị làm đẹp | báo cáo thêm kết quả không có chuỗi này (Chương 4) |

---

## 3.3. Mạng ước lượng độ sâu

### 3.3.1. Cấu hình được chọn

Đồ án sử dụng cấu hình `eff_liq_rat_64` của bài báo gốc – cấu hình cân bằng tốt nhất giữa độ chính xác và tốc độ
trong các cấu hình tác giả công bố. Mạng nhận một clip 5 frame nhiệt liên tiếp và dự đoán độ sâu của frame cuối.

![Hình 3.2](figures/kien_truc_mang.png)
**Hình 3.2.** Kiến trúc mạng ước lượng độ sâu.

**Bảng 3.4.** Các khối của mạng (đầu vào 1×256×320)

| Khối | Vào → ra | Tham số | Chức năng |
|---|---|---|---|
| T-RefNet | 1×256×320 → 1×256×320 | 3,7 nghìn | 4 lớp tích chập 3×3 (16-16-8-1 kênh), ReLU, Sigmoid; học phép chuẩn hoá ảnh nhiệt |
| Encoder EfficientNet-B0 | 1×256×320 → 5 tầng, tới 320×8×10 | 3,59 triệu | trích đặc trưng đa tỉ lệ; khởi tạo từ ImageNet, lớp đầu đổi sang 1 kênh |
| proj_in (tích chập 1×1) | 320×8×10 → 128×8×10 | 41 nghìn | thu gọn kênh trước khối thời gian |
| Khối Liquid (LTC) | 5 × 128×8×10 → 128×8×10 | 57,7 nghìn | 64 nơ-ron LTC, mỗi vị trí 8×10 là một chuỗi 5 bước; 11 bước giải ODE mỗi frame |
| proj_out (tích chập 1×1) | 128×8×10 → 320×8×10 | 41 nghìn | trả lại số kênh cho decoder |
| Decoder | 320×8×10 + 4 kết nối tắt → 1×256×320 | 826 nghìn | 5 tầng: tích chập, phóng ×2, nối đặc trưng encoder cùng cỡ |
| Đầu ra | | | độ sâu = 10·sigmoid(z) + 0,01 (mét), trong khoảng 0,01–10 m |
| **Tổng** | | **4,60 triệu** | |

Đầu ra của mạng là **độ sâu mét** chứ không phải độ sâu tương đối, nhờ mạng được huấn luyện có giám sát với độ sâu
thật tính bằng mét. Đây là điều kiện cần để dùng trực tiếp ảnh độ sâu cho point cloud và odometry mà không phải ước
lượng tỉ lệ.

### 3.3.2. Huấn luyện

Đồ án không huấn luyện lại mạng mà sử dụng checkpoint do tác giả công bố. Theo mã huấn luyện (`train.py`, `train.sh`):
mỗi mẫu là một clip 5 frame liên tiếp, giám sát trên frame cuối; tăng cường dữ liệu bằng lật ngang; hàm mất mát là tổng
có trọng số của sai số độ sâu (L1 hoặc SILog), SSIM, độ mượt có trọng số theo biên ảnh và mất mát thứ tự (ordinal);
tối ưu bằng Adam (lr 2·10⁻⁴) với lịch cosine khởi động lại, cắt gradient ở chuẩn 1,0; lưu thêm bản trọng số trung bình
trượt (EMA, hệ số 0,999) và chọn checkpoint có AbsRel nhỏ nhất trên tập valid.

### 3.3.3. Chọn checkpoint EMA

Thư mục checkpoint có hai bản: trọng số thô (`best_model.pt`) và trọng số trung bình trượt (`best_model_ema.pt`).
Chấm lại cả hai trên toàn bộ dữ liệu cho thấy bản EMA tốt hơn ở mọi tập và không chuỗi nào kém đi:

**Bảng 3.5.** AbsRel của hai checkpoint

| | `best_model.pt` | `best_model_ema.pt` |
|---|---|---|
| Tập test (4 chuỗi) | 0,195 | **0,147** |
| Tập valid (5 chuỗi) | 0,126 | **0,106** |
| 3 chuỗi test yếu (aggresive, aggresive2, no_zoom_dark2) | 0,239 | **0,173** |

*(Chấm trên 1 trong 20–30 frame, trung bình theo chuỗi; khác giao thức của Bảng 4.3.)*

Hệ thống dùng `best_model_ema.pt` làm mặc định.

---

## 3.4. Gói ROS 2 `thermal_depth_sim`

### 3.4.1. Cấu trúc gói

**Bảng 3.6.** Các thành phần của gói

| File | Vai trò |
|---|---|
| `thermal_depth_sim/core.py` | đọc chuỗi (`ThermalSequence`), chạy mạng theo luồng (`DepthEstimator`), chiếu point cloud, chỉ số, tô màu; **không phụ thuộc ROS** |
| `thermal_depth_sim/odometry.py` | visual odometry (`DepthOdometry`), lọc VICON, phát hiện đứt bản ghi, chỉ số quỹ đạo; **không phụ thuộc ROS** |
| `thermal_depth_sim/sim_node.py` | node ROS 2: tham số, timer, đóng gói message, TF, ghi `metrics.csv` |
| `launch/sim.launch.py` | khởi động node và RViz2 với cấu hình hiển thị sẵn |
| `rviz/thermal_depth.rviz` | bố cục RViz2: point cloud, hai quỹ đạo, bốn khung ảnh |
| `test/` | 19 bài kiểm thử pytest |
| `run_demo.sh` (thư mục gốc) | chạy demo bằng một lệnh |

### 3.4.2. Luồng xử lý của node

Node phát lại một chuỗi đã ghi với tốc độ đặt trước (tham số `rate`, mặc định 5 frame/giây). Mỗi chu kỳ timer:

1. đọc ảnh nhiệt frame *i*, chuẩn hoá (chia 16383, thu về 320×256 bằng nội suy vùng – giống hệt lúc huấn luyện);
2. chạy mạng → ảnh sau T-RefNet và ảnh độ sâu (mét);
3. nếu bật odometry: kiểm tra re-anchor, phát hiện frame lặp, gọi một bước odometry;
4. chiếu độ sâu thành point cloud (lấy 1 trên 2 pixel, tô màu theo ảnh nhiệt hoặc độ sâu);
5. đọc độ sâu thật và pose VICON (nếu có), tính chỉ số;
6. phát toàn bộ message với cùng một dấu thời gian, phát TF, ghi một dòng `metrics.csv`.

**Bảng 3.7.** Các topic và khung toạ độ

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/thermal/image`, `/thermal/image_raw` | Image | ảnh nhiệt (kéo giãn để xem / giá trị gốc 16-bit) |
| `/thermal/refined` | Image | ảnh sau T-RefNet (kéo giãn để xem) |
| `/depth/predicted` | Image 32FC1 | độ sâu dự đoán, mét – dữ liệu cho các node khác |
| `/depth/predicted_color`, `/depth/ground_truth_color` | Image bgr8 | độ sâu dự đoán / thật tô màu, cùng thang 0,5–6 m |
| `/depth/ground_truth` | Image 32FC1 | độ sâu thật |
| `/depth/error_color` | Image bgr8 | sai số tuyệt đối tô màu |
| `/camera_info` | CameraInfo | K đã co theo 320×256 |
| `/camera/points`, `/camera/points_gt` | PointCloud2 | point cloud dự đoán / thật (x, y, z, rgb) |
| `/camera/path` | Path | quỹ đạo VICON (xanh lá) |
| `/odom/path` | Path | quỹ đạo odometry (đỏ) |
| `/odom/segments` | MarkerArray | các đoạn odometry đã kết thúc và điểm re-anchor (chế độ re-anchor) |
| TF `world → thermal_optical` | | pose camera theo VICON |
| TF `world → thermal_odom` | | pose camera theo odometry |

Point cloud được gắn vào khung `thermal_optical` (hoặc `thermal_odom`), nên RViz2 tự đặt nó đúng vị trí trong phòng
theo TF: khi camera di chuyển, point cloud di chuyển theo.

### 3.4.3. Chạy mạng theo luồng và bộ nhớ đệm đặc trưng encoder

Mạng gốc nhận một clip 5 frame. Khi chạy theo luồng, cách làm trực tiếp là giữ một cửa sổ 5 frame gần nhất và chạy
toàn bộ mạng cho cửa sổ ở mỗi frame. Như vậy mỗi frame được mã hoá bởi encoder **5 lần** (một lần ở mỗi cửa sổ chứa
nó) – 4/5 khối lượng tính toán của encoder là lặp lại.

Quan sát then chốt: ở chế độ suy luận, BatchNorm dùng thống kê cố định, nên đặc trưng của một frame **không phụ thuộc**
các frame khác trong cửa sổ. Do đó có thể lưu đệm. Lớp `DepthEstimator` giữ một hàng đợi độ dài 5 chứa đặc trưng đáy
(sau `proj_in`, 128×8×10) của các frame gần nhất. Mỗi frame mới:

```
refined  ← T-RefNet(frame mới)
feats    ← Encoder(refined)                          ▷ chỉ frame mới
hàng_đợi.thêm(proj_in(feats[đáy]))                   ▷ đệm 5 bản gần nhất; chưa đủ 5 thì lặp bản cũ nhất
y        ← Liquid(hàng_đợi)                          ▷ khối thời gian chạy trên 5 bản đệm
feats[đáy] ← proj_out(y)
độ_sâu   ← Decoder(feats)                            ▷ kết nối tắt lấy từ frame mới, giống mạng gốc
```

Kết quả trùng với mạng gốc (sai khác lớn nhất 2,6·10⁻⁵ m, do làm tròn), có kiểm thử tự động so sánh hai cách. Thời
gian chạy mạng giảm từ 127 xuống 46 ms/frame (Chương 4, Bảng 4.9). Tham số `encoder_cache:=false` giữ lại cách chạy
gốc để đối chiếu.

### 3.4.4. Hiệu chuẩn phép biến đổi thân VICON → camera quang học

Pose VICON là pose của **khung marker gắn trên camera**, không phải của tâm quang học. Phép đổi trục thuần tuý
(x tiến → z, y trái → −x, z lên → −y) làm point cloud đúng hướng nhưng chưa tính tới việc tâm quang học lệch khỏi
gốc khung marker.

Chúng tôi hiệu chuẩn phép biến đổi này bằng bài toán *hand-eye* $BX = XA$: với 2.561 cặp chuyển động tương đối lấy
từ 4 chuỗi train, $A$ là chuyển động camera ước lượng bằng odometry trên độ sâu thật, $B$ là chuyển động thân đo bằng
VICON, $X$ là phép biến đổi cần tìm. Kết quả: tâm quang học nằm sau gốc khung marker khoảng **20 cm**, lệch phải
8 cm, và camera nghiêng khoảng **2,8°**. Trên hai chuỗi kiểm định không dùng để hiệu chuẩn, phép biến đổi này giảm sai
số tịnh tiến tương đối (cửa sổ 20 frame) 15–25 % so với phép đổi trục thuần tuý. Tham số `pose_convention` cho phép
chọn `body` (đã hiệu chuẩn, mặc định), `body_axes` (chỉ đổi trục) hoặc `optical` (cách hiểu cũ).

### 3.4.5. Tham số và cách chạy

**Bảng 3.8.** Các tham số launch chính

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `sequence_dir` | (bắt buộc) | thư mục chuỗi |
| `checkpoint` | `eff_liq_rat_64/best_model_ema.pt` | trọng số mạng |
| `rate` | 5,0 | frame/giây phát ra |
| `start`, `end`, `loop` | 0, −1, true | đoạn cần chạy, có lặp lại không |
| `cloud_stride`, `cloud_color` | 2, thermal | mật độ và màu point cloud |
| `pose_convention`, `pose_offset` | body, 1 | cách hiểu `poses_T.txt` (3.2.2, 3.4.4) |
| `odom`, `odom_local_map` | false, 3 | bật odometry, số keyframe trong bản đồ cục bộ |
| `odom_reanchor` | false | đặt lại quỹ đạo theo VICON sau chỗ đứt bản ghi |
| `encoder_cache` | true | bộ nhớ đệm đặc trưng encoder (3.4.3) |
| `output_dir` | rỗng | nếu đặt: ghi `metrics.csv` từng frame |

Lệnh demo một bước: `./run_demo.sh no_zoom_dark2` – tự thiết lập môi trường, bật odometry và RViz2.

---

## 3.5. Visual odometry từ ảnh độ sâu

### 3.5.1. Yêu cầu và lựa chọn phương pháp

Mục tiêu là ước lượng pose camera ở mỗi frame **chỉ từ ảnh độ sâu dự đoán**, đủ nhanh để chạy cùng mạng trong thời
gian thực. Bài báo gốc dùng ORB-SLAM3 ở chế độ RGB-D. Đồ án chọn hướng **đăng ký point cloud bằng ICP** vì:

- ảnh nhiệt có ít kết cấu, đặc trưng điểm (ORB) kém ổn định, trong khi độ sâu dự đoán mang thông tin hình học trực
  tiếp;
- ICP chỉ dùng hình học nên đánh giá trực tiếp được chất lượng **độ sâu** – đúng mục tiêu của đồ án;
- triển khai gọn bằng Open3D, tích hợp được trong cùng node Python.

Phương án RGB-D odometry của Open3D (kết hợp ảnh và độ sâu) cũng được cài đặt (`odom_method:=rgbd`) để so sánh,
nhưng chậm hơn khoảng 4 lần (~120 ms/frame) nên không dùng mặc định.

### 3.5.2. Thuật toán

![Hình 3.3](figures/luu_do_odometry.png)
**Hình 3.3.** Lưu đồ thuật toán visual odometry (xử lý một frame).

Mỗi frame thực hiện các bước sau (mã giả đầy đủ: Thuật toán 3.1–3.3, xem `docs/ma_gia_odometry.md`):

**Bước 1 – Bỏ qua frame lặp.** Nếu ảnh nhiệt giống hệt frame trước, giữ nguyên pose và tăng bộ đếm *k* (số frame kể
từ lần chấp nhận gần nhất). Frame lặp không mang thông tin chuyển động; nếu đưa vào ICP, thuật toán sẽ thấy "đứng
yên" rồi frame thật kế tiếp phải bù một bước lớn.

**Bước 2 – Tạo point cloud.** Chiếu ngược ảnh độ sâu bằng K (lấy 1 trên 2 pixel, chỉ giữ độ sâu 0,3–5 m, vì vùng xa
có sai số tương đối lớn), lọc voxel 5 cm cho bản mịn và 10 cm cho bản thô, ước lượng pháp tuyến hướng về camera.

**Bước 3 – Đăng ký với bản đồ cục bộ.** Bản đồ cục bộ là hợp point cloud của **3 keyframe gần nhất** trong toạ độ
thế giới. Thử hai điểm khởi tạo: pose trước (đứng yên) và pose trước nhân vận tốc mũ *k* (vận tốc không đổi, có tính
các frame lặp bị bỏ qua). Với mỗi điểm khởi tạo chạy **ICP point-to-plane hai mức**: mức thô (bán kính tương ứng
25 cm, 15 vòng) để bắt chuyển động lớn, rồi mức mịn (8 cm, 30 vòng) để tinh chỉnh. Hàm mất mát **Tukey** giảm ảnh
hưởng của các điểm có độ sâu sai. Chọn kết quả có fitness (tỉ lệ điểm có cặp tương ứng) cao nhất.

![Hình 3.4](figures/icp_minh_hoa.png)
**Hình 3.4.** Minh hoạ ICP tìm chuyển động camera (2D, chuyển động phóng đại).

**Bước 4 – Kiểm tra tính hợp lý.** Kết quả bị từ chối nếu fitness < 0,3 hoặc bước dịch > 15 cm·κ hoặc góc quay
> 10°·κ, với κ = min(*k*, 3). Ngưỡng dựa trên dữ liệu: camera cầm tay chỉ đi 0,5–2 cm mỗi frame (trung vị VICON), nên
bước lớn hơn hẳn gần như chắc chắn là ICP rơi vào cực tiểu sai. Ngưỡng được nới theo *k* vì sau các frame lặp camera
đã đi xa hơn một bước, nhưng chặn ở 3 lần để không nới quá mức. Khi bị từ chối, pose cũ được giữ; **3 lần thất bại liên
tiếp** được coi là mất bám: bản đồ cục bộ được xoá và dựng lại từ frame hiện tại tại pose đang giữ.

**Bước 5 – Cập nhật.** Nếu chấp nhận: cập nhật pose, cập nhật vận tốc (chia đều chuyển động cho *k* frame), và thêm
keyframe khi camera đã đi > 0,4 m hoặc quay > 5° so với keyframe cuối, hoặc khi fitness < 0,6 (phần chồng lấn với
bản đồ đang giảm). Bản đồ cục bộ được dựng lại từ 3 keyframe gần nhất và lọc voxel.

Quỹ đạo là chuỗi pose nhận được qua các bước: pose frame *t* = pose frame *t*−1 nhân chuyển động tương đối vừa tìm
(Hình 3.5). Điểm xuất phát lấy từ pose VICON hợp lệ đầu tiên để hai quỹ đạo so sánh được trực tiếp.

![Hình 3.5](figures/quy_dao_minh_hoa.png)
**Hình 3.5.** Quỹ đạo VICON (đo) và quỹ đạo odometry (cộng dồn các bước ICP), và hiện tượng trôi.

### 3.5.3. Các quyết định thiết kế và lý do

**Bảng 3.9.** Các thành phần đã thêm so với phiên bản đầu (ICP frame-tới-keyframe)

| Thành phần | Vấn đề giải quyết |
|---|---|
| Bỏ qua frame lặp | bước nhảy giả sau các frame trùng |
| Bản đồ cục bộ 3 keyframe thay vì 1 keyframe | bề mặt dày hơn, ít trôi khi đổi keyframe |
| ICP hai mức thô → mịn | bắt được chuyển động nhanh mà vẫn chính xác |
| Hai điểm khởi tạo (đứng yên / vận tốc không đổi) | không phụ thuộc một giả định chuyển động |
| Hàm mất mát Tukey | điểm độ sâu sai ở biên vật kéo lệch nghiệm |
| Kiểm tra bước nhảy và xử lý mất bám | một lần ICP sai làm hỏng cả phần quỹ đạo phía sau |

Các tham số `kf_trans`, `kf_rot`, `max_corr`, `voxel` được chọn bằng tìm kiếm lưới **chỉ trên 4 chuỗi train**; các
chuỗi kiểm định và kiểm tra chỉ dùng một lần để báo cáo (Chương 4). Hai phương án đã thử và loại: bộ chọn chạy thêm ICP
kiểu cũ mỗi frame (làm kết quả kém đi) và đồ thị pose với đóng vòng bằng ICP (chỉ giảm ATE 1,95 → 1,88 m trên 4 chuỗi
train mà tốn gấp đôi thời gian).

### 3.5.4. Xử lý chỗ đứt bản ghi

Tại các chỗ đứt bản ghi, hai frame liền nhau không có phần chồng lấn nên không phương pháp odometry nào nối qua được.
Hàm `detect_gaps` phát hiện chúng từ VICON: giữa hai mẫu VICON hợp lệ cách nhau *k* frame, nếu dịch chuyển vượt
0,2 m + 3 cm·*k* hoặc quay vượt 20° + 4°·*k* (ngưỡng dựa trên phân vị 99 % của chuyển động cầm tay), hoặc có hơn
10 mẫu không hợp lệ liên tiếp, thì đó là một chỗ đứt; các chỗ đứt cách nhau dưới 30 frame được gộp thành một.

Dựa vào đó:

- **Đánh giá:** quỹ đạo được chia thành các đoạn liền mạch, mỗi đoạn bắt đầu từ pose VICON và được chấm riêng.
- **Hiển thị:** với `odom_reanchor:=true`, node đặt lại odometry về pose VICON sau mỗi chỗ đứt, giữ các đoạn cũ trên
  `/odom/segments` và đánh dấu điểm đặt lại bằng chấm vàng.

Chế độ này là công cụ quan sát và đánh giá; khi tắt (mặc định), quỹ đạo đỏ là kết quả odometry thuần tuý.

---

## 3.6. Công cụ đánh giá offline

**Bảng 3.10.** Các script đánh giá

| Script | Chức năng |
|---|---|
| `liquid_network/eval_valid.py` | chấm độ sâu (AbsRel, RMSE, a1–a3) của một hoặc nhiều checkpoint, theo từng chuỗi, trên tập valid hoặc test; tuỳ chọn bỏ chuỗi |
| `eval_table2.py` | tái tạo Bảng II: chạy ZoeDepth và DepthAnything-V2 trên ảnh nhiệt, chấm cùng frame, xuất bảng và hình so sánh |
| `precompute_depth.py` | chạy mạng một lần cho cả chuỗi và lưu đệm ảnh độ sâu, để các lần chạy odometry sau không phải suy luận lại |
| `eval_odometry.py` | chạy odometry trên một chuỗi (cùng mã với node), so với VICON: ATE, trôi, RPE, theo đoạn hoặc cả chuỗi; xuất quỹ đạo và hình |
| `sweep_odometry.py` | chạy song song nhiều cấu hình × nhiều chuỗi, tổng hợp bảng |
| `tune_odometry.py` | tìm kiếm lưới tham số odometry trên tập chuỗi chỉ định (train) |
| `ros2_ws/src/thermal_depth_sim/test/` | 19 bài kiểm thử tự động |

Các công cụ này dùng trực tiếp `core.py` và `odometry.py` của gói ROS 2, nên kết quả offline trùng với những gì node
hiển thị. Ảnh độ sâu được lưu đệm theo checkpoint, giúp việc dò tham số odometry trên hàng chục nghìn frame chỉ mất
vài phút.

---

## 3.7. Thử nghiệm tinh chỉnh mạng theo ràng buộc hình học

### 3.7.1. Động cơ

Mạng gốc được huấn luyện để từng ảnh độ sâu khớp với độ sâu thật, nhưng không có ràng buộc giữa các frame. Với
odometry, điều quan trọng là **hình học nhất quán giữa các frame** và **bề mặt phẳng, góc sắc** (ICP point-to-plane
dựa vào pháp tuyến). Thử nghiệm này kiểm tra liệu tinh chỉnh với hai ràng buộc đó có cải thiện odometry hay không.

### 3.7.2. Hàm mất mát

- **Nhất quán hình học giữa cặp frame** (theo SC-SfMLearner): chọn hai frame cách nhau 3–10 frame của cùng chuỗi, dùng
  pose VICON để chiếu độ sâu frame A sang camera B, phạt chênh lệch chuẩn hoá giữa độ sâu chiếu sang và độ sâu dự đoán
  của B. Chỉ dùng các pixel mà **độ sâu thật** cũng nhất quán dưới cùng phép chiếu – loại bỏ vùng bị che khuất, vật
  chuyển động và frame có pose VICON sai.
- **Pháp tuyến:** phạt $1-\cos$ giữa pháp tuyến bề mặt tính từ độ sâu dự đoán và từ độ sâu thật.
- Giữ thêm mất mát độ sâu gốc trên các clip thường để mạng không "quên" (catastrophic forgetting).

Hàm mất mát tổng: $L = L_{depth} + \lambda_{geo} L_{geo} + \lambda_{normal} L_{normal}$.

### 3.7.3. Thiết lập

Tinh chỉnh từ checkpoint EMA với lr 3·10⁻⁵, lưu EMA, đánh giá mỗi 500 bước. Ba lần chạy A, B, C khác nhau về trọng
số và việc **đóng băng BatchNorm** (giữ cố định thống kê chuẩn hoá): batch khi tinh chỉnh nhỏ và các mẫu tương quan
mạnh, nên cập nhật thống kê BatchNorm có nguy cơ làm lệch phân phối đặc trưng. Checkpoint được chọn chỉ bằng odometry
trên 4 chuỗi train dùng để dò tham số. Kết quả và phân tích ở mục 4.6.

---

## 3.8. Tổng kết chương

Chương này đã trình bày thiết kế của hệ thống gồm: mạng ước lượng độ sâu `eff_liq_rat_64` (4,6 triệu tham số, dự đoán
độ sâu mét từ 5 frame nhiệt); gói ROS 2 `thermal_depth_sim` phát lại dữ liệu, chạy mạng theo luồng với bộ nhớ đệm đặc
trưng encoder và hiển thị toàn bộ kết quả trên RViz2; thuật toán visual odometry dựa trên ICP point-to-plane với bản đồ
cục bộ và các cơ chế chống lỗi; và bộ công cụ đánh giá offline dùng chung mã với node. Trong quá trình xây dựng, các
đặc điểm ẩn của dữ liệu (thứ tự frame, ma trận K, quy ước pose, frame lặp, chỗ đứt bản ghi) đã được phát hiện và xử lý,
điều kiện tiên quyết để các kết quả ở Chương 4 có ý nghĩa.
