# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

Chương này trình bày kết quả thực nghiệm của hệ thống theo ba nội dung: (1) độ chính xác của mạng ước lượng
độ sâu từ ảnh nhiệt, có so sánh với hai mô hình ước lượng độ sâu huấn luyện trên ảnh màu; (2) hoạt động và tốc độ
của hệ thống mô phỏng trên ROS 2; (3) độ chính xác của thuật toán visual odometry dựa trên ảnh độ sâu dự đoán.
Cuối chương là thử nghiệm tinh chỉnh (fine-tune) mạng theo ràng buộc hình học và phần so sánh với bài báo gốc.

> Ghi chú cho người viết: các số liệu trong chương lấy từ `CHANGES.md`, `ros2_ws/README.md` mục 4,
> `~/t2d_out/table2/tables.md`, `~/t2d_out/final15_*.log/json`. Hình nằm trong `docs/figures/`
> (vẽ lại bằng `make_ch4_figs.py`, `make_network_steps.py`). Phần đánh dấu **[CẦN BỔ SUNG]** cần ảnh chụp
> màn hình do người làm đồ án tự chụp.

---

## 4.1. Môi trường và dữ liệu thực nghiệm

### 4.1.1. Phần cứng và phần mềm

**Bảng 4.1.** Môi trường thực nghiệm

| Thành phần | Cấu hình |
|---|---|
| Hệ điều hành | Ubuntu 24.04 LTS |
| Middleware robot | ROS 2 Jazzy, RViz2 |
| Học sâu | PyTorch 2.5.1 (CUDA 12.1), timm |
| Xử lý điểm 3D | Open3D 0.20 |
| Mô hình so sánh | Hugging Face transformers 4.48.3 |
| GPU | NVIDIA Quadro M1200, 4 GB (GPU máy trạm di động, thế hệ Maxwell) |

GPU sử dụng thuộc loại yếu so với các GPU thường dùng trong nghiên cứu. Vì vậy các số đo tốc độ trong chương
mang tính bảo thủ: trên GPU phổ thông hiện nay hệ thống sẽ chạy nhanh hơn đáng kể.

### 4.1.2. Bộ dữ liệu

Thực nghiệm dùng bộ dữ liệu ảnh nhiệt trong nhà đi kèm bài báo gốc [Şahin et al.], gồm 24 chuỗi ghi trong phòng
thí nghiệm. Mỗi chuỗi có:

- ảnh nhiệt 14-bit 640×512 (`Thermal/`);
- ảnh độ sâu thật đã chiếu sang góc nhìn camera nhiệt, đơn vị mét (`Depth_T/`);
- ma trận nội tại camera nhiệt (`cam_T.txt`);
- quỹ đạo camera đo bằng hệ VICON (`poses_T.txt`); 15 chuỗi có quỹ đạo dùng được được chọn để đánh giá odometry.

Phân chia dữ liệu theo các file danh sách của tác giả:

**Bảng 4.2.** Phân chia dữ liệu

| Tập | Chuỗi |
|---|---|
| Huấn luyện (train) | room1, room2_cold, room_cold_cam, room_cold_obj, zoom_bright_rotation, zoom_close_rotation, no_zoom_bright, no_zoom_bright1, no_zoom_dim, zoom_hot_obj_dark_move, zoom_hot_obj_dark_rot, zoom_move_forward, zoom_moving_around, zoom_semi_bright, zoom_walking_far, zoom_cold_camera_rotation |
| Kiểm định (valid) | room_cold_obj_2, random, move_back, no_zoom_dark, zoom_sixdof_bright |
| Kiểm tra (test) | aggresive, aggresive2, no_zoom_dark2, zoom_semi_bright |

Hai đặc điểm của dữ liệu ảnh hưởng trực tiếp tới cách đánh giá:

1. **Chuỗi `zoom_semi_bright` có mặt trong cả tập train và tập test.** Chuỗi này chiếm 69 % số frame của tập
   test, nên điểm trên tập test bị kéo lên. Mục 4.2 báo cáo thêm kết quả khi bỏ chuỗi này.
2. **Dữ liệu có frame nhiệt lặp và chỗ đứt bản ghi.** Một số frame nhiệt liên tiếp giống hệt nhau (tốc độ ghi
   nhanh hơn tốc độ chụp của camera nhiệt), và có những chỗ mất frame khiến camera "nhảy" hơn 1 m hoặc quay
   50–70° giữa hai frame liền nhau. Không thuật toán odometry nào có thể bắc cầu qua các chỗ đứt này, nên mục 4.5
   đánh giá odometry theo từng đoạn liền mạch.

### 4.1.3. Các chỉ số đánh giá

**Độ sâu.** Với mỗi pixel có độ sâu thật hợp lệ ($d^*>0$), gọi $d$ là độ sâu dự đoán, $N$ là số pixel hợp lệ:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| AbsRel ↓ | $\frac{1}{N}\sum \lvert d-d^*\rvert / d^*$ | sai số tương đối trung bình |
| RMSE ↓ | $\sqrt{\frac{1}{N}\sum (d-d^*)^2}$ (m) | sai số tuyệt đối, phạt nặng lỗi lớn |
| $\delta_k$ (a1, a2, a3) ↑ | tỉ lệ pixel có $\max(d/d^*, d^*/d) < 1{,}25^k$, $k=1,2,3$ | tỉ lệ pixel "đủ đúng" |

Chỉ số được tính cho từng frame rồi lấy trung bình theo frame, giống cách làm trong code gốc
(`utils.evaluate_metrics`).

**Quỹ đạo.** Mỗi chuỗi được chia thành các đoạn liền mạch tại các chỗ đứt bản ghi (phát hiện tự động từ VICON).
Mỗi đoạn bắt đầu tại pose VICON của frame đầu đoạn; không căn chỉnh thêm.

| Chỉ số | Định nghĩa |
|---|---|
| ATE theo đoạn ↓ | căn bậc hai trung bình bình phương khoảng cách giữa vị trí ước lượng và vị trí VICON (m) |
| Trôi (drift) ↓ | sai số vị trí ở cuối đoạn chia cho chiều dài quãng đường của đoạn (%) |
| RPE50 ↓ | sai số chuyển động tương đối trên cửa sổ 50 frame: tịnh tiến (m) và quay (°) |

---

## 4.2. Độ chính xác ước lượng độ sâu – tái tạo Bảng II của bài báo

### 4.2.1. Thiết lập

Mô hình được đánh giá là checkpoint `eff_liq_rat_64/best_model_ema.pt` (EfficientNet-B0 + khối Liquid/RC +
T-RefNet, 4,6 triệu tham số, xem Chương 3). Để có cơ sở so sánh, hai mô hình ước lượng độ sâu **mét** huấn luyện trên
ảnh màu được chạy trên cùng dữ liệu:

- **ZoeDepth** (`Intel/zoedepth-nyu`, 343,8 triệu tham số), phiên bản độ sâu mét cho trong nhà (tinh chỉnh trên NYU-Depth v2);
- **DepthAnything-V2 Metric Indoor Small** (24,8 triệu tham số).

Hai mô hình này nhận ảnh RGB, nên ảnh nhiệt được kéo giãn tương phản theo phân vị 1–99 % về ảnh 8-bit, sau đó đưa
vào dưới hai dạng: ảnh xám 3 kênh, hoặc tô bảng màu *inferno*. Bảng chính lấy dạng cho kết quả tốt hơn (inferno cho
cả hai mô hình). Mọi mô hình được chấm trên cùng frame, cùng độ sâu thật 256×320 và cùng hàm tính chỉ số.

### 4.2.2. Xác định giao thức chấm của bài báo

Bài báo không nói rõ Bảng II được chấm trên tập nào. Chấm lại mô hình trên **toàn bộ 8.891 frame của tập test**, lấy
trung bình theo frame, cho kết quả gần như trùng với bài báo (Bảng 4.3). Kết quả này không đổi khi thay khoảng cách
giữa các frame trong clip (1 hoặc 3). Do đó chúng tôi kết luận Bảng II được chấm theo giao thức này và dùng nó cho
các so sánh tiếp theo.

**Bảng 4.3.** Mô hình Eff-B0+RC trên tập test: tái tạo so với bài báo

| | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ |
|---|---|---|---|---|---|
| Bài báo (Bảng II) | 0,076 | 0,439 | 0,929 | 0,965 | 0,981 |
| Tái tạo (8.891 frame) | 0,080 | 0,420 | 0,921 | 0,959 | 0,977 |

Chênh lệch AbsRel 0,004 nằm trong mức dao động thông thường giữa hai lần huấn luyện/hai checkpoint.

### 4.2.3. So sánh với các mô hình ảnh màu

Hai mô hình ảnh màu chạy chậm (ZoeDepth 1,3 s/frame trên GPU thử nghiệm), nên bảng so sánh dùng 1 trên 5 frame
của tập test (1.779 frame). Mô hình của đồ án chấm trên đúng các frame đó.

**Bảng 4.4.** So sánh trên tập test (1.779 frame, trung bình theo frame)

| Mô hình | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ | Tham số | ms/frame |
|---|---|---|---|---|---|---|---|
| ZoeDepth | 0,305 | 1,743 | 0,379 | 0,673 | 0,856 | 343,8 M | 1302 |
| DepthAnything-V2-S | 0,318 | 1,310 | 0,555 | 0,800 | 0,888 | 24,8 M | 170 |
| **Eff-B0+RC (đồ án)** | **0,080** | **0,419** | **0,921** | **0,958** | **0,977** | **4,6 M** | **125** |

*Thời gian đo trên Quadro M1200, một frame mỗi lần; với Eff-B0+RC là chạy cả cửa sổ 5 frame (chưa dùng bộ nhớ
đệm, xem 4.4).*

![Hình 4.1](figures/ch4_bang2.png)
**Hình 4.1.** So sánh định tính trên hai frame của tập test: ảnh nhiệt, ảnh sau T-RefNet, độ sâu thật và độ sâu
dự đoán của ba mô hình.

Mô hình của đồ án tốt hơn hai mô hình ảnh màu ở mọi chỉ số, với số tham số ít hơn 5–75 lần. AbsRel thấp hơn
khoảng 4 lần, và tỉ lệ pixel đạt ngưỡng $\delta_1$ là 92 % so với 38–56 %.

### 4.2.4. Phân tích bổ sung

**a) Ảnh hưởng của chuỗi trùng giữa train và test.** Bỏ `zoom_semi_bright` khỏi tập test (còn 544 frame):

**Bảng 4.5.** Tập test không có `zoom_semi_bright`

| Mô hình | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ |
|---|---|---|---|---|---|
| ZoeDepth | 0,319 | 1,347 | 0,390 | 0,650 | 0,819 |
| DepthAnything-V2-S | 0,471 | 1,449 | 0,374 | 0,624 | 0,762 |
| **Eff-B0+RC** | **0,187** | **0,663** | **0,769** | **0,872** | **0,928** |

AbsRel của mô hình đồ án tăng từ 0,080 lên 0,187: con số 0,080 bị làm đẹp bởi chuỗi đã thấy khi huấn luyện. Dù vậy,
trên các chuỗi thực sự mới, mô hình vẫn tốt hơn hai mô hình ảnh màu khoảng 1,7–2,5 lần về AbsRel.

**b) Theo từng chuỗi.**

**Bảng 4.6.** AbsRel / RMSE / a1 theo từng chuỗi test

| Chuỗi | Frame | ZoeDepth | DepthAnything-V2-S | Eff-B0+RC |
|---|---|---|---|---|
| aggresive | 213 | 0,364 / 1,354 / 0,330 | 0,589 / 1,628 / 0,253 | **0,311 / 0,961 / 0,579** |
| aggresive2 | 185 | 0,287 / 1,047 / 0,429 | 0,501 / 1,443 / 0,300 | **0,134 / 0,493 / 0,844** |
| no_zoom_dark2 | 146 | 0,295 / 1,716 / 0,427 | 0,261 / 1,194 / 0,645 | **0,072 / 0,444 / 0,949** |
| zoom_semi_bright* | 1235 | 0,299 / 1,918 / 0,374 | 0,251 / 1,249 / 0,634 | **0,033 / 0,311 / 0,988** |

\* có trong tập train.

Chuỗi `aggresive` (camera chuyển động rất mạnh, rung, nhòe) là điểm yếu rõ nhất: AbsRel 0,311. Chuyển động kiểu này
hầu như không có trong dữ liệu huấn luyện; bài báo gốc cũng nêu đây là hạn chế. Ngược lại `no_zoom_dark2` – chuỗi tối
không có trong train – đạt AbsRel 0,072, cho thấy mô hình khái quát tốt khi kiểu chuyển động quen thuộc.

**c) Căn tỉ lệ theo trung vị.** Nhiều công trình đánh giá độ sâu đơn ảnh nhân dự đoán với hệ số
$\text{median}(d^*)/\text{median}(d)$ cho từng frame trước khi chấm, nhằm loại bỏ sai số tỉ lệ.

**Bảng 4.7.** Kết quả sau khi căn tỉ lệ theo trung vị (1.779 frame)

| Mô hình | AbsRel ↓ | RMSE ↓ | a1 ↑ | Hệ số tỉ lệ trung vị | Bài báo ghi (AbsRel / RMSE / a1) |
|---|---|---|---|---|---|
| ZoeDepth | 0,267 | 1,132 | 0,629 | 1,31 | 0,243 / 1,110 / 0,605 |
| DepthAnything-V2-S | 0,246 | 1,037 | 0,697 | 0,98 | 0,267 / 1,043 / 0,571 |
| Eff-B0+RC | 0,078 | 0,414 | 0,929 | 1,00 | 0,076 / 0,439 / 0,929 |

Hai nhận xét:

- Sau khi căn tỉ lệ, số của hai mô hình ảnh màu gần với số bài báo ghi hơn hẳn số chưa căn. Nhiều khả năng bài báo
  đã căn tỉ lệ cho các mô hình ảnh màu nhưng không nêu rõ.
- Hệ số tỉ lệ của mô hình đồ án là 1,00 và kết quả gần như không đổi: mô hình dự đoán **đúng tỉ lệ mét**, không cần
  căn chỉnh. Đây là điều kiện cần để dùng trực tiếp độ sâu cho odometry (mục 4.5).

**d) Vì sao mô hình ảnh màu kém trên ảnh nhiệt.** Ảnh nhiệt khác ảnh màu về bản chất: độ sáng biểu diễn nhiệt độ chứ
không phải phản xạ ánh sáng; bề mặt cùng nhiệt độ gần như không có kết cấu; vật nóng (người, thiết bị) sáng bất kể
khoảng cách. Các mô hình học trên ảnh màu dựa vào kết cấu, bóng đổ và màu sắc – những tín hiệu gần như không tồn tại
trên ảnh nhiệt – nên sai cả về hình dạng lẫn tỉ lệ. Biến thể đầu vào (xám hay inferno) thay đổi kết quả của
DepthAnything-V2 khá nhiều (AbsRel 0,350 so với 0,318) nhưng không thay đổi kết luận.

---

## 4.3. Kết quả trên tập kiểm định theo từng chuỗi

**Bảng 4.8.** Tập valid (5 chuỗi không dùng để huấn luyện)

| Chuỗi | AbsRel ↓ | RMSE ↓ | a1 ↑ |
|---|---|---|---|
| no_zoom_dark | 0,071 | 0,471 | 0,948 |
| random | 0,083 | 0,359 | 0,935 |
| move_back | 0,103 | 0,398 | 0,899 |
| zoom_sixdof_bright | 0,122 | 0,627 | 0,893 |
| room_cold_obj_2 | 0,148 | 0,435 | 0,843 |
| **Toàn bộ** | **0,101** | **0,511** | **0,912** |

Trên các chuỗi chưa từng thấy, sai số tương đối trung bình khoảng 10 %. Chuỗi khó nhất là `room_cold_obj_2`
(phòng lạnh, vật thể có nhiệt độ gần nền nên tương phản nhiệt thấp) và `zoom_sixdof_bright` (chuyển động 6 bậc
tự do, nhiều góc nhìn lạ).

![Hình 4.2](figures/mang_tung_buoc.png)
**Hình 4.2.** Một frame của chuỗi giữ riêng `no_zoom_dark2` đi qua từng khối của mạng: ảnh nhiệt (a, b), đầu ra
T-RefNet (c), đặc trưng encoder (d–f), trước và sau khối Liquid (g, h), độ sâu dự đoán (i), độ sâu thật (j),
sai số tương đối (k) và một hàng ngang (l). AbsRel của frame là 0,103.

Hình 4.2 cho thấy sai số tập trung ở hai vùng: **biên vật** (một pixel ở biên có thể thuộc vật gần hoặc tường xa,
chênh lệch vài mét) và **vùng xa, ít tương phản nhiệt** (tường bên trái bị đoán gần hơn khoảng 0,3 m). Bề mặt lớn
như sàn, mặt thùng được dự đoán đúng hình dạng và khoảng cách.

---

## 4.4. Hệ thống mô phỏng trên ROS 2

### 4.4.1. Kết quả hiển thị

Node `thermal_depth_sim` đọc một chuỗi đã ghi, chạy mạng cho từng frame và phát lên các topic: ảnh nhiệt, ảnh sau
T-RefNet, độ sâu dự đoán và độ sâu thật (số thực và ảnh tô màu), ảnh sai số, point cloud dự đoán và thật, quỹ đạo
VICON, quỹ đạo odometry. Toàn bộ hiển thị đồng thời trong RViz2.

**[CẦN BỔ SUNG] Hình 4.3.** Ảnh chụp RViz2 khi chạy `./run_demo.sh no_zoom_dark2`: point cloud căn phòng,
quỹ đạo VICON (xanh lá) và odometry (đỏ), các khung ảnh nhiệt / độ sâu dự đoán / độ sâu thật / sai số.

### 4.4.2. Tốc độ

**Bảng 4.9.** Thời gian xử lý mỗi frame (Quadro M1200, chuỗi `no_zoom_dark2`, 200 frame, có odometry, không mở RViz)

| Cấu hình | Mạng (ms) | Odometry (ms) | Tổng mỗi frame (ms) | FPS toàn hệ thống |
|---|---|---|---|---|
| Chạy lại cả cửa sổ 5 frame (như code gốc) | 135 | 27 | 180 | 5,6 |
| **Bộ nhớ đệm đặc trưng encoder** | **49** | **26** | **92** | **10,8** |

Khối thời gian của mạng nhận 5 frame liên tiếp. Code gốc chạy lại encoder cho cả 5 frame ở mỗi bước, tức 4/5 khối
lượng tính toán là lặp lại. Đồ án lưu đệm đặc trưng đáy của 4 frame trước và chỉ chạy encoder cho frame mới
(mục 3.4.3). Vì ở chế độ suy luận mỗi frame được mã hoá độc lập, kết quả **giống hệt** bản gốc (sai khác độ sâu lớn
nhất 2,6·10⁻⁵ m, do làm tròn số thực), trong khi thời gian chạy mạng giảm 2,7 lần và tốc độ toàn hệ thống tăng
gần gấp đôi, đạt 10,8 FPS – đủ cho ứng dụng thời gian thực ở tốc độ di chuyển đi bộ.

### 4.4.3. Kiểm thử tự động

Bộ 19 bài kiểm thử (pytest, không cần ROS, khoảng 7 giây) kiểm tra:

- đọc dữ liệu và ghép frame theo thứ tự số;
- chuẩn hoá ma trận nội tại và quy ước pose;
- phép chiếu ảnh độ sâu thành point cloud;
- các chỉ số đánh giá;
- bộ nhớ đệm encoder cho kết quả trùng với bản chạy cả cửa sổ;
- odometry trên một căn phòng tổng hợp với chuyển động biết trước: sai số < 3 cm và < 1°; giữ pose khi frame lặp;
  từ chối bước nhảy 60 cm; phát hiện đúng chỗ đứt bản ghi.

Toàn bộ 19 bài đều đạt.

---

## 4.5. Visual odometry

### 4.5.1. Quá trình cải tiến thuật toán

Thuật toán được cải tiến qua nhiều bước (Chương 3). Bảng 4.10 so sánh các phiên bản trên 6 chuỗi có VICON.

**Bảng 4.10.** Các phiên bản thuật toán (6 chuỗi, độ sâu dự đoán)

| Phiên bản | ATE theo đoạn ↓ | Trôi ↓ |
|---|---|---|
| Ban đầu: ICP frame-tới-keyframe | 0,85 m | 12,6 % |
| Cải tiến: bỏ frame lặp, ICP thô→mịn, hàm Tukey, bản đồ cục bộ 3 keyframe, chặn bước nhảy | 0,65 m | 11,2 % |
| Cải tiến + tham số dò trên tập train (`kf_trans` 0,4 m, `kf_rot` 5°) | 0,60 m | 11,6 % |
| *Tham chiếu: cải tiến với độ sâu thật (cận trên)* | *0,52 m* | *8,4 %* |

Các cải tiến giảm ATE 29 % (0,85 → 0,60 m). Tham số được dò bằng tìm kiếm lưới **chỉ trên 4 chuỗi train**
(`zoom_hot_obj_dark_move`, `zoom_walking_far`, `no_zoom_dim`, `zoom_move_forward`), sau đó kiểm tra một lần trên
3 chuỗi giữ riêng – cả 3 đều tốt lên (`zoom_sixdof_bright` 0,87 → 0,81 m; `no_zoom_dark` 0,87 → 0,86 m;
`no_zoom_dark2` 0,52 → 0,16 m). Một biến thể "bộ chọn" (chạy thêm ICP kiểu cũ mỗi frame và chọn kết quả khớp hơn)
làm kết quả kém đi nên bị loại.

### 4.5.2. Kết quả trên 15 chuỗi

Bảng 4.11 báo cáo kết quả trên cả 15 chuỗi có VICON với ba nguồn độ sâu: mạng gốc, mạng sau fine-tune (mục 4.6), và
độ sâu thật (cận trên – cho biết thuật toán odometry đạt được tối đa bao nhiêu nếu độ sâu hoàn hảo).

**Bảng 4.11.** ATE theo đoạn (m) / trôi theo đoạn (%) trên 15 chuỗi

| Nhóm | Chuỗi | Đoạn | Mạng gốc | Fine-tune C-1000 | Độ sâu thật |
|---|---|---|---|---|---|
| Dò tham số | zoom_hot_obj_dark_move | 2 | 0,26 / 5,3 | 0,24 / 4,5 | 0,13 / 2,2 |
| | zoom_walking_far | 3 | 0,49 / 2,4 | 0,78 / 3,1 | 1,00 / 4,4 |
| | no_zoom_dim | 5 | 0,53 / 16,3 | 0,51 / 15,9 | 0,57 / 16,3 |
| | zoom_move_forward | 5 | 0,64 / 11,9 | 0,88 / 13,7 | 0,51 / 11,1 |
| Train còn lại | zoom_cold_camera_rotation | 1 | 0,26 / 11,3 | 0,18 / 7,5 | 0,09 / 1,1 |
| | zoom_hot_obj_dark_rot | 1 | 0,46 / 6,4 | 0,26 / 4,8 | 0,11 / 2,0 |
| | zoom_close_rotation | 3 | 0,28 / 6,2 | 0,20 / 4,9 | 0,13 / 5,0 |
| | zoom_semi_bright | 12 | 0,58 / 17,1 | 0,59 / 17,4 | 0,47 / 14,5 |
| | zoom_moving_around | 3 | 2,13 / 11,6 | 1,23 / 10,4 | 0,47 / 6,9 |
| | zoom_bright_rotation | 3 | 0,77 / 20,7 | 0,89 / 17,1 | 0,52 / 12,7 |
| | no_zoom_bright | 11 | 0,76 / 15,2 | 0,81 / 17,0 | 0,56 / 13,5 |
| | no_zoom_bright1 | 12 | 0,72 / 21,0 | 0,73 / 21,3 | 0,64 / 20,2 |
| Giữ riêng | no_zoom_dark2 (test) | 1 | 0,16 / 19,2 | 0,39 / 49,0 | 0,13 / 17,1 |
| | zoom_sixdof_bright (valid) | 3 | 0,69 / 13,4 | 0,95 / 16,2 | 0,25 / 3,3 |
| | no_zoom_dark (valid) | 4 | 0,86 / 18,9 | 0,66 / 14,0 | 0,70 / 14,4 |

**Bảng 4.12.** Trung bình theo nhóm (ATE theo đoạn, m)

| Nhóm | Mạng gốc | Fine-tune C-1000 | Độ sâu thật |
|---|---|---|---|
| 4 chuỗi dò tham số | 0,48 | 0,60 | 0,56 |
| 8 chuỗi train còn lại | 0,75 | 0,61 | 0,37 |
| 3 chuỗi giữ riêng | 0,57 | 0,67 | 0,36 |
| **Cả 15 chuỗi** | **0,64** | **0,62** | **0,42** |
| Trôi trung bình | 13,1 % | 14,5 % | 9,6 % |
| RPE50 (tịnh tiến / quay) | 0,103 m / 3,1° | 0,102 m / 3,1° | 0,060 m / 2,5° |

![Hình 4.4](figures/ch4_ate_15chuoi.png)
**Hình 4.4.** ATE theo đoạn trên 15 chuỗi, chia theo nhóm.

![Hình 4.5](figures/ch4_quy_dao.png)
**Hình 4.5.** Quỹ đạo nhìn từ trên xuống của ba chuỗi: VICON (xanh lá), odometry với độ sâu thật (xanh dương, nét
đứt), odometry với độ sâu dự đoán (đỏ). Chấm vàng là điểm bắt đầu mỗi đoạn.

### 4.5.3. Phân tích

**a) Độ sâu dự đoán đủ tốt để định vị.** Với độ sâu dự đoán, ATE trung bình là 0,64 m trên các đoạn có chiều dài
vài mét tới hơn 10 m. Ở các chuỗi thuận lợi (`zoom_hot_obj_dark_move`, `zoom_close_rotation`,
`zoom_cold_camera_rotation`, `no_zoom_dark2`), ATE chỉ 0,16–0,28 m và quỹ đạo bám sát hình dạng quỹ đạo thật
(Hình 4.5 trái, giữa).

**b) Giới hạn chính nằm ở thuật toán odometry, không chỉ ở độ sâu.** Ngay cả với độ sâu thật, ATE vẫn còn 0,42 m và
trôi 9,6 %. Nghĩa là khoảng 2/3 sai số còn lại xuất phát từ bản thân phương pháp ICP từng bước không có đóng vòng
(loop closure): mỗi bước sai một chút và sai số cộng dồn. Phần chênh lệch giữa độ sâu dự đoán và độ sâu thật
(0,64 so với 0,42 m) là phần do mạng gây ra. Ở một số chuỗi (`zoom_walking_far`, `no_zoom_dim`, `no_zoom_dark`), độ sâu
dự đoán thậm chí cho kết quả bằng hoặc tốt hơn độ sâu thật, do độ sâu dự đoán mượt hơn và không có lỗ, trong khi độ sâu
thật bị thiếu ở vùng xa và biên vật.

**c) Ảnh hưởng của kiểu chuyển động.** Chuỗi chuyển động chậm, quay quanh vật gần (`zoom_*_rotation`,
`zoom_hot_obj_*`) cho kết quả tốt: cảnh gần có nhiều hình khối khoá được cả 6 bậc tự do của ICP. Chuỗi đi lại nhiều
trong phòng (`zoom_moving_around`, 2,13 m) hoặc nhìn ra vùng xa, phẳng (`no_zoom_bright*`, trôi 15–21 %) kém hơn: khi
camera chủ yếu thấy tường phẳng, ICP không xác định được chuyển động trượt dọc tường.

**d) Rung theo từng frame.** Quỹ đạo đỏ trong Hình 4.5 có dạng răng cưa: vị trí nhảy qua lại vài cm giữa các frame
liền nhau, dù xu hướng chung bám theo quỹ đạo thật. Nguyên nhân là độ sâu dự đoán dao động nhẹ giữa các frame (đặc biệt
ở biên vật) và các frame lặp khiến một số bước phải bù chuyển động của nhiều frame. Chỉ số RPE50 (0,10 m trên 50 frame)
phản ánh hiện tượng này. Có thể giảm bằng làm mượt quỹ đạo hoặc tối ưu đồ thị pose (hướng phát triển).

**e) Đứt bản ghi.** Nhiều chuỗi có 3–12 đoạn (Bảng 4.11). Nếu tính trên cả chuỗi không chia đoạn, ATE trung bình
tăng lên 0,79 m, chủ yếu vì hướng camera lệch vĩnh viễn sau mỗi chỗ đứt chứ không phải do thuật toán. Đánh giá theo
đoạn phản ánh đúng hơn chất lượng odometry; chế độ `odom_reanchor:=true` thể hiện cách đánh giá này trực quan trong
RViz.

---

## 4.6. Thử nghiệm tinh chỉnh mạng theo ràng buộc hình học

### 4.6.1. Ý tưởng và thiết lập

Mạng gốc được huấn luyện để từng ảnh độ sâu đúng với ảnh độ sâu thật, nhưng không có ràng buộc nào giữa các frame. Thử
nghiệm này tinh chỉnh mạng bằng hai hàm mất mát bổ sung, nhằm làm độ sâu **nhất quán hình học** hơn cho odometry:

- **nhất quán hình học giữa cặp frame:** dùng pose VICON chiếu point cloud frame này sang frame kia, phạt chênh lệch
  độ sâu;
- **pháp tuyến:** phạt sai lệch hướng pháp tuyến bề mặt so với độ sâu thật.

**Bảng 4.13.** Các lần chạy tinh chỉnh

| Lần chạy | $\lambda_{geo}$ | $\lambda_{normal}$ | Đóng băng BatchNorm | Số bước |
|---|---|---|---|---|
| A | 5 | 0,5 | không | 3.000 |
| B | 15 | 1,0 | không | 3.000 |
| C | 15 | 1,0 | **có** | 1.500 |

Checkpoint được chọn **chỉ bằng odometry trên 4 chuỗi train** dùng để dò tham số; các chuỗi giữ riêng chỉ dùng một
lần để báo cáo.

### 4.6.2. Kết quả

**Bảng 4.14.** ATE theo đoạn trung bình trên 4 chuỗi dò tham số (dùng để chọn checkpoint)

| Mạng gốc | A-1500 | A-3000 | B-1500 | B-3000 | C-1000 | C-1500 |
|---|---|---|---|---|---|---|
| **0,48 m** | 0,66 | 0,64 | 0,61 | 0,65 | 0,60 | 0,61 |

Về độ sâu, tinh chỉnh C-1000 cải thiện rất ít trên tập valid (AbsRel 0,1013 → 0,1009; RMSE 0,511 → 0,502). Về
odometry (Bảng 4.12): trung bình 15 chuỗi gần như không đổi (0,64 → 0,62 m), tốt lên ở 8 chuỗi train còn lại
(0,75 → 0,61 m) nhưng **kém đi ở 3 chuỗi giữ riêng** (0,57 → 0,67 m) – riêng `no_zoom_dark2` trôi tăng từ 19 % lên 49 %.

### 4.6.3. Nhận xét

1. **BatchNorm phải được đóng băng.** Batch khi tinh chỉnh nhỏ và các mẫu tương quan mạnh (cặp frame liền nhau cùng
   chuỗi), nên cập nhật thống kê BatchNorm làm lệch phân phối đặc trưng. Lần chạy A, B (không đóng băng) kém hơn C.
2. **Không checkpoint tinh chỉnh nào tốt hơn mạng gốc trên chính tập dùng để chọn.** Cải thiện ở 8 chuỗi train còn
   lại không lặp lại ở các chuỗi giữ riêng, nên đây nhiều khả năng là khớp quá mức (overfitting) vào các chuỗi có
   VICON trong tập train.
3. **Quyết định:** giữ mạng gốc làm mặc định cho hệ thống. Thử nghiệm vẫn có giá trị như một kết quả âm có kiểm soát,
   và cho thấy tầm quan trọng của giao thức chọn mô hình: nếu chọn checkpoint theo cả 15 chuỗi (gồm chuỗi giữ riêng),
   ta đã có thể kết luận sai rằng tinh chỉnh giúp ích.

---

## 4.7. So sánh với bài báo gốc

**Bảng 4.15.** Điểm giống và khác so với bài báo [Şahin et al.]

| Khía cạnh | Bài báo | Đồ án |
|---|---|---|
| Mạng độ sâu | Eff-B0 + RC/Liquid + T-RefNet | Dùng lại checkpoint, kiến trúc không đổi |
| Độ chính xác độ sâu (test) | AbsRel 0,076 | Tái tạo 0,080; xác định giao thức chấm; phát hiện chuỗi trùng train/test (AbsRel 0,187 khi bỏ) |
| So sánh mô hình ảnh màu | Số liệu cho ZoeDepth, DepthAnything-V2 | Chạy lại; số liệu thô kém hơn bài báo, số căn tỉ lệ trung vị gần với bài báo |
| Tốc độ | – | Bộ nhớ đệm encoder: 127 → 46 ms/frame, kết quả không đổi; 10,8 FPS toàn hệ thống trên GPU 4 GB |
| Định vị | ORB-SLAM3 chế độ RGB-D (ảnh nhiệt + độ sâu dự đoán) | ICP point-to-plane trên point cloud, bản đồ cục bộ 3 keyframe, không đóng vòng |
| Kết quả định vị | ATE 0,11–0,39 m trên các chuỗi riêng của tác giả | ATE theo đoạn 0,64 m trung bình (0,16–0,28 m ở chuỗi thuận lợi) trên 15 chuỗi của bộ dữ liệu công bố |
| Môi trường chạy | Offline | Node ROS 2 thời gian thực, hiển thị RViz2, kiểm thử tự động |

Kết quả định vị của hai bên **không so sánh trực tiếp được**: bài báo dùng ORB-SLAM3 (có tối ưu cục bộ, đóng vòng,
đặc trưng ảnh) và chấm trên các chuỗi riêng không công bố; đồ án dùng odometry thuần hình học, không đóng vòng, chấm
trên toàn bộ 15 chuỗi có VICON trong bộ dữ liệu công bố, kể cả các chuỗi có nhiều chỗ đứt bản ghi. ATE ở các chuỗi
thuận lợi của đồ án (0,16–0,28 m) nằm trong khoảng bài báo báo cáo.

---

## 4.8. Tổng kết chương

- Mạng ước lượng độ sâu từ ảnh nhiệt đạt AbsRel 0,080 trên tập test (bài báo 0,076) và 0,101 trên tập valid; tốt
  hơn khoảng 4 lần so với hai mô hình ảnh màu lớn hơn 5–75 lần, và dự đoán đúng tỉ lệ mét mà không cần căn chỉnh.
  Khi loại chuỗi trùng với tập train, AbsRel là 0,187 – con số phản ánh trung thực hơn khả năng khái quát.
- Hệ thống mô phỏng ROS 2 chạy 10,8 FPS trên GPU 4 GB nhờ bộ nhớ đệm đặc trưng encoder (nhanh gấp 2,7 lần, kết quả
  không đổi), được kiểm chứng bằng 19 bài kiểm thử tự động.
- Visual odometry từ độ sâu dự đoán đạt ATE theo đoạn 0,64 m trung bình trên 15 chuỗi, 0,16–0,28 m ở các chuỗi
  thuận lợi. So với cận trên dùng độ sâu thật (0,42 m), phần lớn sai số còn lại đến từ việc thiếu đóng vòng và tối ưu
  toàn cục – đây là hướng cải tiến chính.
- Tinh chỉnh mạng theo ràng buộc hình học không cải thiện odometry trên các chuỗi giữ riêng, nên mạng gốc được giữ
  làm mặc định.
