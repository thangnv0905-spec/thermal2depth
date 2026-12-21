# Giải thích chi tiết mạng ước lượng độ sâu từ ảnh nhiệt

Tài liệu này giải thích từ khái niệm nền (machine learning, deep learning) tới từng khối của mạng
`eff_liq_rat_64`, cách nó được huấn luyện, và đường đi từ ảnh nhiệt tới hình hiện trong RViz2.
Mọi con số (kích thước tensor, số tham số, tham số huấn luyện) lấy từ code trong `liquid_network/` và từ
checkpoint `checkpoints/eff_liq_rat_64/best_model_ema.pt`.

Hình minh hoạ (vẽ lại bằng các script cùng tên `make_*.py` trong `docs/figures/`):

| Hình | Nội dung |
|---|---|
| `docs/figures/kien_truc_mang.png` | kiến trúc mạng, kích thước từng tầng, số tham số |
| `docs/figures/mang_tung_buoc.png` | một frame thật đi qua từng khối: ảnh trung gian, kết quả, sai số |
| `docs/figures/diem_3d.png` | ảnh độ sâu → point cloud 3D (thứ RViz vẽ) |

---

## 0. Bức tranh tổng thể

```
ảnh nhiệt 14-bit ──► chuẩn hoá ──► [ MẠNG NƠ-RON ] ──► ảnh độ sâu (mét) ──┬─► /depth/predicted        (số thật, 32FC1)
  640×512             256×320       4,6 triệu tham số     256×320        ├─► /depth/predicted_color  (tô màu để xem)
                                     (5 frame gần nhất)                    └─► /camera/points          (point cloud 3D)
```

Camera nhiệt **không đo được khoảng cách**. Nó chỉ đo nhiệt độ bề mặt. Mạng nơ-ron *học* cách đoán khoảng cách
từ hình dạng, vị trí, độ mờ, phối cảnh… trong ảnh nhiệt, giống như con người nhìn một tấm ảnh vẫn đoán được
cái bàn gần hơn bức tường.

---

## 1. Khái niệm nền: machine learning và deep learning

### 1.1. Machine learning (học máy)

Thay vì lập trình tay quy tắc «pixel này sáng thì cách 2 m», ta đưa cho máy **rất nhiều ví dụ có đáp án**
và để máy tự tìm quy tắc. Ở đây:

- **Đầu vào x**: ảnh nhiệt.
- **Đáp án y (nhãn, ground truth)**: ảnh độ sâu thật `Depth_T/*.npy`, đo bằng cảm biến độ sâu rồi chiếu sang
  góc nhìn camera nhiệt. Pixel = 0 nghĩa là cảm biến không đo được → bỏ qua (mask).
- **Mô hình f(x; θ)**: một hàm có rất nhiều tham số θ (ở đây 4 603 897 số thực).
- **Học** = chỉnh θ sao cho f(x; θ) gần y nhất trên tập huấn luyện.

Kiểu học có đáp án như vậy gọi là **học có giám sát** (supervised learning).

### 1.2. Deep learning (học sâu)

Mô hình là **mạng nơ-ron nhiều tầng**. Mỗi tầng biến đổi dữ liệu một chút, tầng sau dùng kết quả tầng trước.
Tầng đầu nhận ra cạnh và biên; tầng giữa nhận ra mảng và bề mặt; tầng sâu hiểu bố cục cả cảnh.
«Sâu» = nhiều tầng.

### 1.3. Phép tích chập (convolution)

Phép toán chính với ảnh. Một **bộ lọc** nhỏ 3×3 (9 trọng số học được) trượt khắp ảnh; tại mỗi vị trí nhân từng
số với pixel bên dưới rồi cộng lại:

```
ảnh (một mảnh 3×3)     bộ lọc 3×3          kết quả tại pixel giữa
 0.2 0.2 0.8          -1  0  1
 0.2 0.2 0.8    ⊙     -1  0  1     =   (0.8+0.8+0.8) − (0.2+0.2+0.2) = 1.8   → có cạnh dọc
 0.2 0.2 0.8          -1  0  1
```

Bộ lọc trên «bắt» cạnh dọc. Mạng có hàng nghìn bộ lọc, **giá trị của chúng không do người viết mà do huấn luyện
tìm ra**. Mỗi bộ lọc cho ra một **kênh** (channel); xếp các kênh lại được **bản đồ đặc trưng** (feature map),
viết là «số kênh × cao × rộng», ví dụ 16×128×160.

- **Stride 2**: bộ lọc nhảy 2 pixel một lần → ảnh ra nhỏ đi một nửa mỗi chiều.
- **Hàm kích hoạt** (ReLU = max(0, x), Swish = x·sigmoid(x), Sigmoid = 1/(1+e^(−x))): bẻ cong để mạng
  học được quan hệ phi tuyến; không có nó, chồng bao nhiêu tầng cũng chỉ là một phép nhân ma trận.
- **Batch Normalization**: chuẩn hoá giá trị mỗi kênh về cùng thang, giúp học ổn định.

### 1.4. Huấn luyện diễn ra thế nào

```
lặp hàng trăm epoch:
    lấy 8 clip (mỗi clip 5 frame liên tiếp)                    ← batch
    dự đoán độ sâu frame cuối                                  ← forward
    tính hàm mất mát L = «dự đoán sai bao nhiêu» so với đáp án  ← loss
    tính đạo hàm ∂L/∂θ cho cả 4,6 triệu tham số                 ← backpropagation
    chỉnh θ ngược hướng đạo hàm một bước nhỏ                    ← optimizer (Adam)
    sau mỗi epoch: chấm trên tập valid, lưu bản tốt nhất (AbsRel nhỏ nhất)
```

Sau khi học xong, θ được **đóng băng** và lưu vào file `.pt`. Lúc chạy mô phỏng chỉ còn forward
(gọi là **suy luận / inference**), không học thêm.

---

## 2. Đường đi của một frame qua mạng

Xem `kien_truc_mang.png` (sơ đồ) và `mang_tung_buoc.png` (ảnh thật của từng bước).
Kiến trúc dạng chữ **U**: đi xuống (encoder) → đáy (khối thời gian) → đi lên (decoder), với các cầu nối ngang (skip).

| Khối | Vào | Ra | Tham số | Vai trò |
|---|---|---|---|---|
| Tiền xử lý | 640×512, 14-bit | 1×256×320, [0,1] | 0 | đưa về cùng thang, cùng cỡ |
| ① T-RefNet | 1×256×320 | 1×256×320 | 3 713 | «chỉnh» ảnh nhiệt cho dễ học |
| ② Encoder EfficientNet-B0 | 1×256×320 | 5 tầng, tới 320×8×10 | 3 594 812 | trích đặc trưng |
| proj_in | 320×8×10 | 128×8×10 | 41 088 | thu gọn số kênh |
| ③ Khối Liquid (LTC) | 5 × 128×8×10 | 128×8×10 | 57 664 | trộn thông tin 5 frame |
| proj_out | 128×8×10 | 320×8×10 | 41 280 | trả lại số kênh |
| ④ Decoder + ⑤ đầu ra | 320×8×10 + 4 skip | 1×256×320 (mét) | 825 836 | phóng to, ra độ sâu |
| **Tổng** | | | **4 603 897** | |

### 2.1. Tiền xử lý (`core.normalize_thermal`, giống `dataset.py` lúc huấn luyện)

1. Ảnh PNG 16-bit chứa giá trị 14-bit (0…16383). Chia cho 16383 → số thực trong [0, 1].
2. Thu nhỏ 640×512 → 320×256 bằng `INTER_AREA` (lấy trung bình vùng, ít răng cưa).

Hình (a): ảnh gốc hiển thị thẳng gần như một màu xám đều, vì nhiệt độ trong phòng chỉ chiếm một dải rất hẹp
của 14 bit. Hình (b) kéo giãn tương phản **chỉ để người xem** thấy cảnh, mạng không nhận ảnh (b).
Không kéo giãn trước khi vào mạng là cố ý: giữ thông tin nhiệt độ tuyệt đối; việc «chỉnh» để mạng tự học
(khối ①).

### 2.2. ① T-RefNet (`PreNormalizeNet` trong `DispNet.py`)

4 lớp tích chập 3×3, giữ nguyên kích thước ảnh:

```
1 kênh ─Conv3×3─► 16 ─ReLU─Conv3×3─► 16 ─ReLU─Conv3×3─► 8 ─ReLU─Conv3×3─► 1 ─Sigmoid─► [0,1]
```

- **Mục đích**: ảnh nhiệt khác nhau rất nhiều giữa các cảnh (phòng lạnh/nóng, camera tự chỉnh độ lợi AGC).
  Thay vì cố định một công thức chuẩn hoá, mạng tự học một phép biến đổi cục bộ (mỗi pixel nhìn vùng 9×9
  quanh nó) giúp encoder làm việc dễ hơn. Nó được học **cùng lúc** với cả mạng, không có nhãn riêng.
- Hình (c): sau T-RefNet ảnh bị **đảo sáng–tối** và tăng tương phản ở biên vật. Giá trị thật chỉ nằm trong
  0,566–0,583 (dải hẹp, nhưng encoder vẫn phân biệt được vì có Batch Normalization phía sau); hình đã kéo giãn
  để mắt người thấy. Đây cũng là ảnh trên topic `/thermal/refined`.
- Rất nhỏ: 3,7 nghìn tham số (0,08 % mạng).

### 2.3. ② Encoder EfficientNet-B0 (`efficientnet_encoder.py`, thư viện `timm`)

**Encoder** = phần «nhìn và hiểu». Ảnh nhỏ dần, số kênh tăng dần:

| Tầng | Kích thước ra | Mỗi ô «nhìn» khoảng | Thường học được |
|---|---|---|---|
| E1 | 16×128×160 | vài pixel | cạnh, biên, chênh nhiệt |
| E2 | 24×64×80 | ~10 px | góc, đường thẳng, kết cấu |
| E3 | 40×32×40 | ~30 px | mảng: một mảng tường, chân bàn |
| E4 | 112×16×20 | ~60–100 px | vật thể, bề mặt |
| E5 (đáy) | 320×8×10 | gần cả ảnh | bố cục: sàn ở dưới, tường ở xa, vật ở giữa |

- **EfficientNet-B0** là mạng phân loại ảnh nổi tiếng (Google, 2019) được thiết kế để **chính xác nhưng nhẹ**.
  Ta chỉ dùng phần trích đặc trưng (bỏ phần phân loại).
- Viên gạch cơ bản là **MBConv** (16 khối):
  1. Conv 1×1 **mở rộng** số kênh (×6),
  2. **Depthwise conv** 3×3 hoặc 5×5: mỗi kênh có bộ lọc riêng → rẻ hơn conv thường ~8–9 lần,
  3. **Squeeze-and-Excitation**: tính «mức quan trọng» của từng kênh trên toàn ảnh rồi nhân lại
     (tăng kênh hữu ích, giảm kênh vô ích),
  4. Conv 1×1 **thu gọn** lại, cộng tắt với đầu vào (residual) nếu cùng kích thước.
- **Khởi tạo từ ImageNet** (`pretrained=True` lúc bắt đầu huấn luyện): trọng số đã học trên 1,2 triệu ảnh màu,
  nên đã biết «cạnh», «góc», «vật» là gì. Lớp đầu được `timm` đổi từ 3 kênh RGB thành 1 kênh (cộng trọng số
  3 kênh lại). Đây là **học chuyển giao** (transfer learning): học nhanh hơn, cần ít dữ liệu hơn.
- Chiếm 78 % tham số của mạng.
- Hình (d) E1: sáng ở **biên vật** (thùng carton, cột, mép bàn). Hình (e) E3: các **mảng** rõ hơn, chi tiết
  mờ đi. Hình (f) E5: chỉ còn 8×10 ô; hàng dưới (sàn, gần camera) kích hoạt mạnh, phần giữa trên (tường xa)
  yếu — mạng đã nắm **bố cục** cảnh.
  (Các hình d–h là *trung bình độ lớn* của mọi kênh, chỉ để hình dung; từng kênh riêng mang thông tin khác nhau.)

### 2.4. proj_in / proj_out

Conv 1×1 = trộn kênh tại từng ô, không nhìn hàng xóm. `proj_in` thu 320 → 128 kênh để khối thời gian nhẹ hơn;
`proj_out` trả 128 → 320 để decoder nhận đúng số kênh nó cần.

### 2.5. ③ Khối thời gian Liquid / LTC (`temporal_liquid.py`)

**Vấn đề**: đoán độ sâu từ **một** ảnh thì rung, nhấp nháy giữa các frame (mỗi frame một chút nhiễu khác).
**Ý tưởng**: cho mạng **nhớ** vài frame trước. Camera di chuyển chậm nên 5 frame liền nhau gần giống nhau;
trộn chúng lại cho kết quả ổn định hơn.

**Cách làm**: mỗi ô trong 80 ô (8×10) của đáy có một **chuỗi thời gian** 5 vector 128 chiều
(frame t−4, …, t). Một mạng nơ-ron hồi quy kiểu **Liquid Time-Constant (LTC)** đọc lần lượt 5 vector,
mang theo một **trạng thái** 64 số (64 «nơ-ron») từ frame này sang frame sau. 80 ô dùng **chung** một bộ
tham số (giống conv dùng chung bộ lọc).

**Mỗi nơ-ron** i có «điện thế màng» vᵢ. Nó được mô tả bằng phương trình vi phân (lấy cảm hứng từ nơ-ron
sinh học của giun *C. elegans*):

```
Cm · dvᵢ/dt = gleak·(vleak − vᵢ)  +  Σⱼ wⱼᵢ · σ(vⱼ) · (Eⱼᵢ − vᵢ)  +  Σₖ ŵₖᵢ · σ(xₖ) · (Êₖᵢ − vᵢ)
              └── rò rỉ về mức nghỉ ┘   └── tín hiệu từ nơ-ron khác ┘   └── tín hiệu từ đầu vào x ┘
```

- σ(·) là hàm sigmoid có tâm μ và độ dốc s riêng cho mỗi kết nối; E là «điện thế đảo» (kéo v về phía nào).
- Mức «mở» của mỗi kết nối phụ thuộc chính trạng thái → **hằng số thời gian thay đổi theo dữ liệu**
  («liquid»): khi đầu vào thay đổi mạnh nơ-ron phản ứng nhanh, khi ổn định thì nhớ lâu.
- Code giải phương trình bằng **11 bước lặp nhỏ** mỗi frame (ODE unfolding, kiểu Euler nửa ẩn):
  ```
  v ← (Cm/Δ · v + gleak·vleak + Σ w·σ(v)·E + Σ ŵ·σ(x)·Ê) / (Cm/Δ + gleak + Σ w·σ(v) + Σ ŵ·σ(x))
  ```
  Δ = 0,033 s / 11. Dạng chia này luôn ổn định (không bùng nổ giá trị).
- Sau frame t, **readout** tuyến tính 64 → 128 ra đặc trưng đã trộn thời gian.
- Ưu điểm so với LSTM/GRU: rất ít tham số (57,7 nghìn), động học liên tục, hợp với chuỗi camera.
  Repo cũng có biến thể ConvGRU (thư mục `gru/`) để so sánh.

Hình (g) và (h): trước và sau khối Liquid. Sau khi trộn, hàng dưới (sàn) đồng đều hơn, vùng vật thể
được nhấn rõ hơn.

**Trong mô phỏng ROS**: encoder chỉ chạy cho frame **mới**; đáy của 4 frame cũ được **lưu đệm** (cache),
nên mỗi frame chỉ tốn 1 lần encoder thay vì 5 (127 → 46 ms, kết quả giống hệt).
Khi mới bắt đầu, chưa đủ 5 frame thì lặp lại frame cũ nhất cho đủ.

### 2.6. ④ Decoder (`DepthDecoder` trong `DispNet.py`)

**Decoder** = phần «vẽ lại» ảnh độ sâu từ đặc trưng. 5 tầng, mỗi tầng:

```
x ─Conv3×3+ReLU─► phóng ×2 (nearest) ─► nối (concat) với skip từ encoder cùng cỡ ─► Conv3×3+ReLU
```

| Tầng | Ra | Skip nối thêm |
|---|---|---|
| 4 | 128×16×20 | E4 (112 kênh) |
| 3 | 64×32×40 | E3 (40 kênh) |
| 2 | 32×64×80 | E2 (24 kênh) |
| 1 | 16×128×160 | E1 (16 kênh) |
| 0 | 8×256×320 | — |

- **Tại sao cần skip connection?** Đáy chỉ có 8×10 ô: biết «có cái bàn ở giữa, cách ~1,5 m» nhưng không biết
  mép bàn chính xác ở pixel nào. Encoder tầng nông (E1, E2) còn giữ chi tiết biên. Nối thẳng chúng sang decoder
  → độ sâu vừa **đúng giá trị** (từ đáy) vừa **sắc nét ở biên** (từ skip). Đây là ý tưởng của U-Net (2015),
  kiến trúc decoder lấy theo Monodepth2.

### 2.7. ⑤ Đầu ra

```
độ sâu = 10 · sigmoid(Conv3×3(x)) + 0,01        (mét)
```

- Sigmoid ∈ (0, 1) → độ sâu luôn trong **0,01 – 10,01 m**: không bao giờ âm, không bao giờ vô lý.
  Phòng thí nghiệm sâu tối đa vài mét nên dải này đủ.
- Mạng ra **trực tiếp mét** (độ sâu tuyệt đối có tỉ lệ thật), không cần căn chỉnh tỉ lệ sau — khác với
  nhiều mạng đơn ảnh chỉ đoán độ sâu tương đối. Có được nhờ học có giám sát với đáp án tính bằng mét.
- Lúc huấn luyện decoder còn ra thêm 3 ảnh nhỏ hơn (128×160, 64×80, 32×40); khi chạy chỉ lấy ảnh 256×320.

Hình (i) là kết quả, (j) là đáp án thật, (k) là sai số tương đối từng pixel, (l) so một hàng ngang.
Frame này AbsRel = 0,103 (sai trung bình ~10 %). Sai nhiều nhất ở **biên vật** (một pixel ở biên rơi vào
vật gần hay tường xa là chênh vài mét) và ở **vùng xa** (tường trái bị đoán gần hơn ~0,4 m).

---

## 3. Huấn luyện (`train.py`, `train.sh`)

### 3.1. Dữ liệu

- Mỗi mẫu là một **clip 5 frame liên tiếp** của một chuỗi trong `train.txt`; mạng đoán độ sâu frame cuối và
  được chấm với `Depth_T` của frame đó.
- Tăng cường dữ liệu (augmentation): **lật ngang** ngẫu nhiên (cả ảnh lẫn độ sâu) → mạng không học thuộc
  hướng trái/phải.
- Pixel có độ sâu thật = 0 (cảm biến không đo được) bị loại khỏi hàm mất mát (mask).

### 3.2. Hàm mất mát (`loss_functions.py`), cấu hình mặc định `train.sh`

```
L = 1,0·L1  +  0,25·SSIM  +  0,15·Smooth  +  0,1·Ordinal
```

| Thành phần | Công thức / ý nghĩa | Phạt cái gì |
|---|---|---|
| **L1** | trung bình \|dự đoán − thật\| trên pixel hợp lệ | sai giá trị (mét) — thành phần chính |
| **SSIM** | (1 − SSIM)/2 trên cửa sổ 3×3 | sai **cấu trúc** cục bộ: biên, độ dốc bề mặt |
| **Smooth** (edge-aware) | \|∂d/∂x\|·e^(−\|∂I/∂x\|) + tương tự theo y | độ sâu gồ ghề ở nơi ảnh **phẳng**; cho phép nhảy ở nơi ảnh có cạnh |
| **Ordinal** | lấy ngẫu nhiên 4096 cặp pixel chênh > 0,15 m, phạt khi thứ tự gần/xa bị đảo: softplus(−sign(Δthật)·Δđoán) | sai **thứ tự** gần–xa |

(Code còn hỗ trợ SiLog, BerHu và một loss nhất quán thời gian; với cấu hình mặc định SiLog/BerHu tắt,
và nhánh loss thời gian không được kích hoạt vì điều kiện `temporal_mode == "liquid"` không khớp
thuộc tính của `DispNetSeq` — khối Liquid vẫn được học qua loss của frame cuối.)

### 3.3. Tối ưu

| Thiết lập | Giá trị | Ý nghĩa |
|---|---|---|
| Optimizer | Adam, lr = 2·10⁻⁴ | bước học tự điều chỉnh theo từng tham số |
| Lịch lr | Cosine annealing warm restarts (T₀ = 10, ×2), lr min 10⁻⁶ | lr giảm dần theo hình cos rồi «khởi động lại» → thoát cực tiểu kém |
| Batch | 8 clip | |
| Gradient clipping | chuẩn ≤ 1,0 | tránh bùng nổ gradient (quan trọng với mạng hồi quy) |
| **EMA** | decay 0,999 | giữ thêm một bản trọng số = trung bình trượt của các bước gần đây → mượt, ổn định hơn. Checkpoint dùng: `best_model_ema.pt` |
| Chọn mô hình | AbsRel nhỏ nhất trên tập valid | |

---

## 4. Từ ảnh độ sâu tới RViz2

Node `sim_node.py`, mỗi frame:

1. Gọi mạng → mảng `depth` 256×320 số thực (mét).
2. Publish:
   - `/depth/predicted` — ảnh **32FC1**: mỗi pixel là một số float = mét. Đây là dữ liệu thật, các node khác
     (odometry, SLAM) dùng cái này.
   - `/depth/predicted_color` — cùng dữ liệu nhưng **tô màu** (bảng màu inferno, dải cố định 0,5–6 m:
     gần = tối/tím, xa = vàng sáng) để mắt người xem. GT tô cùng thang (`/depth/ground_truth_color`) nên so
     trực tiếp được; `/depth/error_color` là sai số.
   - `/camera/points` — **point cloud**: mỗi pixel (u, v) có độ sâu Z thành một điểm 3D
     ```
     X = (u − cx) · Z / fx        Y = (v − cy) · Z / fy        Z = depth(u, v)
     ```
     với fx, fy, cx, cy là ma trận nội tại K của camera nhiệt (`cam_T.txt`, đã đổi theo tỉ lệ 640×512 → 320×256).
     Xem `diem_3d.png`: ảnh độ sâu bên trái thành «căn phòng 3D» bên phải — sàn, tường, các thùng carton.
3. Point cloud được đặt vào thế giới bằng pose (VICON hoặc odometry) qua TF, nên trong RViz nó nằm đúng chỗ
   trong phòng và đi theo camera.

---

## 5. Đo chất lượng

Trên từng pixel hợp lệ, d = dự đoán, d* = thật:

| Chỉ số | Công thức | Ý nghĩa | Kết quả (test, 8 891 frame) |
|---|---|---|---|
| AbsRel ↓ | trung bình \|d − d*\| / d* | sai tương đối | 0,080 (~8 %) |
| RMSE ↓ | √(trung bình (d − d*)²) | sai tuyệt đối (m), phạt nặng lỗi lớn | 0,420 m |
| δ < 1,25 ↑ | % pixel có max(d/d*, d*/d) < 1,25 | % pixel sai dưới 25 % | 92,1 % |
| δ < 1,25² ↑ | ngưỡng 1,5625 | | 95,9 % |
| δ < 1,25³ ↑ | ngưỡng 1,953 | | 97,7 % |

So sánh (Bảng II): ZoeDepth (344 triệu tham số) AbsRel 0,305; DepthAnything-V2-Small (24,8 triệu) 0,318;
mạng này (4,6 triệu) **0,080**, nhanh nhất. Lưu ý: chuỗi `zoom_semi_bright` (69 % frame test) cũng có trong
train; bỏ chuỗi đó AbsRel ≈ 0,19.

---

## 6. Điểm mạnh và hạn chế

**Mạnh**
- Nhẹ (4,6 triệu tham số, 18,6 MB), chạy ~46 ms/frame trên GPU 4 GB → thời gian thực.
- Ra độ sâu theo mét, đủ để dựng point cloud và chạy odometry.
- Khối thời gian làm độ sâu ổn định giữa các frame.

**Hạn chế**
- Học có giám sát → chỉ tốt trong môi trường giống dữ liệu huấn luyện (phòng thí nghiệm trong nhà);
  sang cảnh lạ (chuỗi không có trong train) sai tăng rõ.
- Biên vật bị nhoè (decoder phóng nearest + loss L1 trung bình hoá) → điểm «bay» ở biên trong point cloud.
- Vùng xa, vùng ít chênh nhiệt (tường phẳng cùng nhiệt độ) khó đoán nhất.
- Dải cứng 0,01–10 m, không dùng được ngoài trời xa.
