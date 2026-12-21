# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

Chương này trình bày các kiến thức nền mà hệ thống ở Chương 3 dựa vào. Phần đầu (2.1–2.5) thuộc về học sâu cho bài
toán ước lượng độ sâu: mạng tích chập kiểu encoder–decoder, mạng hồi quy cho chuỗi ảnh, khối tiền xử lý ảnh nhiệt,
hàm mất mát và chỉ số đánh giá. Phần sau (2.6–2.8) thuộc về hình học và định vị: mô hình camera, đăng ký point cloud
và chỉ số đánh giá quỹ đạo. Mục 2.9 giới thiệu ROS 2 – nền tảng của hệ thống mô phỏng.

> Ghi chú cho người viết: danh mục tài liệu tham khảo ở cuối chương đánh số [1]–[24]; khi ghép báo cáo cần đánh số
> lại theo danh mục chung. Ký hiệu toán viết theo LaTeX (`$…$`), Word hỗ trợ nhập trực tiếp qua Equation.

---

## 2.1. Mạng nơ-ron tích chập và kiến trúc encoder–decoder

### 2.1.1. Bài toán ước lượng độ sâu đơn ảnh

Ước lượng độ sâu đơn ảnh (monocular depth estimation) là bài toán tìm hàm $f_\theta$ ánh xạ một ảnh $I$ kích thước
$H\times W$ thành ảnh độ sâu $D = f_\theta(I) \in \mathbb{R}_{>0}^{H\times W}$, trong đó $D(u,v)$ là khoảng cách từ
camera tới điểm trong cảnh mà pixel $(u,v)$ nhìn thấy, đo dọc theo trục quang học. Bài toán này **không xác định duy
nhất** về mặt hình học: vô số cảnh 3D cho cùng một ảnh. Mạng nơ-ron giải quyết bằng cách học các tiên nghiệm từ dữ liệu
– kích thước điển hình của vật, phối cảnh của sàn và tường, độ mờ theo khoảng cách. Khi huấn luyện có giám sát với độ
sâu thật đơn vị mét, mạng học được cả **tỉ lệ tuyệt đối** của cảnh, với điều kiện camera và môi trường lúc dùng tương
tự lúc huấn luyện [1].

### 2.1.2. Phép tích chập

Một lớp tích chập 2D biến bản đồ đặc trưng $X \in \mathbb{R}^{C_{in}\times H\times W}$ thành
$Y \in \mathbb{R}^{C_{out}\times H'\times W'}$:

$$Y_{o}(u,v) = b_o + \sum_{c=1}^{C_{in}} \sum_{i,j} K_{o,c}(i,j)\, X_c(s\,u+i,\; s\,v+j)$$

với $K$ là các bộ lọc (thường 3×3) học được và $s$ là bước nhảy (stride); $s=2$ làm ảnh nhỏ đi một nửa mỗi chiều.
Hai tính chất làm tích chập phù hợp với ảnh: **chia sẻ trọng số** (một bộ lọc dùng cho mọi vị trí) và **trường tiếp
nhận cục bộ** (mỗi đầu ra chỉ phụ thuộc lân cận). Chồng nhiều lớp làm trường tiếp nhận lớn dần: lớp nông phản ứng với
cạnh, lớp sâu phản ứng với vật thể và bố cục.

Sau mỗi tích chập thường có **chuẩn hoá theo batch** (Batch Normalization) [2]

$$\hat x = \gamma\,\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}} + \beta$$

và một **hàm kích hoạt** phi tuyến: ReLU $\max(0,x)$, Sigmoid $\sigma(x)=1/(1+e^{-x})$, hoặc Swish $x\,\sigma(x)$ [3].
Khi suy luận, $\mu_B, \sigma_B$ được thay bằng thống kê trượt tích luỹ lúc huấn luyện – chi tiết này quan trọng cho bộ
nhớ đệm đặc trưng (3.4.3) và cho việc đóng băng BatchNorm khi tinh chỉnh (3.7).

### 2.1.3. EfficientNet-B0

EfficientNet [4] là họ mạng phân loại ảnh được thiết kế bằng tìm kiếm kiến trúc, sau đó **co giãn đồng thời** độ sâu,
độ rộng và độ phân giải theo một hệ số chung. Bản nhỏ nhất, EfficientNet-B0, đạt độ chính xác ImageNet tương đương
ResNet-50 với ít hơn khoảng 5 lần tham số.

Viên gạch của EfficientNet là khối **MBConv** (mobile inverted bottleneck) [5] kèm **Squeeze-and-Excitation** [6]:

1. tích chập 1×1 mở rộng số kênh (hệ số 6);
2. tích chập **depthwise** 3×3 hoặc 5×5: mỗi kênh có bộ lọc riêng, chi phí giảm khoảng $k^2$ lần so với tích chập
   thường;
3. Squeeze-and-Excitation: lấy trung bình toàn ảnh mỗi kênh, qua hai lớp kết nối đầy đủ ra trọng số $s_c\in(0,1)$, nhân
   lại vào kênh $c$ – mạng tự học kênh nào quan trọng;
4. tích chập 1×1 thu gọn số kênh, cộng tắt với đầu vào khi cùng kích thước (residual).

Khi dùng làm **encoder** cho bài toán dự đoán dày đặc, phần phân loại bị bỏ và lấy đặc trưng ở 5 mức phân giải
(1/2, 1/4, 1/8, 1/16, 1/32 kích thước ảnh). Trọng số khởi tạo từ ImageNet (**học chuyển giao**) giúp mạng hội tụ
nhanh và cần ít dữ liệu hơn.

### 2.1.4. Decoder và kết nối tắt

Encoder làm mất độ phân giải không gian. **Decoder** khôi phục lại bằng các tầng phóng to (nội suy ×2) xen kẽ tích chập.
Kiến trúc U-Net [7] bổ sung **kết nối tắt** (skip connection): đặc trưng encoder cùng độ phân giải được nối (concat)
vào decoder, mang chi tiết biên mà tầng sâu đã đánh mất. Decoder của hệ thống theo thiết kế của DispNet [8] và
Monodepth2 [9]: 5 tầng, mỗi tầng $\text{Conv}_{3\times3}\to\text{phóng}\times2\to\text{concat skip}\to\text{Conv}_{3\times3}$,
có đầu ra ở 4 tỉ lệ (dùng để tính mất mát nhiều tỉ lệ khi huấn luyện). Đầu ra cuối được giới hạn bằng sigmoid:

$$D = d_{max}\cdot\sigma(z) + d_{min},\qquad d_{max}=10,\; d_{min}=0{,}01 \text{ (m)}$$

đảm bảo độ sâu luôn dương và trong khoảng hợp lý cho môi trường trong nhà.

---

## 2.2. Mạng hồi quy cho chuỗi ảnh

Ước lượng độ sâu từng frame độc lập cho kết quả dao động giữa các frame liền nhau (nhấp nháy), vì mỗi frame chứa nhiễu
khác nhau. Khi camera chuyển động chậm, các frame liên tiếp gần như cùng nội dung; một khối **hồi quy** (recurrent) đặt
ở đáy mạng có thể tích luỹ thông tin qua thời gian để kết quả ổn định hơn.

### 2.2.1. ConvGRU

GRU [10] là đơn vị hồi quy có cổng. ConvGRU [11] thay phép nhân ma trận bằng tích chập để giữ cấu trúc không gian của
trạng thái ẩn $h_t \in \mathbb{R}^{C\times H\times W}$:

$$
\begin{aligned}
z_t &= \sigma(W_z * x_t + U_z * h_{t-1}) &\text{(cổng cập nhật)}\\
r_t &= \sigma(W_r * x_t + U_r * h_{t-1}) &\text{(cổng đặt lại)}\\
\tilde h_t &= \tanh(W_h * x_t + U_h * (r_t \odot h_{t-1}))\\
h_t &= (1-z_t)\odot h_{t-1} + z_t \odot \tilde h_t
\end{aligned}
$$

với $*$ là tích chập và $\odot$ là nhân từng phần tử. Bài báo gốc dùng ConvGRU làm một trong các phương án so sánh.

### 2.2.2. Reservoir computing và mạng nơ-ron "lỏng"

**Reservoir computing** [12] (Liquid State Machine, Echo State Network) dùng một mạng hồi quy lớn có động học phong
phú ("bể chứa") để biến chuỗi đầu vào thành trạng thái giàu thông tin, rồi chỉ huấn luyện một lớp đọc ra tuyến tính.
Ý tưởng "lỏng" (liquid) bắt nguồn từ đây: trạng thái mạng như mặt nước gợn sóng, lưu vết các kích thích gần đây.

**Mạng hằng số thời gian lỏng** (Liquid Time-Constant, LTC) [13] là bước phát triển, lấy cảm hứng từ mô hình nơ-ron
sinh học (hệ thần kinh giun *C. elegans*). Mỗi nơ-ron $i$ có điện thế màng $v_i$ tuân theo phương trình vi phân:

$$
C_m \frac{dv_i}{dt} = g_{leak}\,(v_{leak}-v_i)
+ \sum_{j} w_{ji}\,\sigma\!\big(s_{ji}(v_j-\mu_{ji})\big)\,(E_{ji}-v_i)
+ \sum_{k} \hat w_{ki}\,\sigma\!\big(\hat s_{ki}(x_k-\hat\mu_{ki})\big)\,(\hat E_{ki}-v_i)
\tag{2.1}
$$

- số hạng thứ nhất: **rò rỉ** kéo $v_i$ về mức nghỉ $v_{leak}$ (kiểu nơ-ron Leaky Integrate-and-Fire);
- số hạng thứ hai: **khớp thần kinh** từ các nơ-ron khác; độ mở của khớp là sigmoid của điện thế nơ-ron gửi, và mỗi
  khớp kéo $v_i$ về "điện thế đảo" $E_{ji}$ của nó;
- số hạng thứ ba: khớp cảm giác từ đầu vào $x$.

Vì độ dẫn của các khớp phụ thuộc chính trạng thái, **hằng số thời gian hiệu dụng** của mỗi nơ-ron thay đổi theo dữ
liệu: phản ứng nhanh khi đầu vào thay đổi mạnh, nhớ lâu khi đầu vào ổn định. Các tham số $C_m, g_{leak}, v_{leak},
w, s, \mu, E$ đều học được (được đưa qua softplus để luôn dương khi cần).

Phương trình (2.1) được giải số bằng **lược đồ Euler nửa ẩn** (fused semi-implicit), chia khoảng thời gian một frame
$\Delta t$ thành $L$ bước nhỏ, mỗi bước:

$$
v_i \leftarrow
\frac{\frac{C_m}{\Delta t/L}\,v_i + g_{leak}\,v_{leak} + \sum_j a_{ji}E_{ji} + \sum_k \hat a_{ki}\hat E_{ki}}
     {\frac{C_m}{\Delta t/L} + g_{leak} + \sum_j a_{ji} + \sum_k \hat a_{ki}},
\qquad a_{ji}=w_{ji}\,\sigma(s_{ji}(v_j-\mu_{ji}))
\tag{2.2}
$$

Mẫu số luôn dương nên lược đồ **ổn định vô điều kiện** – trạng thái không bùng nổ. Sau khi xử lý frame $t$, đầu ra
là một phép chiếu tuyến tính của trạng thái:

$$y_t = W_{out}\, v^{(t)} + b_{out} \tag{2.3}$$

So với LSTM/GRU, LTC có ít tham số hơn với cùng số nơ-ron, có động học liên tục theo thời gian và được chứng minh là
biểu diễn tốt các chuỗi thời gian từ cảm biến [13]. Trong hệ thống, khối LTC có 64 nơ-ron, $L=11$, $\Delta t = 0{,}033$ s,
áp dụng độc lập cho từng vị trí không gian của bản đồ đặc trưng đáy (chia sẻ tham số giữa các vị trí).

---

## 2.3. Tiền xử lý ảnh nhiệt bằng mạng học được (T-RefNet)

Ảnh nhiệt khác ảnh màu ở ba điểm: (i) giá trị pixel biểu diễn bức xạ nhiệt, phụ thuộc nhiệt độ và độ phát xạ bề mặt chứ
không phụ thuộc chiếu sáng; (ii) dải động rộng (14 bit) nhưng cảnh trong nhà chỉ chiếm một dải hẹp; (iii) camera tự điều
chỉnh độ lợi (AGC) và hiệu chỉnh không đồng đều (FFC) nên cùng một vật có thể có giá trị khác nhau giữa các thời điểm.
Các phép chuẩn hoá cố định (chia cho giá trị lớn nhất, kéo giãn theo phân vị, CLAHE) không thích nghi được với mọi cảnh.

**T-RefNet** là một mạng tích chập nhỏ đặt trước encoder, học phép biến đổi ảnh nhiệt cùng lúc với cả mạng, không cần
nhãn riêng. Trong cài đặt sử dụng, T-RefNet gồm 4 lớp tích chập 3×3 (16, 16, 8, 1 kênh) với ReLU và Sigmoid ở đầu ra,
giữ nguyên kích thước ảnh (trường tiếp nhận 9×9). Nó đóng vai trò một bộ lọc tăng cường cục bộ: làm rõ biên vật, giảm
nhiễu, đưa ảnh về phân phối thuận lợi cho encoder.

---

## 2.4. Hàm mất mát

Với ảnh độ sâu dự đoán $D$, độ sâu thật $D^*$ và mặt nạ $M$ các pixel có độ sâu thật hợp lệ ($D^*>0$), hàm mất mát
của bài báo gốc là tổng có trọng số của bốn thành phần:

$$L = 0{,}9\,L_{SILog} + 0{,}4\,L_{SSIM} + 0{,}1\,L_{ord} + 0{,}1\,L_{smooth} \tag{2.4}$$

**Sai số log bất biến tỉ lệ (SILog)** [1]. Với $g_i = \log D_i - \log D^*_i$ trên $N$ pixel hợp lệ:

$$L_{SILog} = 10\sqrt{\frac1N\sum_i g_i^2 - \lambda\Big(\frac1N\sum_i g_i\Big)^2},\qquad \lambda=0{,}85$$

Số hạng thứ hai bù một phần sai số tỉ lệ chung, giúp mạng tập trung vào cấu trúc tương đối; $\lambda<1$ giữ lại một
phần ràng buộc tỉ lệ tuyệt đối. (Mã nguồn cũng hỗ trợ thay SILog bằng L1: $\frac1N\sum|D_i-D^*_i|$.)

**SSIM** [14] đo độ tương tự cấu trúc cục bộ (trên cửa sổ 3×3) giữa $D$ và $D^*$:

$$\text{SSIM}(x,y)=\frac{(2\mu_x\mu_y+C_1)(2\sigma_{xy}+C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)},\qquad
L_{SSIM}=\frac{1-\text{SSIM}}{2}$$

phạt sai lệch về biên, độ dốc bề mặt – những thứ sai số từng pixel không bắt được.

**Mất mát thứ tự (ordinal)**. Lấy ngẫu nhiên các cặp pixel $(a,b)$ có độ sâu thật chênh nhau hơn $\tau = 0{,}15$ m, với
$r_{ab}=\text{sign}(D^*_a-D^*_b)$:

$$L_{ord} = \frac1{|P|}\sum_{(a,b)\in P}\log\big(1+e^{-r_{ab}(D_a-D_b)}\big)$$

phạt khi mạng đảo thứ tự gần–xa giữa hai điểm.

**Độ mượt có nhận biết biên (edge-aware smoothness)** [9]:

$$L_{smooth} = \frac1N\sum\Big(|\partial_x D|\,e^{-|\partial_x I|} + |\partial_y D|\,e^{-|\partial_y I|}\Big)$$

khuyến khích độ sâu mượt ở nơi ảnh đầu vào $I$ phẳng, nhưng cho phép thay đổi đột ngột ở nơi ảnh có cạnh (biên vật).

**Tối ưu.** Tham số được cập nhật bằng Adam [15]. Bản trung bình trượt mũ (EMA) của trọng số,
$\bar\theta \leftarrow \alpha\bar\theta + (1-\alpha)\theta$ với $\alpha = 0{,}999$, được dùng khi đánh giá vì thường
ổn định và khái quát tốt hơn trọng số tức thời.

---

## 2.5. Chỉ số đánh giá độ sâu

Theo quy ước của Eigen et al. [1], trên $N$ pixel hợp lệ:

$$
\text{AbsRel}=\frac1N\sum_i\frac{|D_i-D_i^*|}{D_i^*},\qquad
\text{RMSE}=\sqrt{\frac1N\sum_i(D_i-D_i^*)^2},
$$
$$
\delta_k = \frac1N\Big|\Big\{i:\max\Big(\frac{D_i}{D_i^*},\frac{D_i^*}{D_i}\Big)<1{,}25^k\Big\}\Big|,\quad k=1,2,3
$$

AbsRel là sai số tương đối (không phụ thuộc thang khoảng cách), RMSE là sai số tuyệt đối theo mét và nhạy với lỗi lớn,
$\delta_k$ (thường ký hiệu a1, a2, a3) là tỉ lệ pixel có sai số tỉ lệ dưới 25 %, 56 %, 95 %. Chỉ số được tính cho từng
frame rồi lấy trung bình. Khi so sánh với các mô hình chỉ dự đoán độ sâu tương đối, người ta thường **căn tỉ lệ theo
trung vị** trước khi chấm: $D \leftarrow D\cdot\text{median}(D^*)/\text{median}(D)$.

---

## 2.6. Hình học camera

### 2.6.1. Mô hình camera lỗ kim

Mô hình lỗ kim (pinhole) [16] chiếu điểm $\mathbf X=(X,Y,Z)^\top$ trong hệ toạ độ camera (x phải, y xuống, z tiến – quy
ước quang học) lên pixel $(u,v)$:

$$
Z\begin{pmatrix}u\\v\\1\end{pmatrix} = K\begin{pmatrix}X\\Y\\Z\end{pmatrix},\qquad
K=\begin{pmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{pmatrix}
$$

$f_x, f_y$ là tiêu cự tính theo pixel, $(c_x,c_y)$ là điểm chính. Khi thay đổi kích thước ảnh theo hệ số $(s_x,s_y)$, các
phần tử của K đổi theo: $f_x, c_x$ nhân $s_x$; $f_y, c_y$ nhân $s_y$.

### 2.6.2. Từ ảnh độ sâu tới point cloud

Phép chiếu ngược: biết độ sâu $Z = D(u,v)$ của pixel, điểm 3D tương ứng là

$$X = \frac{(u-c_x)\,Z}{f_x},\qquad Y=\frac{(v-c_y)\,Z}{f_y},\qquad Z=D(u,v) \tag{2.5}$$

Áp dụng cho mọi pixel có độ sâu hợp lệ được **point cloud** của frame trong hệ toạ độ camera. Lưu ý $D$ là khoảng cách
dọc trục quang học, không phải độ dài tia; khoảng cách theo tia là
$Z\sqrt{1+((u-c_x)/f_x)^2+((v-c_y)/f_y)^2}$.

### 2.6.3. Phép biến đổi cứng SE(3)

Vị trí và hướng (pose) của camera trong thế giới là một phép biến đổi cứng

$$T=\begin{pmatrix}R&\mathbf t\\ \mathbf 0^\top&1\end{pmatrix}\in SE(3),\qquad R\in SO(3),\ \mathbf t\in\mathbb R^3$$

biến điểm từ hệ camera sang hệ thế giới: $\mathbf X_w = R\,\mathbf X_c+\mathbf t$. Các phép biến đổi ghép bằng nhân ma
trận. Chuyển động tương đối giữa hai frame là $\Delta = T_{t-1}^{-1}T_t$, và pose được **cộng dồn**:

$$T_t = T_{t-1}\,\Delta_t \tag{2.6}$$

Đây là nguyên lý của mọi phương pháp odometry, đồng thời là nguồn gốc của hiện tượng **trôi**: sai số của mỗi $\Delta_t$
được mang theo vào mọi pose phía sau. Góc quay của $R$ tính bằng $\theta=\arccos\big((\text{tr}R-1)/2\big)$.

Khi một cảm biến định vị (như VICON) đo pose của khung gắn trên thân camera chứ không phải của tâm quang học, cần thêm
phép biến đổi cố định $X$ giữa hai khung: $T_{cam} = T_{body}X$. Tìm $X$ từ các cặp chuyển động tương đối
$A_i$ (camera) và $B_i$ (thân) là bài toán **hand-eye** $B_iX = XA_i$ [17].

---

## 2.7. Đăng ký point cloud

### 2.7.1. ICP point-to-point

Cho point cloud nguồn $P=\{\mathbf p_i\}$ và đích $Q=\{\mathbf q_j\}$, đăng ký là tìm $T=(R,\mathbf t)$ sao cho $TP$
trùng khít $Q$. **ICP** (Iterative Closest Point) [18] giải bằng cách lặp hai bước:

1. **Ghép cặp:** với mỗi $\mathbf p_i$ (đã biến đổi bởi $T$ hiện tại), tìm điểm gần nhất $\mathbf q_{j(i)}$ trong $Q$; bỏ
   các cặp xa hơn ngưỡng $d_{max}$.
2. **Cập nhật:** tìm $T$ cực tiểu
   $$E(T)=\sum_i\big\|R\,\mathbf p_i+\mathbf t-\mathbf q_{j(i)}\big\|^2$$
   Bài toán có nghiệm đóng [19]: trừ trọng tâm $\bar{\mathbf p},\bar{\mathbf q}$, phân tích SVD
   $\sum_i(\mathbf p_i-\bar{\mathbf p})(\mathbf q_i-\bar{\mathbf q})^\top=U\Sigma V^\top$, khi đó $R=VU^\top$ (đổi dấu cột
   cuối nếu $\det R<0$) và $\mathbf t=\bar{\mathbf q}-R\bar{\mathbf p}$.

Lặp đến khi $E$ không giảm. ICP hội tụ về **cực tiểu cục bộ**, nên cần điểm khởi tạo gần nghiệm – trong odometry, điểm
khởi tạo là pose frame trước hoặc dự đoán theo vận tốc.

### 2.7.2. ICP point-to-plane

Biến thể point-to-plane [20] đo khoảng cách từ điểm nguồn tới **mặt phẳng tiếp xúc** tại điểm đích, với pháp tuyến
$\mathbf n_j$:

$$E(T)=\sum_i\Big(\big(R\,\mathbf p_i+\mathbf t-\mathbf q_{j(i)}\big)\cdot\mathbf n_{j(i)}\Big)^2$$

Hai bề mặt được phép **trượt** dọc nhau mà không bị phạt, nên ICP point-to-plane hội tụ nhanh hơn và chính xác hơn
rõ rệt trên các cảnh có nhiều mặt phẳng (tường, sàn, mặt bàn) [21]. Bài toán được tuyến tính hoá với góc quay nhỏ
($R\approx I+[\boldsymbol\omega]_\times$) và giải bằng bình phương tối thiểu mỗi vòng lặp. Mặt trái: nếu cảnh chỉ có
một mặt phẳng, chuyển động trượt dọc mặt phẳng **không xác định được** – nguyên nhân odometry kém ở các cảnh chỉ thấy
tường.

Hai kỹ thuật thường đi kèm: **lọc voxel** (giữ một điểm đại diện mỗi ô lập phương cạnh $v$) để giảm số điểm và làm mật
độ đồng đều; **chiến lược thô → mịn**: chạy ICP với voxel lớn, ngưỡng ghép cặp rộng trước (bắt được chuyển động lớn),
rồi tinh chỉnh với voxel nhỏ, ngưỡng hẹp.

### 2.7.3. Hàm mất mát robust Tukey

Bình phương tối thiểu nhạy với ngoại lai: một vài cặp ghép sai (do độ sâu sai ở biên vật, vùng bị che khuất) có thể
kéo lệch nghiệm. Thay $r^2$ bằng hàm robust $\rho(r)$ và giải bằng bình phương tối thiểu có trọng số lặp (IRLS) với
trọng số $w(r)=\rho'(r)/r$. Hàm **Tukey biweight**:

$$
\rho(r)=\begin{cases}\dfrac{c^2}{6}\Big[1-\big(1-(r/c)^2\big)^3\Big] & |r|\le c\\[2mm] \dfrac{c^2}{6} & |r|>c\end{cases},
\qquad
w(r)=\begin{cases}\big(1-(r/c)^2\big)^2 & |r|\le c\\ 0 & |r|>c\end{cases}
$$

Các cặp có sai lệch lớn hơn $c$ có trọng số bằng 0 – bị loại hoàn toàn khỏi nghiệm.

### 2.7.4. Keyframe và bản đồ cục bộ

Đăng ký mỗi frame với frame ngay trước (frame-to-frame) tích luỹ sai số nhanh, vì mỗi bước đều có sai số. Giải pháp
phổ biến là **keyframe**: chỉ một số frame (khi camera đã đi đủ xa hoặc quay đủ nhiều) được lưu làm tham chiếu, các frame
khác được đăng ký với keyframe. Mở rộng hơn, **bản đồ cục bộ** là hợp point cloud của vài keyframe gần nhất trong hệ
toạ độ thế giới: bề mặt dày và đầy đủ hơn, đăng ký ổn định hơn, và sai số chỉ tích luỹ khi đổi keyframe. Các hệ thống
SLAM đầy đủ còn có **đóng vòng** (loop closure) – nhận ra nơi đã đi qua và tối ưu lại toàn bộ quỹ đạo – để triệt tiêu
trôi tích luỹ.

---

## 2.8. Chỉ số đánh giá quỹ đạo

Theo chuẩn đánh giá TUM RGB-D [22], với quỹ đạo ước lượng $\{\hat T_t\}$ và quỹ đạo thật $\{T_t\}$ đã đồng bộ theo thời
gian:

**Sai số quỹ đạo tuyệt đối (ATE)**:
$$\text{ATE}=\sqrt{\frac1n\sum_{t=1}^{n}\big\|\text{trans}(\hat T_t)-\text{trans}(T_t)\big\|^2}$$

Hai quỹ đạo có thể ở hai hệ toạ độ khác nhau, nên thường **căn chỉnh** trước bằng phép biến đổi cứng (hoặc đồng dạng,
có tỉ lệ) tối ưu theo bình phương tối thiểu – **phương pháp Umeyama** [23], nghiệm đóng dựa trên SVD tương tự 2.7.1.
Khi hai quỹ đạo xuất phát cùng một pose (odometry khởi tạo từ pose thật), có thể chấm **không căn chỉnh** để phản ánh
đúng sai số mà người dùng nhìn thấy.

**Sai số tương đối (RPE)** trên khoảng $\Delta$ frame đo sai số của chuyển động cục bộ, không bị ảnh hưởng bởi trôi tích
luỹ từ trước:
$$E_t = \big(T_t^{-1}T_{t+\Delta}\big)^{-1}\big(\hat T_t^{-1}\hat T_{t+\Delta}\big),\qquad
\text{RPE}_{trans}=\sqrt{\tfrac1m\textstyle\sum_t\|\text{trans}(E_t)\|^2}$$
và tương tự cho phần quay (góc của $E_t$).

**Độ trôi (drift)** là sai số vị trí cuối quỹ đạo chia cho chiều dài quãng đường thật, tính theo phần trăm – cho biết
mỗi mét đi được thì sai bao nhiêu.

---

## 2.9. ROS 2

ROS 2 (Robot Operating System 2) [24] là bộ middleware và công cụ mã nguồn mở cho phát triển phần mềm robot, xây dựng
trên chuẩn truyền thông DDS. Các khái niệm dùng trong hệ thống:

- **Node:** một tiến trình thực hiện một chức năng (ví dụ: chạy mạng và odometry). Node khai báo **tham số** có thể đặt
  khi khởi động hoặc thay đổi lúc chạy.
- **Topic:** kênh truyền dữ liệu theo mô hình publish/subscribe; mỗi topic có một kiểu message. Các node khác (hiển thị,
  SLAM, điều khiển) chỉ cần subscribe để dùng dữ liệu, không phụ thuộc vào node phát.
- **Message chuẩn:** `sensor_msgs/Image` (ảnh; mã hoá `32FC1` cho độ sâu số thực đơn vị mét theo quy ước REP 118,
  `bgr8` cho ảnh màu), `sensor_msgs/CameraInfo` (ma trận K), `sensor_msgs/PointCloud2` (point cloud với các trường
  x, y, z, rgb), `nav_msgs/Path` (quỹ đạo), `visualization_msgs/MarkerArray` (đối tượng hiển thị).
- **TF2:** hệ thống quản lý cây khung toạ độ theo thời gian. Mỗi phép biến đổi (ví dụ `world → thermal_optical`) được
  phát kèm dấu thời gian; mọi dữ liệu gắn khung toạ độ đều có thể biểu diễn trong khung bất kỳ.
- **Launch:** file Python khởi động nhiều node cùng tham số.
- **RViz2:** công cụ hiển thị 3D: ảnh, point cloud, quỹ đạo, khung toạ độ, đặt chúng vào đúng vị trí theo TF.

---

## 2.10. Tổng kết chương

Chương này đã trình bày: kiến trúc encoder–decoder với EfficientNet-B0 và kết nối tắt cho ước lượng độ sâu; mạng hồi
quy ConvGRU và mạng nơ-ron LTC để khai thác chuỗi ảnh; khối T-RefNet tiền xử lý ảnh nhiệt; hàm mất mát và chỉ số đánh
giá độ sâu; mô hình camera lỗ kim, phép chiếu ngược và biến đổi SE(3); thuật toán ICP point-to-point, point-to-plane,
hàm robust Tukey, keyframe và bản đồ cục bộ; chỉ số ATE, RPE, độ trôi; và các khái niệm ROS 2. Chương 3 sẽ dùng các
thành phần này để xây dựng hệ thống.

---

## Tài liệu tham khảo của chương

[1] D. Eigen, C. Puhrsch, R. Fergus, "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network," *NeurIPS*, 2014.
[2] S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift," *ICML*, 2015.
[3] P. Ramachandran, B. Zoph, Q. V. Le, "Searching for Activation Functions," *arXiv:1710.05941*, 2017.
[4] M. Tan, Q. V. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," *ICML*, 2019.
[5] M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks," *CVPR*, 2018.
[6] J. Hu, L. Shen, G. Sun, "Squeeze-and-Excitation Networks," *CVPR*, 2018.
[7] O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," *MICCAI*, 2015.
[8] N. Mayer et al., "A Large Dataset to Train Convolutional Networks for Disparity, Optical Flow, and Scene Flow Estimation," *CVPR*, 2016.
[9] C. Godard, O. Mac Aodha, M. Firman, G. Brostow, "Digging Into Self-Supervised Monocular Depth Estimation," *ICCV*, 2019.
[10] K. Cho et al., "Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation," *EMNLP*, 2014.
[11] N. Ballas, L. Yao, C. Pal, A. Courville, "Delving Deeper into Convolutional Networks for Learning Video Representations," *ICLR*, 2016.
[12] W. Maass, T. Natschläger, H. Markram, "Real-Time Computing Without Stable States: A New Framework for Neural Computation Based on Perturbations," *Neural Computation*, 2002.
[13] R. Hasani, M. Lechner, A. Amini, D. Rus, R. Grosu, "Liquid Time-constant Networks," *AAAI*, 2021.
[14] Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image Quality Assessment: From Error Visibility to Structural Similarity," *IEEE TIP*, 2004.
[15] D. P. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015.
[16] R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
[17] R. Y. Tsai, R. K. Lenz, "A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration," *IEEE Trans. Robotics and Automation*, 1989.
[18] P. J. Besl, N. D. McKay, "A Method for Registration of 3-D Shapes," *IEEE TPAMI*, 1992.
[19] K. S. Arun, T. S. Huang, S. D. Blostein, "Least-Squares Fitting of Two 3-D Point Sets," *IEEE TPAMI*, 1987.
[20] Y. Chen, G. Medioni, "Object Modelling by Registration of Multiple Range Images," *Image and Vision Computing*, 1992.
[21] S. Rusinkiewicz, M. Levoy, "Efficient Variants of the ICP Algorithm," *3DIM*, 2001.
[22] J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems," *IROS*, 2012.
[23] S. Umeyama, "Least-Squares Estimation of Transformation Parameters Between Two Point Patterns," *IEEE TPAMI*, 1991.
[24] S. Macenski, T. Foote, B. Gerkey, C. Lalancette, W. Woodall, "Robot Operating System 2: Design, Architecture, and Uses in the Wild," *Science Robotics*, 2022.
