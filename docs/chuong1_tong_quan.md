# CHƯƠNG 1. TỔNG QUAN

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

Chương này tổng quan các vấn đề liên quan tới đồ án: đặc điểm của camera nhiệt và những khó khăn khi dùng ảnh nhiệt
cho thị giác máy (1.1); bài toán ước lượng độ sâu đơn ảnh nói chung (1.2) và trên ảnh nhiệt nói riêng (1.3); các hướng
định vị thị giác với camera nhiệt (1.4). Cuối chương (1.5) xác định khoảng trống mà đồ án hướng tới.

> Ghi chú cho người viết: các mục đánh dấu **[CẦN KIỂM TRA]** là thông tin về công trình cụ thể mà người viết cần đối
> chiếu với bài báo gốc (Şahin et al., arXiv 2603.14998, phần Related Work và Fig. 2, Fig. 3a) trước khi nộp. Danh mục
> tài liệu tham khảo ở cuối chương đánh số riêng [1]–[24].

---

## 1.1. Camera nhiệt

### 1.1.1. Nguyên lý

Mọi vật có nhiệt độ trên độ không tuyệt đối đều phát bức xạ điện từ. Theo định luật Stefan–Boltzmann, công suất bức xạ
trên một đơn vị diện tích là $M = \varepsilon\,\sigma\,T^4$, với $T$ là nhiệt độ tuyệt đối, $\sigma$ là hằng số
Stefan–Boltzmann và $\varepsilon\in[0,1]$ là **độ phát xạ** của bề mặt. Ở nhiệt độ môi trường (khoảng 300 K), theo định
luật dịch chuyển Wien, bức xạ đạt cực đại quanh bước sóng 10 µm – thuộc dải **hồng ngoại sóng dài** (LWIR, 8–14 µm).
Đây cũng là "cửa sổ khí quyển" mà bức xạ ít bị không khí hấp thụ.

Camera nhiệt LWIR dân dụng dùng cảm biến **vi nhiệt kế** (microbolometer) không cần làm lạnh: mỗi pixel là một màng
vật liệu có điện trở thay đổi theo nhiệt độ khi hấp thụ bức xạ. Nhờ không cần hệ làm lạnh, cảm biến nhỏ, nhẹ, tiêu thụ
ít năng lượng (ví dụ dòng FLIR Boson, Lepton), phù hợp lắp trên UAV và robot nhỏ.

Khác với camera RGB đo **ánh sáng phản xạ**, camera nhiệt đo **bức xạ tự phát** của vật. Hệ quả:

- hoạt động trong **bóng tối hoàn toàn**, không phụ thuộc chiếu sáng, không bị loá;
- nhìn xuyên **khói, bụi** tốt hơn ánh sáng nhìn thấy (bước sóng dài hơn kích thước hạt);
- phân biệt rõ vật nóng (người, động vật, thiết bị) với nền.

Vì vậy camera nhiệt là cảm biến quan trọng cho robot và UAV trong cứu hộ, chữa cháy, kiểm tra hầm mỏ, giám sát ban đêm –
những môi trường mà camera RGB thất bại.

### 1.1.2. Camera radiometric và non-radiometric

- **Camera radiometric** được hiệu chuẩn để mỗi giá trị pixel tương ứng một nhiệt độ xác định. Giá thành cao, thường
  dùng trong đo lường công nghiệp.
- **Camera non-radiometric** chỉ cho giá trị tương đối, tỉ lệ thuận với bức xạ nhận được nhưng không quy đổi chính xác
  ra nhiệt độ. Giá thành thấp hơn nhiều, phổ biến trên UAV và robot. Đồ án sử dụng dữ liệu từ loại camera này.

Ảnh nhiệt thô thường có độ sâu 14 bit (0–16383). Để hiển thị hoặc đưa vào các thuật toán xử lý ảnh 8 bit, ảnh phải được
nén dải động – bước này ảnh hưởng lớn tới chất lượng ảnh đầu vào (xem 1.1.3). **[CẦN KIỂM TRA: Fig. 3a của bài báo
minh hoạ sự khác nhau giữa hai loại; có thể dùng lại kèm trích dẫn.]**

### 1.1.3. Khó khăn khi dùng ảnh nhiệt cho thị giác máy

1. **Tự điều chỉnh độ lợi (AGC).** Để ảnh 8 bit luôn có tương phản, camera tự co giãn dải nhiệt độ hiển thị theo nội
   dung cảnh. Khi một vật nóng đi vào khung hình, toàn bộ phần còn lại của ảnh tối đi đột ngột: cùng một bề mặt có giá
   trị pixel khác nhau giữa hai frame liền nhau. Điều này phá vỡ giả thiết **độ sáng không đổi** mà phần lớn thuật
   toán so khớp ảnh và học tự giám sát dựa vào.
2. **Hiệu chỉnh không đồng đều (NUC/FFC).** Các pixel vi nhiệt kế trôi đáp ứng theo nhiệt độ của chính cảm biến. Camera
   định kỳ đóng một màn chắn (shutter) để hiệu chỉnh lại; trong khoảng đó ảnh **đứng hình** vài trăm mili-giây và sau
   đó mức xám thay đổi. Với chuỗi video, điều này tạo ra các frame lặp và các bước nhảy độ sáng.
3. **Ít kết cấu, độ tương phản thấp.** Trong nhà, các bề mặt cùng nhiệt độ (tường, sàn, đồ đạc đã cân bằng nhiệt) gần
   như đồng nhất trên ảnh nhiệt. Các bộ phát hiện đặc trưng điểm (ORB, SIFT) tìm được ít điểm và kém ổn định.
4. **Độ phân giải thấp và nhiễu.** Cảm biến dân dụng thường 160×120 tới 640×512, nhiễu cao hơn cảm biến ảnh màu; ảnh
   mờ khi chuyển động nhanh do quán tính nhiệt của vi nhiệt kế.
5. **Phản xạ nhiệt.** Kính, kim loại bóng phản xạ bức xạ hồng ngoại như gương, tạo ra "vật ảo".
6. **Thiếu dữ liệu.** Bộ dữ liệu ảnh nhiệt có nhãn độ sâu ít hơn nhiều so với ảnh màu, nên khó huấn luyện mạng lớn.

---

## 1.2. Ước lượng độ sâu đơn ảnh

Ước lượng độ sâu từ một camera (đơn ảnh) hấp dẫn vì phần cứng đơn giản, nhẹ, rẻ hơn camera stereo hay LiDAR. Bài toán
không xác định duy nhất về hình học, nên các phương pháp hiện đại đều dựa vào học sâu.

### 1.2.1. Học có giám sát

Mạng được huấn luyện với cặp (ảnh, độ sâu thật) đo bằng LiDAR, camera độ sâu hoặc stereo. Eigen et al. [1] lần đầu dùng
mạng tích chập nhiều tỉ lệ và đề xuất hàm mất mát log bất biến tỉ lệ. Các công trình sau cải thiện kiến trúc: dùng
encoder mạnh hơn và kết nối tắt kiểu U-Net, chia khoảng độ sâu thích nghi (AdaBins [2]), dùng Transformer (DPT [3]).
Ưu điểm: cho độ sâu **mét** chính xác trên miền dữ liệu đã huấn luyện. Nhược điểm: cần dữ liệu có nhãn, và khái quát
kém khi sang camera hoặc môi trường khác.

### 1.2.2. Học tự giám sát

Không cần độ sâu thật: mạng độ sâu và mạng ước lượng chuyển động camera được huấn luyện cùng nhau, bằng cách dùng độ sâu
và chuyển động dự đoán để **tái tạo một frame từ frame lân cận** rồi phạt sai khác ảnh (photometric loss) [4], [5].
SC-SfMLearner [6] thêm ràng buộc nhất quán hình học giữa các frame để độ sâu ổn định về tỉ lệ. Hạn chế: độ sâu chỉ đúng
**đến một hệ số tỉ lệ** (với camera đơn), và hàm mất mát dựa vào giả thiết độ sáng không đổi – giả thiết mà ảnh nhiệt
có AGC vi phạm (1.1.3).

### 1.2.3. Mô hình nền tảng

Gần đây xuất hiện các mô hình lớn huấn luyện trên hàng triệu ảnh màu từ nhiều nguồn, khái quát tốt cho cảnh bất kỳ:
MiDaS [7] và DPT [3] (độ sâu tương đối), **ZoeDepth** [8] (kết hợp độ sâu tương đối với đầu dự đoán độ sâu mét, có bản
cho trong nhà và ngoài trời), **Depth Anything V2** [9] (huấn luyện với nhãn tổng hợp và dữ liệu không nhãn quy mô lớn,
có các bản dự đoán độ sâu mét). Các mô hình này là chuẩn so sánh mạnh trên ảnh màu, nhưng có hàng chục tới hàng trăm
triệu tham số, và – như Chương 4 cho thấy – không chuyển tốt sang ảnh nhiệt.

---

## 1.3. Ước lượng độ sâu từ ảnh nhiệt

### 1.3.1. Các hướng tiếp cận

**Tự giám sát trên ảnh nhiệt.** Nhóm của Shin et al. đề xuất học tự giám sát độ sâu và chuyển động từ video nhiệt, xử
lý vấn đề AGC bằng cách tính hàm mất mát trên ảnh nhiệt 14 bit thô và dùng ràng buộc giữa ảnh nhiệt và ảnh màu khi huấn
luyện [10], [11]. Họ cũng công bố các bộ dữ liệu đa phổ như VIVID++ [12] và MS² [13] có ảnh nhiệt, ảnh màu, LiDAR và
pose. **[CẦN KIỂM TRA: tên chính xác và năm các bài của Shin et al. mà bài báo gốc so sánh – Bảng I/II của bài báo.]**

**Hợp nhất đa phổ.** Một số công trình kết hợp ảnh nhiệt với ảnh màu hoặc LiDAR để ước lượng độ sâu bền vững trong mọi
điều kiện chiếu sáng. Hướng này cần nhiều cảm biến đồng bộ và hiệu chuẩn chéo. **[CẦN KIỂM TRA: MSDFNet và công trình
của Ye et al. được bài báo gốc nhắc tới – lấy đúng tên, nguồn, ý chính từ phần Related Work.]**

**Học có giám sát với độ sâu thật.** Huấn luyện trực tiếp từ ảnh nhiệt sang độ sâu đo bằng cảm biến độ sâu đã căn chỉnh
sang góc nhìn camera nhiệt. Cho độ sâu mét, nhưng phụ thuộc vào dữ liệu có nhãn của đúng loại camera và môi trường.

### 1.3.2. Bài báo gốc của đồ án

Đồ án dựa trên công trình của Şahin et al. [14], thuộc hướng có giám sát, tập trung vào camera nhiệt **non-radiometric**
giá rẻ trong nhà, với ba ý tưởng chính:

1. **T-RefNet** – một mạng tích chập nhỏ đặt trước encoder để "làm sạch" và chuẩn hoá ảnh nhiệt, thay cho các phép
   chuẩn hoá cố định;
2. **khối hồi quy** ở đáy mạng để khai thác chuỗi frame liên tiếp, giảm dao động độ sâu giữa các frame; tác giả so sánh
   ConvGRU với khối **reservoir computing / Liquid** (LTC) gọn nhẹ hơn;
3. encoder nhẹ (EfficientNet-B0) để chạy được trên phần cứng nhỏ.

Bài báo công bố bộ dữ liệu trong nhà có ảnh nhiệt, độ sâu căn theo ảnh nhiệt và quỹ đạo VICON, báo cáo độ chính xác độ
sâu (Bảng II: AbsRel 0,076 với cấu hình EfficientNet-B0 + RC) và thử nghiệm định vị bằng ORB-SLAM3 ở chế độ RGB-D với
ảnh nhiệt và độ sâu dự đoán.

---

## 1.4. Định vị thị giác với camera nhiệt

### 1.4.1. SLAM và odometry thị giác

**Visual odometry** ước lượng chuyển động camera giữa các frame liên tiếp; **SLAM** (định vị và xây dựng bản đồ đồng thời)
bổ sung bản đồ và đóng vòng để triệt tiêu trôi tích luỹ. Hai nhóm phương pháp chính:

- **dựa trên đặc trưng** (feature-based): phát hiện và so khớp điểm đặc trưng giữa các ảnh, tiêu biểu là
  **ORB-SLAM3** [15] hỗ trợ camera đơn, stereo, RGB-D và quán tính;
- **trực tiếp** (direct): tối ưu trực tiếp sai khác cường độ ảnh, như DSO [16].

Cả hai nhóm đều dựa vào ảnh có kết cấu và độ sáng ổn định – hai điều ảnh nhiệt không bảo đảm.

### 1.4.2. Odometry với ảnh nhiệt

Các công trình định vị bằng camera nhiệt thường xử lý ba vấn đề:

- **AGC:** dùng ảnh 14 bit thô thay vì ảnh 8 bit đã co giãn, hoặc tự quản lý việc nén dải động để giữ nhất quán giữa
  các frame [17];
- **NUC/FFC:** phát hiện khoảng đứng hình khi hiệu chỉnh và bỏ qua, hoặc dựa vào cảm biến quán tính (IMU) để bắc cầu;
- **ít đặc trưng:** kết hợp với IMU (thermal-inertial odometry) [17], [18], hoặc dùng đặc trưng học sâu thay cho đặc
  trưng thủ công.

**[CẦN KIỂM TRA: Fig. 2 của bài báo gốc tóm tắt các hướng xử lý NUC/AGC trong odometry nhiệt – có thể tóm tắt lại bằng
bảng hoặc dẫn lại hình kèm trích dẫn.]**

### 1.4.3. Odometry dựa trên độ sâu và point cloud

Khi có ảnh độ sâu (từ camera RGB-D, LiDAR, hoặc – như trong đồ án – từ mạng dự đoán), có thể ước lượng chuyển động
bằng **đăng ký point cloud**. ICP [19] và biến thể point-to-plane [20] là nền tảng; KinectFusion [21] dùng ICP
point-to-plane với mô hình bề mặt tích luỹ để theo dõi camera độ sâu thời gian thực; các thư viện như Open3D [22] cung cấp
sẵn ICP và odometry RGB-D [23]. Ưu điểm của hướng này với ảnh nhiệt: **không cần kết cấu ảnh và không bị ảnh hưởng bởi
AGC**, chỉ cần hình học – vốn là thứ mạng độ sâu cung cấp. Nhược điểm: phụ thuộc hoàn toàn vào chất lượng độ sâu, và
kém trong cảnh nghèo hình học (chỉ thấy một mặt phẳng).

### 1.4.4. Đánh giá

Định vị thường được đánh giá bằng sai số quỹ đạo tuyệt đối (ATE) và tương đối (RPE) so với quỹ đạo thật đo bằng hệ
motion-capture như VICON, theo chuẩn của bộ TUM RGB-D [24].

---

## 1.5. Kết luận chương: khoảng trống đồ án hướng tới

Từ tổng quan trên có thể rút ra:

1. Camera nhiệt non-radiometric giá rẻ có tiềm năng lớn cho robot và UAV trong điều kiện không có ánh sáng, nhưng ảnh của
   nó khó dùng cho các thuật toán thị giác truyền thống (AGC, NUC, ít kết cấu).
2. Ước lượng độ sâu từ ảnh nhiệt bằng học sâu có giám sát (bài báo gốc) cho độ sâu mét với mô hình nhẹ, nhưng kết quả
   **chưa được kiểm chứng độc lập**: giao thức chấm Bảng II không được mô tả rõ, và các mô hình nền tảng ảnh màu chưa được
   chạy lại trong cùng điều kiện.
3. Bài báo đánh giá định vị bằng ORB-SLAM3 – một hệ thống dựa trên đặc trưng ảnh – nên chưa trả lời câu hỏi **bản thân
   độ sâu dự đoán** có đủ tốt về hình học để định vị hay không.
4. Mô hình được công bố dưới dạng mã huấn luyện và đánh giá offline; chưa có hệ thống chạy theo luồng tích hợp với hệ
   sinh thái robot (ROS 2) để quan sát và đánh giá trực quan.

Đồ án lấp các khoảng trống này bằng cách: (i) tái tạo và đánh giá lại mô hình, xác định giao thức chấm và so sánh với hai
mô hình nền tảng trong cùng điều kiện; (ii) xây dựng hệ thống mô phỏng ROS 2 chạy thời gian thực; (iii) xây dựng
visual odometry **chỉ dựa trên hình học** của độ sâu dự đoán và đánh giá với VICON, có cận trên bằng độ sâu thật để tách
riêng sai số của mạng và của thuật toán định vị; (iv) thử tinh chỉnh mạng theo ràng buộc hình học cho odometry.

---

## Tài liệu tham khảo của chương

[1] D. Eigen, C. Puhrsch, R. Fergus, "Depth Map Prediction from a Single Image using a Multi-Scale Deep Network," *NeurIPS*, 2014.
[2] S. F. Bhat, I. Alhashim, P. Wonka, "AdaBins: Depth Estimation Using Adaptive Bins," *CVPR*, 2021.
[3] R. Ranftl, A. Bochkovskiy, V. Koltun, "Vision Transformers for Dense Prediction," *ICCV*, 2021.
[4] T. Zhou, M. Brown, N. Snavely, D. G. Lowe, "Unsupervised Learning of Depth and Ego-Motion from Video," *CVPR*, 2017.
[5] C. Godard, O. Mac Aodha, M. Firman, G. Brostow, "Digging Into Self-Supervised Monocular Depth Estimation," *ICCV*, 2019.
[6] J.-W. Bian et al., "Unsupervised Scale-consistent Depth and Ego-motion Learning from Monocular Video," *NeurIPS*, 2019.
[7] R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer," *IEEE TPAMI*, 2022.
[8] S. F. Bhat, R. Birkl, D. Wofk, P. Wonka, M. Müller, "ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth," *arXiv:2302.12288*, 2023.
[9] L. Yang et al., "Depth Anything V2," *NeurIPS*, 2024.
[10] U. Shin, K. Lee, S. Lee, I. S. Kweon, "Self-supervised Depth and Ego-motion Estimation for Monocular Thermal Video using Multi-spectral Consistency Loss," *IEEE RA-L*, 2021. **[CẦN KIỂM TRA]**
[11] U. Shin, K. Lee, B.-U. Lee, I. S. Kweon, "Maximizing Self-supervision from Thermal Image for Effective Self-supervised Learning of Depth and Ego-motion," *IEEE RA-L*, 2022. **[CẦN KIỂM TRA]**
[12] A. J. Lee et al., "ViViD++: Vision for Visibility Dataset," *IEEE RA-L*, 2022. **[CẦN KIỂM TRA]**
[13] U. Shin, J. Park, I. S. Kweon, "Deep Depth Estimation from Thermal Image," *CVPR*, 2023. **[CẦN KIỂM TRA]**
[14] Şahin et al., arXiv:2603.14998. **[Điền đầy đủ tên tác giả, tiêu đề]**
[15] C. Campos, R. Elvira, J. J. G. Rodríguez, J. M. M. Montiel, J. D. Tardós, "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM," *IEEE T-RO*, 2021.
[16] J. Engel, V. Koltun, D. Cremers, "Direct Sparse Odometry," *IEEE TPAMI*, 2018.
[17] S. Khattak, C. Papachristos, K. Alexis, "Keyframe-based Thermal-Inertial Odometry," *Journal of Field Robotics*, 2020. **[CẦN KIỂM TRA]**
[18] [Bổ sung một công trình thermal-inertial / thermal odometry mà bài báo gốc trích dẫn.]
[19] P. J. Besl, N. D. McKay, "A Method for Registration of 3-D Shapes," *IEEE TPAMI*, 1992.
[20] Y. Chen, G. Medioni, "Object Modelling by Registration of Multiple Range Images," *Image and Vision Computing*, 1992.
[21] R. A. Newcombe et al., "KinectFusion: Real-time Dense Surface Mapping and Tracking," *ISMAR*, 2011.
[22] Q.-Y. Zhou, J. Park, V. Koltun, "Open3D: A Modern Library for 3D Data Processing," *arXiv:1801.09847*, 2018.
[23] F. Steinbrücker, J. Sturm, D. Cremers, "Real-Time Visual Odometry from Dense RGB-D Images," *ICCV Workshops*, 2011.
[24] J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems," *IROS*, 2012.
