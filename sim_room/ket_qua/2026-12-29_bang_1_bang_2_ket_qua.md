# Kết quả so sánh 8 mô hình (29/12/2026, bản cuối)

## Bảng 1. Dataset của tác giả (test.txt, trung bình theo frame)

| Mô hình | Khối hồi quy | T-RefNet | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ | AbsRel trong bài báo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZoeDepth | không | không | 0.305 | 1.742 | 0.379 | 0.675 | 0.857 | 0.243 |
| DepthAnything-V2 | không | không | 0.318 | 1.311 | 0.554 | 0.802 | 0.889 | 0.267 |
| Eff-B0 noRB | KHÔNG | có | 0.116 | 0.613 | 0.872 | 0.943 | 0.969 | không có |
| Eff-B0+GRU noTRN | GRU | KHÔNG | **0.109** | **0.596** | **0.879** | **0.948** | 0.971 | không có |
| ResNet8+GRU | GRU | có | 0.211 | 1.002 | 0.725 | 0.875 | 0.936 | 0.109 |
| MobileNet+GRU | GRU | có | 0.126 | 0.666 | 0.856 | 0.938 | 0.968 | 0.085 |
| Eff-B0+GRU | GRU | có | 0.122 | 0.637 | 0.861 | 0.939 | 0.966 | 0.079 |
| Eff-B0+RC (mạng của đồ án, tự dạy lại) | RC | có | 0.116 | 0.605 | 0.874 | 0.946 | **0.972** | 0.076 |
| Eff-B0+RC, trọng số của tác giả † | RC | có | 0.080 | 0.421 | 0.920 | 0.958 | 0.977 | 0.076 |

Ghi chú: 6 mạng ở giữa được dạy 24000 bước (ảnh thật + mô phỏng), rồi thêm 40000 bước trên 16 chuỗi thật của tác giả (train.txt ghi 17, nhưng zoom_bright_slow_rotation không có trong bản dataset trên máy).
zoom_semi_bright có trong cả tập dạy và tập test của tác giả, chiếm 69% số frame test, nên điểm đẹp hơn khả năng trên cảnh mới.
Bỏ chuỗi này thì AbsRel của: Eff-B0+GRU noTRN 0.205, Eff-B0+RC 0.219, Eff-B0 noRB 0.225, MobileNet+GRU 0.238, Eff-B0+GRU 0.238, ResNet8+GRU 0.372.
† Không xếp hạng vì không dạy cùng điều kiện.

## Bảng 2. 8 phòng mô phỏng (không phòng nào dùng để dạy)

| Mô hình | Khối hồi quy | T-RefNet | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ |
|---|---|---|---|---|---|---|---|
| ZoeDepth | không | không | 0.188 | 0.931 | 0.650 | 0.929 | 0.982 |
| DepthAnything-V2 | không | không | 0.162 | **0.643** | **0.763** | 0.955 | **0.993** |
| Eff-B0 noRB | KHÔNG | có | 0.191 | 0.889 | 0.591 | 0.910 | 0.982 |
| Eff-B0+GRU noTRN | GRU | KHÔNG | 0.160 | 0.799 | 0.698 | **0.959** | 0.991 |
| ResNet8+GRU | GRU | có | 0.312 | 1.493 | 0.403 | 0.737 | 0.891 |
| MobileNet+GRU | GRU | có | 0.163 | 0.907 | 0.722 | 0.929 | 0.978 |
| Eff-B0+GRU | GRU | có | 0.189 | 0.894 | 0.641 | 0.889 | 0.964 |
| Eff-B0+RC (mạng của đồ án, tự dạy lại) | RC | có | **0.158** | 0.792 | 0.724 | 0.944 | 0.989 |
| Eff-B0+RC, bản dùng cho mô phỏng 5 phòng † | RC | có | 0.124 | 0.642 | 0.827 | 0.970 | 0.993 |

Ghi chú: điểm của 6 mạng sau 24000 bước (ảnh thật + mô phỏng), trước 40000 bước thêm của Bảng 1.
† Bắt đầu từ trọng số của tác giả rồi học thêm phòng mô phỏng, không xếp hạng.

## Độ nặng và tốc độ (Quadro M1200, máy rảnh, trung vị 3 lượt)

| Mô hình | Tham số (triệu) | Riêng khối hồi quy (triệu) | ms/ảnh |
|---|---|---|---|
| ZoeDepth | 343.8 | - | 1322 |
| DepthAnything-V2 | 24.8 | - | 180 |
| Eff-B0 noRB | 4.42 | - | 24 |
| Eff-B0+GRU noTRN | 5.39 | 0.97 | 56 |
| ResNet8+GRU | 1.75 | 0.89 | 72 |
| MobileNet+GRU | 3.00 | 1.03 | 78 |
| Eff-B0+GRU | 5.39 | 0.97 | 113 |
| Eff-B0+RC | 4.56 | 0.14 | 129 |

Mạng có khối hồi quy tính lại cả 5 ảnh cho mỗi lần đoán; noRB chỉ tính 1 ảnh.

## Nhận xét và lý do chọn Eff-B0+RC

**Đề xuất:** vẫn dùng Eff-B0+RC cho hệ thống. Mạng đứng thứ 2 về AbsRel trên dữ liệu thật và thứ nhất trên mô phỏng. Đối thủ sát nhất là Eff-B0+GRU noTRN: mạng này tốt hơn trên dữ liệu thật và chạy nhanh hơn, nên không thể nói Eff-B0+RC hơn mọi mạng.

### So sánh trực tiếp với từng mô hình

Mỗi bảng có 5 chỉ số, tổng cộng 10 lần so sánh (tính trên số chưa làm tròn).

| So với | Bảng 1 (dữ liệu thật) | Bảng 2 (mô phỏng) | Tổng số chỉ số Eff-B0+RC tốt hơn |
|---|---|---|---|
| ZoeDepth | 5/5 | 5/5 | 10/10 |
| ResNet8+GRU | 5/5 | 5/5 | 10/10 |
| MobileNet+GRU | 5/5 | 5/5 | 10/10 |
| Eff-B0+GRU | 5/5 | 5/5 | 10/10 |
| Eff-B0 noRB | 5/5 (chênh rất ít) | 5/5 | 10/10 |
| DepthAnything-V2 | 5/5 | 1/5 | 6/10 |
| Eff-B0+GRU noTRN | 1/5 | 3/5 | 4/10 |

### Lý do nên dùng Eff-B0+RC

1. **Kết quả đồng đều trên cả hai bộ dữ liệu.** AbsRel đứng thứ 2 trên 8 ở Bảng 1 (0.116) và thứ nhất ở Bảng 2 (0.158).
2. **Khối RC hiệu quả hơn GRU.** Khi cùng encoder và cùng có T-RefNet, RC tốt hơn GRU ở cả 10 chỉ số. AbsRel giảm khoảng 5% trên dữ liệu thật và 16% trên mô phỏng, trong khi khối RC chỉ có 0.14 triệu tham số, so với 0.97 triệu của GRU.
3. **Thông tin từ nhiều ảnh có ích trong phòng mô phỏng.** So với bản không có khối hồi quy, AbsRel giảm khoảng 18% ở Bảng 2 (0.158 so với 0.191). Ở Bảng 1 hai mạng gần như bằng nhau (cùng 0.116).
4. **Nhỏ gọn so với mô hình lớn.** Mạng có 4.56 triệu tham số, ít hơn DepthAnything-V2 khoảng 5 lần và ZoeDepth khoảng 75 lần. Trên ảnh nhiệt thật, AbsRel thấp hơn hơn 60% so với cả hai. Hai mô hình này được dùng nguyên bản, không huấn luyện trên ảnh nhiệt.
5. **Có trọng số gốc của tác giả và đã chạy trong toàn hệ thống.** Bản tinh chỉnh từ trọng số đó được dùng để tính quỹ đạo ở 5 phòng mô phỏng, sai số trung bình 0.201 m. Các mạng khác chưa được chạy ở bước này, nên con số này chứng tỏ mạng dùng được, không phải là so sánh giữa các mạng.

### Khi nào nên chọn mạng khác

| Nhu cầu | Lựa chọn hợp lý hơn | Lý do |
|---|---|---|
| Cần tốc độ cao nhất | Eff-B0 noRB | 24 ms/ảnh, so với 129 ms của Eff-B0+RC |
| Ưu tiên dữ liệu thật, hoặc cân bằng tốc độ và độ chính xác | Eff-B0+GRU noTRN | 56 ms/ảnh, AbsRel 0.109 ở Bảng 1 và 0.160 ở Bảng 2 |

### Giới hạn của kết quả

- Mỗi mạng được huấn luyện một lần. Chênh lệch nhỏ, như 0.158 so với 0.160, chưa đủ để khẳng định hơn kém.
- Eff-B0+RC chạy chậm nhất trong 6 mạng tự huấn luyện, khoảng 8 ảnh/giây trên Quadro M1200.
- Lợi ích của T-RefNet chưa được chứng minh: với GRU, bản không có T-RefNet cho AbsRel tốt hơn ở cả hai bảng. Chưa thử bản RC không có T-RefNet.
- Kết quả tự huấn luyện (0.116) chưa đạt mức của bài báo (0.076). Học thêm từ 24000 lên 40000 bước chỉ giảm AbsRel khoảng 5% (0.122 xuống 0.116). Trọng số gốc của tác giả với cùng kiến trúc đạt 0.080 khi chấm lại.

### Kết luận

Eff-B0+RC là lựa chọn phù hợp khi cần một mạng nhỏ, ước lượng độ sâu ổn định cả trên dữ liệu thật và trong môi trường mô phỏng. Bằng chứng rõ nhất là so sánh trực tiếp với Eff-B0+GRU: thay GRU bằng RC cho kết quả tốt hơn ở mọi chỉ số, với khối hồi quy nhẹ hơn khoảng 7 lần.
