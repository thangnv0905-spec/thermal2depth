# Mã giả thuật toán visual odometry (mục 3.5)

> ⚠️ **Bản nháp cũ.** Phần mô phỏng ở đây viết theo cách phát lại dataset của tác giả, hướng này đã bỏ. Hiện nay đồ án mô phỏng trong
> **phòng tự tạo với camera nhiệt ảo**: xem [`README.md`](../README.md) và [`sim_room/README.md`](../sim_room/README.md).

Viết theo đúng code `ros2_ws/src/thermal_depth_sim/thermal_depth_sim/odometry.py` (`DepthOdometry`) và vòng lặp
trong `sim_node.py`, tham số mặc định. Đi kèm lưu đồ `docs/figures/luu_do_odometry.png`.

Phần cuối có bản LaTeX (`algorithm` + `algpseudocode`) để dán thẳng nếu báo cáo viết bằng LaTeX.
Nếu viết bằng Word, chép các khối bên dưới vào một khung (font Consolas/Courier, cỡ 10–11).

## Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| $I_t$, $D_t$ | ảnh nhiệt thô và ảnh độ sâu dự đoán ở frame $t$ |
| $K$ | ma trận nội tại camera |
| $T_t \in SE(3)$ | pose camera → thế giới ở frame $t$ |
| $V$ | vận tốc: chuyển động tương đối mỗi frame của lần chấp nhận gần nhất |
| $\mathcal{M}$ | bản đồ cục bộ = hợp các point cloud của $N_{kf}$ keyframe gần nhất (toạ độ thế giới) |
| $T_{kf}$ | pose của keyframe cuối |
| $k$ | số frame kể từ lần chấp nhận gần nhất (`since_ok`) |
| $f$ | số lần thất bại liên tiếp (`fail_run`) |
| $\phi$ | fitness của ICP = tỉ lệ điểm tìm được cặp tương ứng |

## Thuật toán 1 — Vòng lặp chính của node (mỗi frame)

```
Thuật toán 1: Ước lượng quỹ đạo từ chuỗi ảnh nhiệt
Vào : chuỗi ảnh nhiệt I_1..I_n, K, pose VICON T*_t, tập frame sau khoảng mất dữ liệu G
Ra  : quỹ đạo ước lượng T_1..T_n

 1: KHỞITẠO(T*_first)                    ▷ bắt đầu tại pose VICON hợp lệ đầu tiên
 2: I_prev ← ∅
 3: for t = 1 .. n do
 4:     D_t ← MẠNGĐỘSÂU(I_t)              ▷ T-RefNet + EfficientNet-B0 + RC + decoder (có cache)
 5:     if re-anchor bật và t ∈ G then
 6:         KHỞITẠO(T*_t);  I_prev ← ∅    ▷ đặt lại quỹ đạo theo VICON, bắt đầu đoạn mới
 7:     end if
 8:     lặp ← (I_t giống hệt I_prev)       ▷ camera ghi trùng frame
 9:     I_prev ← I_t
10:     T_t ← BƯỚCODOMETRY(D_t, lặp)       ▷ Thuật toán 2
11:     publish T_t lên /odom/path và TF; ghi metrics.csv
12: end for
```

## Thuật toán 2 — Một bước odometry

```
Thuật toán 2: BƯỚCODOMETRY(D_t, lặp)
Tham số: φ_min = 0,3;  Δt_max = 0,15 m;  Δθ_max = 10°;  f_max = 3;
         d_kf = 0,4 m;  θ_kf = 5°;  N_kf = 3

 1: if lặp và M ≠ ∅ then                         ▷ frame lặp không mang chuyển động mới
 2:     k ← k + 1;  return T                     ▷ giữ nguyên pose
 3: end if
 4: P ← TẠOPOINTCLOUD(D_t)                       ▷ Thuật toán 3
 5: if M = ∅ then                                ▷ frame đầu (hoặc ngay sau re-anchor)
 6:     THÊMKEYFRAME(P, T);  return T
 7: end if
 8: 𝒢 ← { T,  T · V^k }                          ▷ dự đoán: đứng yên / vận tốc không đổi
 9: (T̂, φ) ← ĐĂNGKÝ(P, M, 𝒢)                     ▷ Thuật toán 3
10: Δ ← T⁻¹ · T̂;   κ ← min(k, 3)
11: hợp lệ ← φ ≥ φ_min  và  ‖t(Δ)‖ ≤ κ·Δt_max  và  góc(Δ) ≤ κ·Δθ_max
12: if not hợp lệ then                            ▷ ICP lệch hoặc bước nhảy phi lý
13:     f ← f + 1;  k ← k + 1
14:     if f ≥ f_max then                         ▷ mất bám
15:         xoá M;  THÊMKEYFRAME(P, T)            ▷ dựng lại bản đồ từ frame này, tại pose đang giữ
16:         V ← I;  f ← 0;  k ← 1
17:     end if
18:     return T                                  ▷ giữ pose cũ
19: end if
20: V ← Δ^(1/k)                                   ▷ chia đều chuyển động cho k frame
21: T ← T̂;  f ← 0;  k ← 1
22: R ← T_kf⁻¹ · T
23: if ‖t(R)‖ > d_kf  hoặc  góc(R) > θ_kf  hoặc  φ < 2·φ_min then
24:     THÊMKEYFRAME(P, T)
25: end if
26: return T
```

## Thuật toán 3 — Các hàm con

```
Thuật toán 3: các hàm con

function TẠOPOINTCLOUD(D)
 1:     X ← { D(u,v)·K⁻¹[u v 1]ᵀ  :  (u,v) lấy mỗi 2 pixel,  0,3 m ≤ D(u,v) ≤ 5 m }
 2:     P_mịn ← voxel(X, 5 cm);   P_thô ← voxel(X, 10 cm)
 3:     ước lượng pháp tuyến cho P_mịn, P_thô, hướng về camera
 4:     return (P_mịn, P_thô)

function ĐĂNGKÝ(P, M, 𝒢)
 5:     for each G ∈ 𝒢 do
 6:         G ← ICP_p2plane(P_thô → M_thô, ngưỡng 0,25 m, 15 vòng, khởi tạo G)
 7:         (T_G, φ_G, rmse_G) ← ICP_p2plane(P_mịn → M_mịn, ngưỡng 8 cm, 30 vòng, khởi tạo G)
 8:     end for                                   ▷ ICP dùng hàm mất mát robust Tukey
 9:     return (T_G, φ_G) có φ lớn nhất (bằng nhau thì rmse nhỏ hơn)

function THÊMKEYFRAME(P, T)
10:     thêm T·P vào hàng đợi keyframe (giữ N_kf = 3 cái gần nhất)
11:     M ← voxel(hợp các keyframe trong hàng đợi, 5 cm / 10 cm)
12:     T_kf ← T
```

## Giải thích ngắn cho từng khối (dùng làm lời văn)

- **Frame lặp (dòng 2.1–2.3).** Bộ dữ liệu có nhiều ảnh nhiệt ghi trùng liên tiếp. Đưa chúng vào ICP sẽ cho
  "đứng yên" rồi frame sau phải bù một bước lớn. Vì vậy pose được giữ và đếm $k$. Ở frame thật kế tiếp, cả dự đoán
  ban đầu ($V^k$) lẫn ngưỡng bước nhảy ($\kappa$) đều được nới theo $k$. $\kappa$ chặn ở 3 để không nới quá mức.
- **Bản đồ cục bộ thay vì frame-to-frame.** Đăng ký với hợp 3 keyframe gần nhất giúp sai số không cộng dồn qua
  từng frame và bề mặt dày hơn, nên ICP ổn định hơn.
- **ICP thô → mịn với 2 dự đoán.** Bước thô (ngưỡng 0,25 m) kéo nghiệm về gần, bước mịn (8 cm) tinh chỉnh.
  Thử cả "đứng yên" lẫn "vận tốc không đổi" để không phụ thuộc vào một giả định chuyển động.
  Hàm Tukey giảm ảnh hưởng của điểm sai do depth dự đoán nhiễu.
- **Kiểm tra hợp lệ (dòng 2.10–2.11).** Camera cầm tay chỉ đi khoảng 0,5–2 cm mỗi frame (trung vị VICON).
  Bước lớn hơn 15 cm hoặc quay hơn 10° trong một frame gần như chắc chắn là ICP rơi vào cực tiểu sai.
- **Mất bám (dòng 2.14–2.16).** Sau 3 lần thất bại liên tiếp, bản đồ cũ không còn khớp với cảnh hiện tại.
  Bản đồ được dựng lại tại pose đang giữ, nên quỹ đạo vẫn liên tục, chỉ bị trễ một đoạn.
- **Keyframe (dòng 2.22–2.24).** Thêm keyframe khi đi xa 0,4 m, quay 5°, hoặc khi fitness thấp
  ($\phi < 0{,}6$: phần chồng lấn với bản đồ đang giảm).
- **Re-anchor (Thuật toán 1, dòng 5–7).** Đây là cơ chế của mô phỏng, không phải của thuật toán odometry.
  Khi bản ghi bị đứt (mất frame hoặc VICON mất dấu), odometry không thể nối qua khoảng trống. Quỹ đạo được đặt lại
  theo VICON, và việc chấm điểm tính theo từng đoạn.

## Bản LaTeX

Cần `\usepackage{algorithm}` và `\usepackage{algpseudocode}`; với tiếng Việt thêm `\floatname{algorithm}{Thuật toán}`.

```latex
\begin{algorithm}[t]
\caption{Một bước visual odometry từ ảnh độ sâu dự đoán}
\label{alg:odometry}
\begin{algorithmic}[1]
\Require $D_t$, cờ \textit{lặp}; trạng thái $T, V, k, f, \mathcal{M}, T_{kf}$
\Ensure pose $T_t$
\If{\textit{lặp} \textbf{and} $\mathcal{M} \neq \emptyset$}
    \State $k \gets k+1$; \Return $T$ \Comment{frame lặp: giữ pose}
\EndIf
\State $P \gets \Call{PointCloud}{D_t}$ \Comment{stride 2, 0,3--5\,m, voxel 5/10\,cm}
\If{$\mathcal{M} = \emptyset$}
    \State \Call{AddKeyframe}{$P, T$}; \Return $T$
\EndIf
\State $(\hat T, \phi) \gets \Call{Register}{P, \mathcal{M}, \{T,\; T V^{k}\}}$ \Comment{ICP point-to-plane thô$\to$mịn, Tukey}
\State $\Delta \gets T^{-1}\hat T$; \quad $\kappa \gets \min(k, 3)$
\If{$\phi < 0{,}3$ \textbf{or} $\|\mathbf t(\Delta)\| > 0{,}15\kappa$ \textbf{or} $\angle(\Delta) > 10^\circ\kappa$}
    \State $f \gets f+1$; \quad $k \gets k+1$
    \If{$f \geq 3$} \Comment{mất bám}
        \State $\mathcal{M} \gets \emptyset$; \Call{AddKeyframe}{$P, T$}; \quad $V \gets I$; $f \gets 0$; $k \gets 1$
    \EndIf
    \State \Return $T$
\EndIf
\State $V \gets \Delta^{1/k}$; \quad $T \gets \hat T$; \quad $f \gets 0$; $k \gets 1$
\State $R \gets T_{kf}^{-1} T$
\If{$\|\mathbf t(R)\| > 0{,}4$ \textbf{or} $\angle(R) > 5^\circ$ \textbf{or} $\phi < 0{,}6$}
    \State \Call{AddKeyframe}{$P, T$} \Comment{bản đồ cục bộ = 3 keyframe gần nhất}
\EndIf
\State \Return $T$
\end{algorithmic}
\end{algorithm}
```
