"""Teaching figures: how ICP finds the camera motion, and how the green / red paths are built.

    ~/t2d_venv/bin/python docs/figures/make_icp_figs.py
    -> docs/figures/icp_minh_hoa.png, docs/figures/quy_dao_minh_hoa.png

A synthetic 2D room seen from above. The ICP is real (point-to-point, nearest neighbour + SVD) and
runs on the simulated scans; the motion is exaggerated (real steps are 0.5-2 cm per frame) so it is
visible. The odometry in the second figure is simulated (small random error per step) to show drift.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"
rng = np.random.default_rng(3)

GREEN, RED, BLUE, GREY = "#2E8B57", "#C0392B", "#2F6DB3", "#999999"


# ------------------------------------------------------------------ scene and scans
def scene_points():
    pts = []
    for x in np.linspace(-2.2, 2.8, 400):
        pts.append((x, 4.2))                                  # back wall
    for y in np.linspace(-0.6, 4.2, 400):
        pts.append((-2.2, y))                                 # left wall
    for y in np.linspace(2.4, 4.2, 150):
        pts.append((2.8, y))                                  # right wall (part)
    bx, by, s = 0.3, 2.0, 0.7                                 # box
    for t in np.linspace(0, s, 80):
        pts += [(bx + t, by), (bx + t, by + s), (bx, by + t), (bx + s, by + t)]
    for a in np.linspace(0, 2 * np.pi, 120):                  # pillar
        pts.append((1.7 + 0.25 * np.cos(a), 3.0 + 0.25 * np.sin(a)))
    return np.array(pts)


SCENE = scene_points()


def pose(x, y, yaw_deg):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def apply(T, p):
    return p @ T[:2, :2].T + T[:2, 2]


def scan(T, fov=80, max_r=5.0, noise=0.01):
    """Points the camera at pose T sees, in its own frame (x forward, y left). Nearest point per 1 deg."""
    inv = np.linalg.inv(T)
    p = apply(inv, SCENE)
    r = np.hypot(p[:, 0], p[:, 1])
    ang = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    keep = (np.abs(ang) <= fov / 2) & (r < max_r) & (p[:, 0] > 0)
    p, r, ang = p[keep], r[keep], ang[keep]
    out = []
    for b in np.arange(-fov / 2, fov / 2, 0.8):
        m = (ang >= b) & (ang < b + 0.8)
        if m.any():
            out.append(p[m][np.argmin(r[m])])
    out = np.array(out)
    return out + rng.normal(0, noise, out.shape)


def icp(src, dst, T0, iters=25):
    """Point-to-point ICP. src in camera frame, dst in world. Returns list of (T, pairs, mean_dist)."""
    T = T0.copy()
    hist = []
    for _ in range(iters):
        s = apply(T, src)
        d2 = ((s[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(s)), j])
        hist.append((T.copy(), j, dist.mean()))
        ok = dist < np.percentile(dist, 90) + 1e-9
        a, b = s[ok], dst[j[ok]]
        ma, mb = a.mean(0), b.mean(0)
        H = (a - ma).T @ (b - mb)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        dT = np.eye(3)
        dT[:2, :2] = R
        dT[:2, 2] = mb - R @ ma
        T = dT @ T
    s = apply(T, src)
    d2 = ((s[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
    hist.append((T.copy(), d2.argmin(1), np.sqrt(d2.min(1)).mean()))
    return hist


def camera(ax, T, color, label=None, ls="-", alpha=1.0, size=0.32, lpos=(0, -0.42)):
    tip = apply(T, np.array([[0, 0], [size * 1.4, size], [size * 1.4, -size]]))
    ax.add_patch(Polygon(tip, closed=True, fc=color, ec=color, alpha=0.25 * alpha, lw=1.5, ls=ls, zorder=6))
    ax.add_patch(Polygon(tip, closed=True, fill=False, ec=color, alpha=alpha, lw=1.8, ls=ls, zorder=6))
    ax.plot(*T[:2, 2], "o", color=color, ms=6, alpha=alpha, zorder=7)
    if label:
        ax.text(T[0, 2] + lpos[0], T[1, 2] + lpos[1], label, color=color, fontsize=10, fontweight="bold",
                ha="center", va="top", zorder=8)


def room(ax):
    ax.plot(SCENE[:, 0], SCENE[:, 1], ".", color="#dddddd", ms=2, zorder=1)
    ax.set_xlim(-2.6, 3.1)
    ax.set_ylim(-1.0, 4.6)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")


# ------------------------------------------------------------------ figure 1: ICP step by step
TA = pose(0.0, 0.0, 90)                     # camera A: facing +y
TB = pose(0.40, 0.55, 102)                  # camera B: moved forward-right, turned 12 deg left
MAP = apply(TA, scan(TA))                   # map: A's scan placed in the world
NEW = scan(TB)                              # B's scan in B's own frame (all the algorithm has)
hist = icp(NEW, MAP, TA)
T_est = hist[-1][0]


def motion(Ta, Tb):
    d = np.linalg.inv(Ta) @ Tb
    return np.hypot(d[0, 2], d[1, 2]) * 100, np.degrees(np.arctan2(d[1, 0], d[0, 0]))


true_cm, true_deg = motion(TA, TB)
est_cm, est_deg = motion(TA, T_est)

fig, axs = plt.subplots(2, 3, figsize=(18, 12.6))
fig.suptitle("ICP tìm chuyển động của camera như thế nào (nhìn từ trên xuống, minh hoạ 2D)",
             fontsize=16, fontweight="bold", y=0.995)


def caption(ax, text, y=-0.025):
    ax.text(0.0, y, text, transform=ax.transAxes, ha="left", va="top", fontsize=10.2, color="#222")


# ① map
a = axs[0, 0]
room(a)
a.plot(MAP[:, 0], MAP[:, 1], "o", color="black", ms=3.2, zorder=4, label="● bản đồ (frame cũ)")
camera(a, TA, BLUE, "A (đã biết)")
a.set_title("① Frame cũ: camera ở A nhìn thấy các điểm ●", fontsize=12.5, fontweight="bold", loc="left")
caption(a, "Mỗi ● là một pixel có độ sâu → một điểm 3D (ở đây vẽ 2D).\n"
           "Vị trí A đã biết, nên các ● được đặt vào phòng: đó là «bản đồ».\nNền xám nhạt = căn phòng thật.")

# ② what B sees, placed as if the camera had not moved
a = axs[0, 1]
room(a)
a.plot(MAP[:, 0], MAP[:, 1], "o", color="black", ms=3.2, zorder=4)
s0 = apply(TA, NEW)
a.plot(s0[:, 0], s0[:, 1], "o", mfc="none", mec=RED, ms=4.5, mew=1.2, zorder=5)
camera(a, TA, RED, "đặt tạm ở A", ls="--")
camera(a, TB, GREY, "B thật\n(chưa biết)", ls=":", alpha=0.8, lpos=(1.0, 0.2))
a.set_title("② Frame mới: camera đã tới B, thấy các ○", fontsize=12.5, fontweight="bold", loc="left")
caption(a, "Thuật toán CHƯA biết camera đi đâu, nên tạm đặt ○ như thể\ncamera vẫn ở A → ○ bị lệch so với ●.\n"
           "Cùng bức tường nhưng hai đường không trùng nhau.")

# ③ correspondences
a = axs[0, 2]
room(a)
T0, j0, d0 = hist[0]
a.plot(MAP[:, 0], MAP[:, 1], "o", color="black", ms=3.2, zorder=4)
a.plot(s0[:, 0], s0[:, 1], "o", mfc="none", mec=RED, ms=4.5, mew=1.2, zorder=5)
for k in range(0, len(s0), 2):
    a.plot([s0[k, 0], MAP[j0[k], 0]], [s0[k, 1], MAP[j0[k], 1]], "-", color="#E67E22", lw=0.9, zorder=3)
a.set_title("③ Vòng 1: nối mỗi ○ với ● gần nhất", fontsize=12.5, fontweight="bold", loc="left")
caption(a, f"Đường cam = cặp «có lẽ là cùng một chỗ».\nĐộ lệch trung bình lúc này: {d0 * 100:.0f} cm.\n"
           "Tính phép XOAY + DỊCH làm các cặp này gần nhau nhất (SVD).")

# ④ after one iteration
a = axs[1, 0]
room(a)
T1 = hist[1][0]
s1 = apply(T1, NEW)
a.plot(MAP[:, 0], MAP[:, 1], "o", color="black", ms=3.2, zorder=4)
a.plot(s0[:, 0], s0[:, 1], "o", mfc="none", mec="#f2b8b0", ms=4.0, mew=0.8, zorder=4)
a.plot(s1[:, 0], s1[:, 1], "o", mfc="none", mec=RED, ms=4.5, mew=1.2, zorder=5)
camera(a, TA, "#f2b8b0", ls="--")
camera(a, T1, RED, "sau vòng 1", lpos=(0.85, 0.05))
a.add_patch(FancyArrowPatch(TA[:2, 2], T1[:2, 2], arrowstyle="-|>", mutation_scale=14, color=RED, lw=1.6,
                            zorder=7))
a.set_title("④ Dịch + xoay ○ (và camera đi theo)", fontsize=12.5, fontweight="bold", loc="left")
caption(a, f"○ nhạt = trước, ○ đậm = sau vòng 1. Độ lệch còn {hist[1][2] * 100:.0f} cm.\n"
           "Camera «đặt tạm» cũng được dời theo đúng phép đó.\nLặp lại ③ → ④ nhiều lần …")

# ⑤ converged
a = axs[1, 1]
room(a)
sN = apply(T_est, NEW)
a.plot(MAP[:, 0], MAP[:, 1], "o", color="black", ms=3.2, zorder=4)
a.plot(sN[:, 0], sN[:, 1], "o", mfc="none", mec=RED, ms=4.5, mew=1.2, zorder=5)
camera(a, TA, BLUE, "A")
camera(a, T_est, RED, "B tìm được", lpos=(0.95, 0.05))
a.add_patch(FancyArrowPatch(TA[:2, 2], T_est[:2, 2], arrowstyle="-|>", mutation_scale=16, color=RED, lw=2.2,
                            zorder=7))
a.set_title(f"⑤ Sau {len(hist) - 1} vòng: ○ chồng khít lên ●", fontsize=12.5, fontweight="bold", loc="left")
caption(a, f"Tổng phép dời đã dùng = CHUYỂN ĐỘNG CỦA CAMERA từ A tới B:\n"
           f"   tìm được: đi {est_cm:.0f} cm, quay {est_deg:.1f}°\n"
           f"   thật:     đi {true_cm:.0f} cm, quay {true_deg:.1f}°")

# ⑥ convergence curve
a = axs[1, 2]
it = np.arange(len(hist))
a.plot(it, [h[2] * 100 for h in hist], "o-", color=RED, lw=2)
a.set_xlabel("vòng lặp", fontsize=10)
a.set_ylabel("độ lệch trung bình ○ – ● (cm)", fontsize=10)
a.grid(alpha=0.3)
a.set_title("⑥ Độ lệch giảm dần sau mỗi vòng", fontsize=12.5, fontweight="bold", loc="left")
caption(a, "Dừng khi không giảm được nữa (hệ thống dùng tối đa\n15 vòng thô + 30 vòng mịn). Phần còn lại ≈ nhiễu đo.\n"
           "Thực tế mỗi frame camera chỉ đi 0,5–2 cm; hình phóng đại.", y=-0.09)

fig.subplots_adjust(hspace=0.36, wspace=0.08, top=0.94)
fig.savefig(OUT / "icp_minh_hoa.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "icp_minh_hoa.png", f"est {est_cm:.1f}cm {est_deg:.1f}deg, true {true_cm:.1f}cm {true_deg:.1f}deg")

# ------------------------------------------------------------------ figure 2: green and red paths
t = np.linspace(0, 1, 26)
true_xy = np.stack([-1.3 + 3.0 * t + 0.0 * t, 0.3 + 2.4 * np.sin(np.pi * t) * 0.9], 1)
true_yaw = np.degrees(np.arctan2(np.gradient(true_xy[:, 1]), np.gradient(true_xy[:, 0])))
TT = [pose(x, y, h) for (x, y), h in zip(true_xy, true_yaw)]

# odometry: chain of measured steps, each with a small error (biased in rotation -> drift)
est = [TT[0].copy()]
for k in range(1, len(TT)):
    step = np.linalg.inv(TT[k - 1]) @ TT[k]
    err = pose(rng.normal(0, 0.012), rng.normal(0, 0.012), 1.1 + rng.normal(0, 0.4))
    est.append(est[-1] @ step @ err)
est_xy = np.array([T[:2, 2] for T in est])

fig, axs = plt.subplots(1, 3, figsize=(19, 7.4))
fig.suptitle("Đường xanh và đường đỏ trong RViz được tạo ra như thế nào (minh hoạ)", fontsize=16,
             fontweight="bold", y=1.0)


def room2(ax):
    ax.add_patch(Rectangle((-2.4, -0.9), 5.0, 4.6, fill=False, ec="#888", lw=1.5))
    ax.set_xlim(-2.7, 2.9)
    ax.set_ylim(-1.2, 4.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# (a) VICON -> green
a = axs[0]
room2(a)
vic = [(-2.4, -0.9), (2.6, -0.9), (-2.4, 3.7), (2.6, 3.7)]
k = 15
for (vx, vy) in vic:
    a.add_patch(Rectangle((vx - 0.15, vy - 0.12), 0.3, 0.24, fc="#444", ec="#444", zorder=5))
    a.plot([vx, true_xy[k, 0]], [vy, true_xy[k, 1]], "--", color="#7FB3D5", lw=1.1, zorder=2)
a.plot(true_xy[:k + 1, 0], true_xy[:k + 1, 1], "o-", color=GREEN, lw=2.4, ms=4.5, zorder=4)
camera(a, TT[k], GREEN, size=0.22)
a.add_patch(Circle(true_xy[k], 0.07, fc="white", ec="#444", lw=1.2, zorder=9))
a.text(-2.4, 4.0, "■ = camera VICON gắn trên tường", fontsize=9.5, va="bottom")
a.set_title("(a) Đường XANH = vị trí thật, ĐO bằng VICON", fontsize=12.5, fontweight="bold", loc="left",
            color=GREEN, pad=22)
caption(a, "Nhiều camera hồng ngoại (■) quanh phòng cùng nhìn quả cầu\nphản quang (○) gắn trên camera nhiệt → "
           "tính ra vị trí chính xác\n(sai cỡ mm) ở MỖI frame. Nối các điểm đó lại = đường xanh.\n"
           "Có sẵn trong bộ dữ liệu (poses_T.txt) — chỉ để làm ĐÁP ÁN.")

# (b) odometry -> red
a = axs[1]
room2(a)
a.plot(true_xy[:, 0], true_xy[:, 1], "-", color=GREEN, lw=1.5, alpha=0.35, zorder=2)
for i in range(1, 9):
    a.add_patch(FancyArrowPatch(est_xy[i - 1], est_xy[i], arrowstyle="-|>", mutation_scale=11, color=RED, lw=1.8,
                                zorder=5))
    if i <= 4:
        mid = (est_xy[i - 1] + est_xy[i]) / 2
        a.text(mid[0] - 0.22, mid[1] + 0.02, f"Δ{i}", color=RED, fontsize=10, fontweight="bold", ha="right")
a.plot(est_xy[:9, 0], est_xy[:9, 1], "o", color=RED, ms=4.5, zorder=6)
a.plot(*est_xy[0], "o", color=BLUE, ms=9, zorder=7)
a.text(est_xy[0, 0], est_xy[0, 1] - 0.35, "điểm xuất phát\n(lấy từ VICON)", ha="center", va="top", fontsize=9.5,
       color=BLUE)
a.text(0.2, 0.2, "vị trí₁ = xuất phát + Δ1\nvị trí₂ = vị trí₁ + Δ2\nvị trí₃ = vị trí₂ + Δ3\n…",
       fontsize=10.5, color=RED,
       bbox=dict(fc="white", ec=RED, lw=1, boxstyle="round,pad=0.4"))
a.set_title("(b) Đường ĐỎ = tự TÍNH bằng odometry", fontsize=12.5, fontweight="bold", loc="left", color=RED,
            pad=22)
caption(a, "Mỗi frame, ICP cho một bước nhỏ Δ (xem hình icp_minh_hoa).\nCộng dồn các bước từ điểm xuất phát → "
           "vị trí mới → nối lại\n= đường đỏ. Không dùng VICON (trừ điểm xuất phát).")

# (c) both, drift
a = axs[2]
room2(a)
a.plot(true_xy[:, 0], true_xy[:, 1], "o-", color=GREEN, lw=2.4, ms=4, zorder=4, label="xanh: VICON (thật)")
a.plot(est_xy[:, 0], est_xy[:, 1], "o-", color=RED, lw=2.2, ms=4, zorder=5, label="đỏ: odometry (tính)")
for i in range(0, len(t), 3):
    a.plot([true_xy[i, 0], est_xy[i, 0]], [true_xy[i, 1], est_xy[i, 1]], "-", color="#E67E22", lw=1.2, zorder=3)
e_end = np.hypot(*(true_xy[-1] - est_xy[-1]))
a.annotate(f"lệch {e_end:.2f} m\nở cuối", xy=((true_xy[-1] + est_xy[-1]) / 2), xytext=(1.4, 0.0), fontsize=10,
           color="#E67E22", fontweight="bold", arrowprops=dict(arrowstyle="->", color="#E67E22"))
a.legend(loc="upper left", fontsize=9.5, framealpha=0.95)
a.set_title("(c) So hai đường: sai số CỘNG DỒN (drift)", fontsize=12.5, fontweight="bold", loc="left", pad=22)
caption(a, "Hai đường xuất phát chung một điểm. Mỗi Δ sai một chút (vài mm,\n~1°), cái sai cộng dồn nên đỏ lệch dần "
           "khỏi xanh.\nĐoạn cam = sai số tại từng thời điểm → trung bình lại = ATE\n(chỉ số chấm odometry ở Chương 4).")

fig.subplots_adjust(wspace=0.06)
fig.savefig(OUT / "quy_dao_minh_hoa.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "quy_dao_minh_hoa.png")
