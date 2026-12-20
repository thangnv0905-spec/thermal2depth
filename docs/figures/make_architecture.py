"""System architecture figure for the thesis report.

    ~/t2d_venv/bin/python docs/figures/make_architecture.py
    -> docs/figures/so_do_kien_truc.{png,pdf,svg}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"   # has Vietnamese diacritics

C = {  # fill, edge
    "data": ("#EAF2FB", "#2F6DB3"),
    "node": ("#FAFAFA", "#444444"),
    "proc": ("#FFFFFF", "#555555"),
    "net": ("#FFF4E5", "#D9822B"),
    "netin": ("#FFFFFF", "#D9822B"),
    "odom": ("#FDECEC", "#C0392B"),
    "vicon": ("#EAF7EE", "#2E8B57"),
    "eval": ("#F3EEF9", "#7B4FA6"),
    "topic": ("#F5F5F5", "#666666"),
    "rviz": ("#E8F6F8", "#1F8A9A"),
}

fig, ax = plt.subplots(figsize=(16, 9.6))
ax.set_xlim(0, 160)
ax.set_ylim(0, 96)
ax.axis("off")


def box(x, y, w, h, kind, title=None, lines=(), title_size=10.5, size=8.6, bold=True, align="center", r=1.2,
        lw=1.3, ls="-", title_dy=2.6):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=2))
    cx = x + w / 2 if align == "center" else x + 1.2
    ha = "center" if align == "center" else "left"
    if title:
        ax.text(cx, y + h - title_dy, title, ha=ha, va="center", fontsize=title_size,
                fontweight="bold" if bold else "normal", color=ec if kind not in ("proc", "netin") else "#222",
                zorder=3)
    if lines:
        top = y + h - (title_dy * 2 + 0.6 if title else h / 2 - (len(lines) - 1) * 1.35)
        for k, t in enumerate(lines):
            ax.text(cx, top - k * 2.7 if title else y + h / 2 + (len(lines) - 1) * 1.35 - k * 2.7, t,
                    ha=ha, va="center", fontsize=size, color="#222", zorder=3)


def arrow(p, q, color="#444", lw=1.4, ls="-", rad=0.0, label=None, lpos=0.5, ldx=0, ldy=1.2, lsize=7.8,
          head=10):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + ldx
        y = p[1] + (q[1] - p[1]) * lpos + ldy
        ax.text(x, y, label, ha="center", va="center", fontsize=lsize, color=color, zorder=5,
                bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.9))


# ------------------------------------------------------------------ title
ax.text(80, 94, "Sơ đồ kiến trúc hệ thống ước lượng độ sâu từ ảnh nhiệt và định vị trong mô phỏng ROS 2",
        ha="center", va="center", fontsize=13.5, fontweight="bold")

def poly(points, color="#444", lw=1.4, ls="-", head=10):
    """Arrow along a polyline (right-angle routing)."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1], color=color, lw=lw, head=head)


def topic(x, y, text, color="#555"):
    ax.text(x, y, text, ha="center", va="center", fontsize=7.6, color=color, family="DejaVu Sans Mono", zorder=5)


# ------------------------------------------------------------------ dataset (left)
box(1.5, 24, 28.5, 66, "data", "Dữ liệu (chuỗi ghi sẵn)")
DS = [("Thermal/*.png", "ảnh nhiệt 14-bit, 640×512", 77),
      ("cam_T.txt", "ma trận nội tại K", 55),
      ("Depth_T/*.npy", "độ sâu thật (m)", 43.5),
      ("poses_T.txt", "pose VICON (thân camera)", 31)]
for name, desc, y in DS:
    box(3.5, y - 4.3, 24.5, 8.6, "proc", None, (name, desc), size=8.4)
    ax.text(15.75, y + 1.6, name, ha="center", va="center", fontsize=8.6, fontweight="bold", zorder=4,
            bbox=dict(fc="white", ec="none", pad=0.1))

# ------------------------------------------------------------------ ROS 2 node (middle)
box(33, 21, 91, 69, "node", "Node ROS 2  thermal_depth_sim   (sim_node.py · core.py · odometry.py)", title_size=10.5,
    lw=1.6, ls="--")

# (1) read + normalise
box(35, 69, 18, 14, "proc", "① Đọc, chuẩn hoá", ("14-bit → [0, 1]", "resize 256×320"), title_size=9)
topic(44, 66.6, "→ /thermal/image")

# (2) network
box(56, 64.5, 66, 22, "net", "② Mạng ước lượng độ sâu  (4,6 triệu tham số)", title_size=9.6)
NET = [("T-RefNet", ("làm sạch,", "chuẩn hoá ảnh")),
       ("EfficientNet-B0", ("encoder", "nhiều tỉ lệ")),
       ("Khối hồi quy RC", ("liquid / LIF, 64 nơ-ron", "cửa sổ 5 frame")),
       ("Decoder", ("độ sâu", "theo mét"))]
xs = [57.5, 72, 89, 109]
ws = [12.5, 14.5, 17.5, 11.5]
for (t, l), x, w in zip(NET, xs, ws):
    box(x, 70.8, w, 10.5, "netin", t, l, title_size=8.6, size=7.8, title_dy=2.2)
for k in range(3):
    arrow((xs[k] + ws[k], 76), (xs[k + 1], 76), color=C["net"][1])
ax.text(89, 67.3, "bộ nhớ đệm: mỗi frame chỉ encode một lần (46 ms)   → /thermal/refined, /depth/predicted",
        ha="center", va="center", fontsize=7.6, style="italic", color="#8a5a1a", zorder=3)
arrow((53, 76), (56, 76))

# depth bus: network -> (3) (4) (5)
BUS = 61.5
ax.plot([89, 89], [64.5, BUS], color="#444", lw=1.6, zorder=4)
ax.plot([44.5, 109], [BUS, BUS], color="#444", lw=1.6, zorder=4)
ax.text(95.5, BUS + 1.3, "depth (m)", ha="center", va="center", fontsize=7.8, color="#444", zorder=5,
        bbox=dict(fc="#FAFAFA", ec="none", pad=0.2))
for x in (44.5, 74, 109):
    arrow((x, BUS), (x, 58), color="#444")

# (3) point cloud, (4) odometry, (5) depth metrics
box(35, 46, 19, 12, "proc", "③ Point cloud", ("chiếu ngược depth", "bằng K, tô màu nhiệt"), title_size=9,
    size=8.0, title_dy=2.3)
topic(44.5, 48.0 - 4.0, "→ /camera/points")
box(58, 44, 32, 14, "odom", "④ Visual odometry", ("ICP point-to-plane, thô → mịn,", "bản đồ cục bộ 3 keyframe,",
                                                   "hàm Tukey, bỏ frame lặp"), title_size=9.4, size=8.0,
    title_dy=2.3)
topic(77.5, 41.8, "→ /odom/path, /odom/segments")
box(96, 46, 26, 12, "proc", "⑤ Đánh giá độ sâu", ("AbsRel, RMSE, δ1", "so với Depth_T"), title_size=9, size=8.0,
    title_dy=2.3)
topic(112, 44, "→ /depth/ground_truth")

# (6) VICON pose and metrics output
box(35, 24, 36, 12.5, "vicon", "⑥ Pose VICON (quỹ đạo thật)", ("đổi trục thân → quang học (đã hiệu chỉnh),",
                                                                "phát hiện chỗ đứt bản ghi"),
    title_size=9.2, size=8.0, title_dy=2.3)
topic(53, 22.6, "→ /camera/path, /tf")
box(96, 24, 26, 12.5, "proc", "Ghi kết quả (tuỳ chọn)", ("metrics.csv: sai số, thời gian,", "pose odometry / VICON"),
    title_size=8.8, size=7.8, title_dy=2.3)
arrow((118, 42.6), (118, 36.5))
arrow((61, 36.5), (61, 44), color=C["vicon"][1])
ax.text(61, 38.8, "pose đầu, re-anchor", ha="center", va="center", fontsize=7.4, color=C["vicon"][1], zorder=6,
        bbox=dict(fc="#FAFAFA", ec="none", pad=0.15))

# dataset -> node
arrow((28, 77), (35, 76), color=C["data"][1])
arrow((28, 55), (35, 52), color=C["data"][1], label="K", lpos=0.4, ldy=1.6)
poly([(28, 43.5), (36, 43.5), (36, 40.2), (99, 40.2), (99, 46)], color=C["data"][1], ls="--")
ax.text(84, 38.8, "depth thật", ha="center", va="center", fontsize=7.6, color=C["data"][1], zorder=6,
        bbox=dict(fc="#FAFAFA", ec="none", pad=0.15))
arrow((28, 31), (35, 31), color=C["data"][1])

# ------------------------------------------------------------------ topics + RViz (right)
box(128, 36, 30.5, 54, "topic", "Topic ROS 2", title_size=10.5)
TOP = [("/thermal/image", "ảnh nhiệt", "#333"),
       ("/thermal/refined", "ảnh T-RefNet", "#333"),
       ("/depth/predicted", "depth dự đoán", "#D9822B"),
       ("/depth/ground_truth", "depth thật", "#2F6DB3"),
       ("/camera/points", "point cloud", "#333"),
       ("/camera/path", "quỹ đạo VICON (xanh)", "#2E8B57"),
       ("/odom/path", "quỹ đạo odometry (đỏ)", "#C0392B"),
       ("/odom/segments", "đoạn + chấm re-anchor", "#C0392B"),
       ("/tf, /camera_info", "khung toạ độ, K", "#333")]
for k, (t, d, col) in enumerate(TOP):
    y = 83.5 - k * 5.1
    ax.text(129.5, y + 0.9, t, ha="left", va="center", fontsize=8.4, fontweight="bold", color=col, zorder=3,
            family="DejaVu Sans Mono")
    ax.text(129.5, y - 1.2, d, ha="left", va="center", fontsize=7.8, color="#444", zorder=3)

box(128, 21, 30.5, 12.5, "rviz", "RViz2 (hiển thị)", ("point cloud + 2 quỹ đạo", "4 khung ảnh: nhiệt, T-RefNet,",
                                                       "depth dự đoán, depth thật"),
    title_size=9.6, size=7.9, title_dy=2.2)
arrow((143.25, 36), (143.25, 33.5), color=C["rviz"][1], head=12)

# node -> topics: one publish arrow
ax.add_patch(FancyArrowPatch((124, 60), (128, 60), arrowstyle="simple,head_width=1.2,head_length=0.9,tail_width=0.5",
                             mutation_scale=12, color="#444", zorder=4))
ax.text(126, 50, "publish mỗi frame", ha="center", va="center", fontsize=7.6, color="#444", zorder=5, rotation=90)

# ------------------------------------------------------------------ offline evaluation (bottom)
box(1.5, 1.5, 157, 16, "eval", "Đánh giá offline (Python, không cần ROS) – dùng chung core.py và odometry.py", title_size=10)
EV = [("eval_odometry.py · sweep · tune", ("ATE, drift, RPE so với VICON", "15 chuỗi có pose")),
      ("eval_valid.py", ("AbsRel, RMSE, a1–a3", "theo chuỗi, tập valid / test")),
      ("eval_table2.py", ("Bảng II: so với ZoeDepth,", "DepthAnything-V2; hình Fig. 4")),
      ("finetune_geo.py", ("thử fine-tune hình học", "(không dùng, giữ mạng gốc)")),
      ("pytest (19 test)", ("đọc dữ liệu, hình học,", "bộ nhớ đệm, odometry"))]
for k, (t, l) in enumerate(EV):
    x = 3.5 + k * 31
    box(x, 3, 29.5, 10.5, "proc", t, l, title_size=8.6, size=7.8, title_dy=2.2)
arrow((15.75, 24), (15.75, 17.5), color=C["eval"][1], ls="--", label="dữ liệu", ldx=4.2, ldy=0)

# legend for step numbers / timing
ax.text(78, 19.2, "Mỗi frame: ① → ② → ③ ④ ⑤ ⑥ → publish.   Tốc độ trên Quadro M1200: mạng 49 ms + odometry 26 ms "
        "≈ 92 ms/frame (10,8 FPS)", ha="center", va="center", fontsize=8.4, color="#333")

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"so_do_kien_truc.{ext}", dpi=200, bbox_inches="tight")
print("saved", OUT / "so_do_kien_truc.png")
