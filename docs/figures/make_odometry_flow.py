"""Flowchart of the depth-based visual odometry (one frame), for the thesis report (section 3.5).

    ~/t2d_venv/bin/python docs/figures/make_odometry_flow.py
    -> docs/figures/luu_do_odometry.{png,pdf,svg}

Mirrors DepthOdometry.step() in ros2_ws/src/thermal_depth_sim/thermal_depth_sim/odometry.py
(default parameters) and the re-anchor / duplicate handling in sim_node.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"

C = {  # fill, edge
    "term": ("#E8F6F8", "#1F8A9A"),
    "proc": ("#FFFFFF", "#555555"),
    "dec": ("#FFF8E1", "#B8860B"),
    "vicon": ("#EAF7EE", "#2E8B57"),
    "fail": ("#FDECEC", "#C0392B"),
    "kf": ("#FFF4E5", "#D9822B"),
    "hold": ("#F3EEF9", "#7B4FA6"),
}

fig, ax = plt.subplots(figsize=(12, 15.5))
ax.set_xlim(-2, 120)
ax.set_ylim(0, 155)
ax.axis("off")

MX = 58            # main column centre
BW = 44            # main box width
RX0, RW = 88, 24   # right column
BUS = 116          # right bus x
LX = 16            # left column centre


def box(cx, cy, w, h, kind, text, size=9, bold_first=False, r=1.2):
    fc, ec = C[kind]
    style = f"round,pad=0,rounding_size={h / 2 if kind == 'term' else r}"
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.4, zorder=2))
    lines = text.split("\n")
    n = len(lines)
    for k, t in enumerate(lines):
        y = cy + (n - 1) * 1.45 - k * 2.9
        ax.text(cx, y, t, ha="center", va="center", fontsize=size, zorder=3,
                fontweight="bold" if (bold_first and k == 0) else "normal",
                color=ec if (bold_first and k == 0) else "#222")


def diamond(cx, cy, w, h, text, size=8.8):
    fc, ec = C["dec"]
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.4, zorder=2))
    lines = text.split("\n")
    n = len(lines)
    for k, t in enumerate(lines):
        ax.text(cx, cy + (n - 1) * 1.4 - k * 2.8, t, ha="center", va="center", fontsize=size, zorder=3)


def arrow(p, q, color="#444", label=None, ldx=0.0, ldy=0.0, lcolor=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=1.4,
                                 shrinkA=0, shrinkB=0, zorder=4))
    if label:
        lab(p[0] + ldx, p[1] + ldy, label, lcolor or color)


def poly(points, color="#444", label=None, ldx=0.0, ldy=0.0, head=True):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=1.4, zorder=4, solid_capstyle="butt")
    if head:
        arrow(points[-2], points[-1], color=color)
    if label:
        lab(points[0][0] + ldx, points[0][1] + ldy, label, color)


def lab(x, y, text, color):
    good = text == "Có"
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, fontweight="bold",
            color="#2E8B57" if good else "#C0392B", zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.4))


# ------------------------------------------------------------------ title
ax.text(MX + 2, 152, "Lưu đồ thuật toán visual odometry từ ảnh độ sâu (xử lý một frame)",
        ha="center", va="center", fontsize=13.5, fontweight="bold")

# ------------------------------------------------------------------ main column
Y = dict(start=144, rea=131, dup=113, cloud=100, empty=89, guess=77, icp=65, acc=51, upd=38, kf=25.5, out=8)

box(MX, Y["start"], 40, 6, "term", "Frame t: ảnh độ sâu dự đoán Dₜ (từ mạng)", size=9.5)
arrow((MX, Y["start"] - 3), (MX, Y["rea"] + 6.5))

diamond(MX, Y["rea"], 50, 13, "Frame t nằm ngay sau\nkhoảng mất dữ liệu?\n(odom_reanchor:=true)")
box(RX0 + RW / 2, Y["rea"], RW, 9, "vicon", "Re-anchor\nreset odometry,\npose ← pose VICON", size=8.6, bold_first=True)
arrow((MX + 25, Y["rea"]), (RX0, Y["rea"]), label="Có", ldx=2.5, ldy=1.6)
poly([(RX0 + RW / 2, Y["rea"] - 4.5), (RX0 + RW / 2, 121.5), (MX, 121.5)], color="#2E8B57", head=False)
arrow((MX, Y["rea"] - 6.5), (MX, Y["dup"] + 5.5), label="Không", ldx=-4.5, ldy=-1.6)

diamond(MX, Y["dup"], 44, 11, "Ảnh nhiệt giống hệt\nframe trước? (frame lặp)")
box(RX0 + RW / 2, Y["dup"], RW, 9, "hold", "Giữ nguyên pose\nsince_ok += 1\n(bỏ qua frame)", size=8.6, bold_first=True)
arrow((MX + 22, Y["dup"]), (RX0, Y["dup"]), label="Có", ldx=3, ldy=1.6)
arrow((MX, Y["dup"] - 5.5), (MX, Y["cloud"] + 4.5), label="Không", ldx=5, ldy=-1.6)

box(MX, Y["cloud"], BW, 9, "proc",
    "Tạo point cloud\nback-project Dₜ với K (stride 2, 0,3–5 m)\nvoxel 5 cm + bản thô 10 cm, ước lượng pháp tuyến",
    size=8.6, bold_first=True)
arrow((MX, Y["cloud"] - 4.5), (MX, Y["empty"] + 5))

diamond(MX, Y["empty"], 44, 10, "Bản đồ cục bộ\ncòn rỗng?")
box(RX0 + RW / 2, Y["empty"], RW, 9, "kf", "Keyframe đầu tiên\nđặt tại pose khởi tạo\n(VICON frame đầu)",
    size=8.6, bold_first=True)
arrow((MX + 22, Y["empty"]), (RX0, Y["empty"]), label="Có", ldx=3, ldy=1.6)
arrow((MX, Y["empty"] - 5), (MX, Y["guess"] + 4), label="Không", ldx=6, ldy=-0.8)

box(MX, Y["guess"], BW, 8, "proc", "Dự đoán ban đầu\n{ pose t−1 ;  pose t−1 · vận tốc }  (vận tốc không đổi)",
    size=8.6, bold_first=True)
arrow((MX, Y["guess"] - 4), (MX, Y["icp"] + 5))

box(MX, Y["icp"], BW, 10, "proc",
    "ICP point-to-plane (Tukey) với bản đồ cục bộ\nthô: 0,25 m, 15 vòng  →  mịn: 8 cm, 30 vòng\nchọn dự đoán có fitness cao nhất → T",
    size=8.6, bold_first=True)
arrow((MX, Y["icp"] - 5), (MX, Y["acc"] + 6.5))

diamond(MX, Y["acc"], 48, 13, "fitness ≥ 0,3  và\nbước dịch ≤ 15 cm·k\nvà góc quay ≤ 10°·k ?", size=8.6)
arrow((MX, Y["acc"] - 6.5), (MX, Y["upd"] + 4), label="Có", ldx=3, ldy=-1.6)

box(MX, Y["upd"], BW, 8, "proc", "Chấp nhận\npose ← T,  cập nhật vận tốc,  fail_run ← 0", size=8.6, bold_first=True)
arrow((MX, Y["upd"] - 4), (MX, Y["kf"] + 6.5))

diamond(MX, Y["kf"], 48, 13, "Đi > 0,4 m hoặc quay > 5°\nso với keyframe cuối,\nhoặc fitness < 0,6 ?", size=8.6)
box(RX0 + RW / 2, Y["kf"], RW, 11, "kf",
    "Thêm keyframe\nbản đồ cục bộ =\n3 keyframe gần nhất\n(gộp + voxel 5 cm)", size=8.6, bold_first=True)
arrow((MX + 24, Y["kf"]), (RX0, Y["kf"]), label="Có", ldx=3, ldy=1.6)
arrow((MX, Y["kf"] - 6.5), (MX, Y["out"] + 4), label="Không", ldx=5, ldy=-3)

box(MX, Y["out"], BW, 8, "term", "Xuất pose frame t → /odom/path, TF thermal_odom,\nmetrics.csv;  sang frame t+1",
    size=8.6)

# ------------------------------------------------------------------ left: rejection branch
box(LX, Y["acc"], 24, 9, "fail", "Từ chối\ngiữ pose t−1\nfail_run += 1", size=8.6, bold_first=True)
arrow((MX - 24, Y["acc"]), (LX + 12, Y["acc"]), label="Không", ldx=-4, ldy=1.8)
arrow((LX, Y["acc"] - 4.5), (LX, 44))

diamond(LX, 39.5, 24, 9, "fail_run ≥ 3 ?", size=8.6)
box(LX, 24.5, 24, 13, "fail", "Mất bám\nxoá bản đồ cục bộ,\ndựng lại từ frame t\ntại pose đang giữ", size=8.4,
    bold_first=True)
arrow((LX, 35), (LX, 31), label="Có", ldx=3, ldy=-1.8)
poly([(LX, 18), (LX, Y["out"]), (MX - BW / 2, Y["out"])], color="#444")
poly([(LX - 12, 39.5), (0.5, 39.5), (0.5, Y["out"]), (LX, Y["out"])], color="#444", head=False,
     label="Không", ldx=-1.5, ldy=1.8)

# ------------------------------------------------------------------ right bus back to the output
for y in (Y["dup"], Y["empty"], Y["kf"]):
    ax.plot([RX0 + RW, BUS], [y, y], color="#444", lw=1.4, zorder=4)
poly([(BUS, Y["dup"]), (BUS, Y["out"]), (MX + BW / 2, Y["out"])], color="#444")

# ------------------------------------------------------------------ note
ax.text(MX + 2, 1.5,
        "k = số frame kể từ lần chấp nhận gần nhất (tối đa 3), vì frame lặp che chuyển động.   "
        "Tham số mặc định trong odometry.py.",
        ha="center", va="center", fontsize=8, color="#555", style="italic")

for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"luu_do_odometry.{ext}", dpi=200, bbox_inches="tight")
print("saved", OUT / "luu_do_odometry.png")
