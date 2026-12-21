"""Depth network architecture (eff_liq_rat_64) for the thesis report.

    ~/t2d_venv/bin/python docs/figures/make_network_arch.py
    -> docs/figures/kien_truc_mang.{png,pdf,svg}

Shapes and parameter counts are those of DispNetSeq (liquid_network/DispNet.py) at 256x320 input,
temporal_ch=128, liquid_hidden=64.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"

ENC = ("#E3EEFA", "#2F6DB3")
DEC = ("#FFF1E0", "#D9822B")
TMP = ("#EAF7EE", "#2E8B57")
REF = ("#F3EEF9", "#7B4FA6")
IO = ("#F5F5F5", "#555555")

fig, ax = plt.subplots(figsize=(17, 10))
ax.set_xlim(0, 170)
ax.set_ylim(0, 100)
ax.axis("off")


def rbox(x, y, w, h, col, lw=1.4, ls="-", r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=col[0], ec=col[1],
                                lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=8.6, color="#222", bold=False, ha="center", va="center", **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, fontweight="bold" if bold else "normal", zorder=6,
            **kw)


def arrow(p, q, color="#444", lw=1.5, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=5))


def tensor(cx, cy, w, h, col, label, sub):
    """A feature map drawn as a slab (front face + depth offset)."""
    d = 1.2
    ax.add_patch(Rectangle((cx - w / 2 + d, cy - h / 2 + d), w, h, fc=col[0], ec=col[1], lw=1.0, zorder=2))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=col[0], ec=col[1], lw=1.3, zorder=3))
    txt(cx, cy + h / 2 + 3.4, label, size=8.4, bold=True, color=col[1])
    txt(cx, cy + h / 2 + 1.4 + 0.2, sub, size=7.6, color="#333")


ax.text(85, 97.5, "Kiến trúc mạng ước lượng độ sâu từ ảnh nhiệt (eff_liq_rat_64, 4,6 triệu tham số)",
        ha="center", va="center", fontsize=14, fontweight="bold")

# ------------------------------------------------------------------ input: 5 frames
for k in range(5):
    ax.add_patch(Rectangle((2 + k * 0.9, 68 - k * 0.9), 11, 14, fc="#2b2b2b" if k == 4 else "#777", ec="white",
                           lw=0.8, zorder=2 + k))
txt(8.5, 87.5, "Đầu vào", size=9.5, bold=True)
txt(8.5, 85.2, "5 frame ảnh nhiệt", size=8.2)
txt(8.5, 62.0, "mỗi frame 1×256×320", size=7.8)
txt(8.5, 59.8, "chuẩn hoá về [0, 1]", size=7.8)
txt(8.5, 57.6, "(14-bit ÷ 16383)", size=7.6, color="#555")
txt(8.5, 52.5, "t−4 … t", size=8, color="#555")

# ------------------------------------------------------------------ T-RefNet
rbox(18, 63, 18, 22, REF)
txt(26.5, 82.3, "① T-RefNet", size=9.5, bold=True, color=REF[1])
for k, s in enumerate(["Conv 3×3 →16, ReLU", "Conv 3×3 →16, ReLU", "Conv 3×3 →8, ReLU", "Conv 3×3 →1, Sigmoid"]):
    txt(26.5, 78.4 - k * 2.6, s, size=7.3)
txt(26.5, 66.6, "1×256×320", size=7.8, bold=True)
txt(26.5, 64.6, "3,7 nghìn tham số", size=7.3, color="#555")
arrow((15.2, 74), (18, 74))

# ------------------------------------------------------------------ encoder (descending)
E = [  # (x, y, w, h, channels, res)
    (43, 72, 2.6, 10, 16, "128×160"),
    (51, 62, 3.2, 8.5, 24, "64×80"),
    (59, 52, 4.0, 7, 40, "32×40"),
    (67, 42, 5.0, 5.5, 112, "16×20"),
    (75, 32, 6.5, 4, 320, "8×10"),
]
for k, (x, y, w, h, c, r) in enumerate(E):
    tensor(x, y, w, h, ENC, f"E{k + 1}", f"{c}×{r}")
arrow((36, 74), (41.4, 73))
for k in range(4):
    x0, y0, w0, h0 = E[k][:4]
    x1, y1, w1, h1 = E[k + 1][:4]
    arrow((x0 + w0 / 2 + 0.6, y0 - h0 / 2), (x1 - w1 / 2, y1 + h1 / 2 + 0.2), color=ENC[1])
rbox(3, 23, 34, 22, ENC, ls="--", lw=1.1)
txt(20, 42.3, "② Encoder EfficientNet-B0", size=9.2, bold=True, color=ENC[1])
for k, s in enumerate(["16 khối MBConv (depthwise conv,", "squeeze-excitation, hàm Swish)",
                       "mỗi tầng giảm ½ kích thước,", "tăng số kênh", "3,59 triệu tham số (78%)",
                       "khởi tạo từ ImageNet"]):
    txt(20, 39.0 - k * 2.5, s, size=7.6, color="#333" if k != 4 else "#000", bold=(k == 4))

# ------------------------------------------------------------------ temporal block (bottom)
arrow((75, 30), (75, 20.5), color=ENC[1])
rbox(67, 10, 16, 10.5, ENC)
txt(75, 17.6, "proj_in  Conv 1×1", size=8, bold=True)
txt(75, 14.9, "320 → 128 kênh", size=7.6)
txt(75, 12.4, "128×8×10", size=7.6, bold=True)

rbox(86, 4, 32, 22, TMP)
txt(102, 23.6, "③ Khối thời gian Liquid (LTC)", size=9.2, bold=True, color=TMP[1])
for k, s in enumerate(["80 vị trí (8×10), mỗi vị trí một chuỗi", "5 vector 128 chiều: frame t−4 … t",
                       "→ 64 nơ-ron LTC, cập nhật 11 bước ODE", "   mỗi frame, nhớ trạng thái qua frame",
                       "→ readout tuyến tính 64 → 128", "57,7 nghìn tham số"]):
    txt(102, 20.4 - k * 2.5, s, size=7.4, color="#333" if k != 5 else "#000", bold=(k == 5))
arrow((83, 15.2), (86, 15.2), color=TMP[1])

rbox(122, 10, 16, 10.5, DEC)
txt(130, 17.6, "proj_out  Conv 1×1", size=8, bold=True)
txt(130, 14.9, "128 → 320 kênh", size=7.6)
txt(130, 12.4, "320×8×10", size=7.6, bold=True)
arrow((118, 15.2), (122, 15.2), color=TMP[1])

# ------------------------------------------------------------------ decoder (ascending)
D = [  # (x, y, w, h, channels, res, skip channels)
    (130, 32, 6.5, 4, 320, "8×10", None),
    (138, 42, 5.0, 5.5, 128, "16×20", 112),
    (146, 52, 4.0, 7, 64, "32×40", 40),
    (154, 62, 3.2, 8.5, 32, "64×80", 24),
    (161, 72, 2.6, 10, 16, "128×160", 16),
]
arrow((130, 20.5), (130, 30), color=DEC[1])
for k, (x, y, w, h, c, r, s) in enumerate(D):
    lab = "B" if k == 0 else f"D{k}"
    tensor(x, y, w, h, DEC, lab, f"{c}×{r}")
for k in range(4):
    x0, y0, w0, h0 = D[k][:4]
    x1, y1, w1, h1 = D[k + 1][:4]
    arrow((x0 + w0 / 2 - 0.5, y0 + h0 / 2 + 0.2), (x1 - w1 / 2, y1 - h1 / 2), color=DEC[1])

# skip connections E4->D1, E3->D2, E2->D3, E1->D4
for k in range(4):
    xe, ye, we = E[3 - k][:3]
    xd, yd, wd = D[k + 1][:3]
    arrow((xe + we / 2 + 1.4, ye), (xd - wd / 2 - 0.2, yd), color="#7a7a7a", lw=1.1, ls=(0, (4, 3)))
    txt((xe + xd) / 2 + 4, ye + 1.3, f"skip: nối {E[3 - k][4]} kênh", size=7.2, color="#666")

rbox(141, 4, 28, 16, DEC, ls="--", lw=1.1)
txt(155, 17.4, "④ Decoder", size=9.2, bold=True, color=DEC[1])
for k, s in enumerate(["mỗi tầng: Conv 3×3 → phóng ×2", "→ nối skip → Conv 3×3", "826 nghìn tham số"]):
    txt(155, 14.0 - k * 2.8, s, size=7.6, bold=(k == 2))

# ------------------------------------------------------------------ output
xo, yo = 162, 91
arrow((161, 77.2), (161, 84.3), color=DEC[1])
ax.add_patch(Rectangle((153.5, 84.3), 15, 9, fc="#fff", ec="#333", lw=1.2, zorder=3))
import numpy as np  # noqa: E402
g = np.linspace(0, 1, 60)[None, :] * np.linspace(0.4, 1, 30)[:, None]
ax.imshow(g, extent=(153.8, 168.2, 84.6, 93.0), cmap="magma_r", zorder=4, aspect="auto")
txt(151.0, 91.4, "⑤ Đầu ra", size=9.2, bold=True, color="#333", ha="right")
txt(151.0, 89.0, "Conv 3×3 → 1 kênh, phóng ×2", size=7.4, ha="right")
txt(151.0, 86.8, "độ sâu = 10·sigmoid(z) + 0,01  (mét)", size=7.6, bold=True, ha="right")
txt(151.0, 84.6, "1×256×320, mỗi pixel 0,01–10 m", size=7.4, ha="right")

# ------------------------------------------------------------------ legend / reading guide
rbox(2, 2, 60, 18, IO, lw=1.0)
txt(4, 17.6, "Cách đọc hình", size=9, bold=True, ha="left")
for k, s in enumerate([
        "Khối hộp = bản đồ đặc trưng (feature map): «số kênh × cao × rộng».",
        "Đi xuống (xanh): ảnh nhỏ dần, nhiều kênh hơn → hiểu «cái gì» trong cảnh.",
        "Đáy (xanh lá): trộn thông tin 5 frame liên tiếp → ổn định theo thời gian.",
        "Đi lên (cam): phóng to lại về 256×320; mũi tên đứt (skip) mang chi tiết",
        "    biên/cạnh từ encoder sang → độ sâu sắc nét đúng «ở đâu».",
]):
    txt(4, 14.6 - k * 2.6, s, size=7.6, ha="left")

fig.savefig(OUT / "kien_truc_mang.png", dpi=200, bbox_inches="tight")
fig.savefig(OUT / "kien_truc_mang.pdf", bbox_inches="tight")
fig.savefig(OUT / "kien_truc_mang.svg", bbox_inches="tight")
print("saved", OUT / "kien_truc_mang.png")
