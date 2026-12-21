"""What each block of the depth network produces, on one real frame (no_zoom_dark2).

    ~/t2d_venv/bin/python docs/figures/make_network_steps.py [--seq no_zoom_dark2] [--frame 300]
    -> docs/figures/mang_tung_buoc.png, docs/figures/diem_3d.png

Runs the same path as the ROS node (thermal_depth_sim.core.DepthEstimator, cache on) over the 5 frames
ending at --frame and shows the intermediate tensors of the last one.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ros2_ws/src/thermal_depth_sim"))
from thermal_depth_sim import core  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = "DejaVu Sans"
DATA = Path(os.environ.get("T2D_DATA", Path.home() / "datasets/thermal-to-depth/dataset/train"))

ap = argparse.ArgumentParser()
ap.add_argument("--seq", default="no_zoom_dark2")
ap.add_argument("--frame", type=int, default=300, help="index in the sorted frame list")
args = ap.parse_args()

S = core.ThermalSequence(DATA / args.seq)
H, W = 256, 320

import cv2  # noqa: E402
import torch  # noqa: E402

est = core.DepthEstimator(REPO, REPO / "checkpoints/eff_liq_rat_64/best_model_ema.pt", height=H, width=W)
m = est.model
raws = [S.read_raw(i) for i in range(args.frame - 4, args.frame + 1)]
for r in raws:
    refined, depth = est.step(core.normalize_thermal(r, H, W))

x01 = core.normalize_thermal(raws[-1], H, W)
with torch.no_grad():
    xt = torch.from_numpy(x01)[None, None].to(est.device)
    feats = m.encoder(m.normalize(xt))
    bott = m.proj_in(feats[-1])
    seq_b = torch.stack(list(est.bottlenecks), dim=1)
    y = m.temporal(seq_b).squeeze(1)
def robust(a, border=2):
    """Contrast stretch ignoring the border cells (zero padding makes them extreme)."""
    b = border if min(a.shape) > 8 * border else 0
    core_ = a[b:a.shape[0] - b, b:a.shape[1] - b] if b else a
    lo, hi = np.percentile(core_, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)


feat_maps = [robust(f[0].abs().mean(0).cpu().numpy()) for f in feats]
bott_in = bott[0].abs().mean(0).cpu().numpy()
bott_out = y[0].abs().mean(0).cpu().numpy()

gt = S.read_gt(args.frame)
if gt.shape != (H, W):
    gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
valid = (gt > 0) & np.isfinite(gt)
err = np.where(valid, np.abs(depth - gt) / np.maximum(gt, 1e-6), np.nan)
absrel = float(np.nanmean(err))

vmax = float(np.percentile(gt[valid], 98)) if valid.any() else 5.0


def show(a, img, title, sub=None, cmap="gray", vmin=None, vmax_=None, cbar=None):
    im = a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax_, interpolation="nearest")
    a.set_title(title, fontsize=11, fontweight="bold", loc="left")
    if sub:
        a.text(0.0, -0.04, sub, transform=a.transAxes, ha="left", va="top", fontsize=8.6, color="#333", wrap=True)
    a.set_xticks([])
    a.set_yticks([])
    if cbar:
        cb = plt.colorbar(im, ax=a, fraction=0.035, pad=0.02)
        cb.set_label(cbar, fontsize=8)
        cb.ax.tick_params(labelsize=7)


fig, axs = plt.subplots(3, 4, figsize=(18, 13.5), gridspec_kw=dict(hspace=0.40, wspace=0.30))
fig.suptitle(f"Điều gì xảy ra bên trong mạng: một frame thật ({args.seq}, frame {S.stems[args.frame]})",
             fontsize=15, fontweight="bold", y=0.975)
fig.subplots_adjust(top=0.93)

show(axs[0, 0], x01, "(a) Ảnh nhiệt đầu vào", "giá trị 14-bit ÷ 16383 ∈ [0,1], hiển thị nguyên gốc:\ngần như một màu xám đều — cảnh trong phòng chỉ\nchiếm một dải rất hẹp của 14 bit.", vmin=0, vmax_=1)
show(axs[0, 1], core.to_u8_percentile(x01), "(b) Cùng ảnh, kéo giãn tương phản",
     "chỉ để người xem thấy cảnh (1–99 phần trăm).\nMạng KHÔNG nhìn ảnh này.")
show(axs[0, 2], core.refined_to_u8(refined), "(c) ① Sau T-RefNet",
     "4 lớp conv học cách «chỉnh» ảnh nhiệt trước khi\nvào encoder (thực tế giá trị nằm trong 0,566–0,583,\n"
     "ở đây kéo giãn để nhìn thấy).")
show(axs[0, 3], feat_maps[0], "(d) ② Encoder E1: 16×128×160",
     "trung bình |kích hoạt| 16 kênh (kéo giãn). Tầng đầu\nphản ứng với cạnh, biên vật, thay đổi nhiệt.", cmap="viridis")
show(axs[1, 0], feat_maps[2], "(e) Encoder E3: 40×32×40",
     "nhỏ hơn 8 lần mỗi chiều: mỗi ô «nhìn» một vùng\nlớn hơn → nhận ra mảng: tường, sàn, vật.", cmap="viridis")
show(axs[1, 1], feat_maps[4], "(f) Encoder E5 (đáy): 320×8×10",
     "80 ô, mỗi ô là vector 320 số mô tả ngữ cảnh\ncả một vùng 32×32 pixel của ảnh.", cmap="viridis")
show(axs[1, 2], bott_in, "(g) ③ Vào khối Liquid (sau proj_in)",
     "128×8×10 của frame t. Liquid nhận chuỗi 5 bản đồ\nnày (t−4 … t) cho mỗi ô 8×10.", cmap="viridis")
show(axs[1, 3], bott_out, "(h) Ra khỏi khối Liquid",
     "đặc trưng đã trộn 5 frame: giữ cái ổn định,\nbớt nhiễu riêng của một frame.", cmap="viridis")
show(axs[2, 0], depth, "(i) ④⑤ Độ sâu dự đoán (mét)",
     "decoder phóng 8×10 → 256×320, lấy chi tiết\nbiên từ E1–E4 qua skip. Gần = sáng, xa = tối.",
     cmap="magma_r", vmin=0, vmax_=vmax, cbar="m")
show(axs[2, 1], np.where(valid, gt, np.nan), "(j) Độ sâu thật (Depth_T)",
     "đo bằng cảm biến độ sâu, chiếu sang camera nhiệt.\nTrắng = không có số đo (bị bỏ khi chấm).",
     cmap="magma_r", vmin=0, vmax_=vmax, cbar="m")
show(axs[2, 2], err, "(k) Sai số |dự đoán − thật| / thật",
     f"trung bình frame này: AbsRel = {absrel:.3f}\n(≈ sai {absrel * 100:.0f}% khoảng cách).",
     cmap="RdYlGn_r", vmin=0, vmax_=0.3, cbar=" ")

# (l) one row of the depth map vs ground truth
a = axs[2, 3]
r = H // 2
xs = np.arange(W)
a.plot(xs, np.where(valid[r], gt[r], np.nan), color="#2E8B57", lw=2, label="thật")
a.plot(xs, depth[r], color="#C0392B", lw=1.6, label="dự đoán")
a.set_title("(l) Một hàng ngang ở giữa ảnh", fontsize=11, fontweight="bold", loc="left")
a.set_xlabel("cột pixel (trái → phải)", fontsize=8.5)
a.set_ylabel("độ sâu (m)", fontsize=8.5)
a.tick_params(labelsize=8)
a.grid(alpha=0.3)
a.legend(fontsize=8.5)
a.text(0.0, -0.20, "mỗi điểm trên đường đỏ = một con số mạng đoán\ncho một pixel; đây là thứ được gửi lên RViz.",
       transform=a.transAxes, ha="left", va="top", fontsize=8.6, color="#333")

fig.savefig(OUT / "mang_tung_buoc.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "mang_tung_buoc.png", f"AbsRel={absrel:.3f}")

# ------------------------------------------------------------------ depth -> 3D points (what RViz shows)
K = core.scale_intrinsics(S.K, (S.height, S.width), (H, W)) if S.K is not None else None
if K is not None:
    xyz, _ = core.backproject(depth, K, 2, min_depth=0.3, max_depth=vmax * 1.2)
    fig2 = plt.figure(figsize=(14, 6))
    a1 = fig2.add_subplot(1, 2, 1)
    show(a1, depth, "Ảnh độ sâu: mỗi pixel (u, v) có một khoảng cách Z", cmap="magma_r", vmin=0, vmax_=vmax,
         cbar="m")
    a2 = fig2.add_subplot(1, 2, 2, projection="3d")
    sel = np.random.default_rng(0).choice(len(xyz), min(6000, len(xyz)), replace=False)
    p = xyz[sel]
    a2.scatter(p[:, 0], p[:, 2], -p[:, 1], c=p[:, 2], cmap="magma_r", s=1.2, vmin=0, vmax=vmax)
    a2.scatter([0], [0], [0], c="#1F8A9A", s=60, marker="^")
    a2.text(0, 0, 0.1, "camera", fontsize=8, color="#1F8A9A")
    a2.set_xlabel("X (m) trái/phải", fontsize=8)
    a2.set_ylabel("Z (m) phía trước", fontsize=8)
    a2.set_zlabel("−Y (m) lên", fontsize=8)
    a2.view_init(elev=22, azim=-62)
    a2.set_title("Point cloud: X = (u − cx)·Z/fx,  Y = (v − cy)·Z/fy", fontsize=11, fontweight="bold")
    a2.tick_params(labelsize=7)
    fig2.savefig(OUT / "diem_3d.png", dpi=150, bbox_inches="tight")
    print("saved", OUT / "diem_3d.png")
