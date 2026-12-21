"""Chapter 4 figures from the saved evaluation results (no recomputation).

    ~/t2d_venv/bin/python docs/figures/make_ch4_figs.py
    -> docs/figures/ch4_ate_15chuoi.png   per-sequence segment ATE: base network / fine-tune C-1000 / GT depth
       docs/figures/ch4_quy_dao.png       top-down trajectories of three sequences (VICON, pred depth, GT depth)
       docs/figures/ch4_bang2.png         copy of ~/t2d_out/table2/fig_table2.png (Fig. 4-like comparison)

Inputs: ~/t2d_out/final15_{pred,gt}.json (sweep_odometry.py, --reanchor) and
~/t2d_out/odom/<seq>_{pred_icp_goc,gt_icp_gt}/{traj_est.txt,segments.json} (eval_odometry.py).
"""
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ros2_ws/src/thermal_depth_sim"))
from thermal_depth_sim import core, odometry  # noqa: E402

OUT = Path(__file__).resolve().parent
RES = Path.home() / "t2d_out"
DATA = Path(os.environ.get("T2D_DATA", Path.home() / "datasets/thermal-to-depth/dataset/train"))
plt.rcParams["font.family"] = "DejaVu Sans"
GREEN, RED, BLUE, ORANGE = "#2E8B57", "#C0392B", "#2F6DB3", "#D9822B"

TUNE = ["zoom_hot_obj_dark_move", "zoom_walking_far", "no_zoom_dim", "zoom_move_forward"]
HELD = ["zoom_sixdof_bright", "no_zoom_dark", "no_zoom_dark2"]

# ------------------------------------------------------------------ per-sequence ATE bars
pred = json.load(open(RES / "final15_pred.json"))
gt = json.load(open(RES / "final15_gt.json"))
seqs = sorted({k.split("|")[1] for k in gt}, key=lambda s: (s in HELD, s not in TUNE, gt[f"gt|{s}"]["seg_ate_rmse"]))
vals = {c: [src[f"{c}|{s}"]["seg_ate_rmse"] for s in seqs] for c, src in (("goc", pred), ("ft", pred), ("gt", gt))}

fig, ax = plt.subplots(figsize=(15, 6.2))
x = np.arange(len(seqs))
w = 0.27
for k, (c, lab, col) in enumerate((("goc", "depth dự đoán (mạng gốc)", RED), ("ft", "depth dự đoán (fine-tune C-1000)", ORANGE),
                                    ("gt", "depth thật (cận trên)", BLUE))):
    ax.bar(x + (k - 1) * w, vals[c], w, label=f"{lab}: TB {np.mean(vals[c]):.2f} m", color=col, alpha=0.88)
ax.set_xticks(x)
ax.set_xticklabels(seqs, rotation=35, ha="right", fontsize=9)
ax.set_ylabel("ATE theo đoạn (m) ↓", fontsize=10.5)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=3, frameon=False)
b1, b2 = len([s for s in seqs if s in TUNE]), len([s for s in seqs if s not in TUNE and s not in HELD])
for pos, txt in ((b1 / 2 - 0.5, "4 chuỗi dò tham số (train)"), (b1 + b2 / 2 - 0.5, "8 chuỗi train còn lại"),
                 (b1 + b2 + len(HELD) / 2 - 0.5, "3 chuỗi giữ riêng (valid/test)")):
    ax.text(pos, ax.get_ylim()[1] * 0.97, txt, ha="center", va="top", fontsize=10, fontweight="bold", color="#444")
for b in (b1 - 0.5, b1 + b2 - 0.5):
    ax.axvline(b, color="#888", lw=1, ls="--")
ax.set_title("Sai số quỹ đạo (ATE theo đoạn liền mạch) trên 15 chuỗi có VICON", fontsize=13, fontweight="bold",
             loc="left")
fig.savefig(OUT / "ch4_ate_15chuoi.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "ch4_ate_15chuoi.png")


# ------------------------------------------------------------------ trajectories
def load_run(name):
    d = RES / "odom" / name
    rows = np.loadtxt(d / "traj_est.txt", comments="#")
    segs = json.load(open(d / "segments.json"))
    return rows[:, 1:4], segs


def traj_panel(ax, seq):
    S = core.ThermalSequence(DATA / seq, pose_offset=1, pose_convention="body")
    P, segs = load_run(f"{seq}_pred_icp_goc")
    G, _ = load_run(f"{seq}_gt_icp_gt")
    gt_T = np.array([S.pose(i) for i in range(len(P))])
    gpos = gt_T[:, :3, 3]
    mask = odometry.valid_gt_mask(gpos, rotations=gt_T[:, :3, :3])
    for k, sg in enumerate(segs):
        a, b = sg["start"], sg["end"]
        m = mask[a:b]
        kw = dict(lw=1.6)
        ax.plot(*gpos[a:b][m][:, :2].T, color=GREEN, lw=2.4, label="VICON (thật)" if k == 0 else None)
        ax.plot(*G[a:b][m][:, :2].T, color=BLUE, ls="--", label="odometry, depth thật" if k == 0 else None, **kw)
        ax.plot(*P[a:b][m][:, :2].T, color=RED, label="odometry, depth dự đoán" if k == 0 else None, **kw)
        ax.plot(*gpos[a][:2], "o", color="#E0A800", ms=8, mec="#555", zorder=6,
                label="điểm bắt đầu / re-anchor" if k == 0 else None)
    r = pred[f"goc|{seq}"]
    ax.set_title(f"{seq}\nATE đoạn: dự đoán {r['seg_ate_rmse']:.2f} m · depth thật {gt[f'gt|{seq}']['seg_ate_rmse']:.2f} m"
                 f"\nquãng đường {r['segment_length_m']:.1f} m, {r['segments']} đoạn", fontsize=10.5, loc="left")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)", fontsize=9)
    ax.set_ylabel("y (m)", fontsize=9)
    ax.tick_params(labelsize=8)


show = ["zoom_hot_obj_dark_move", "zoom_close_rotation", "zoom_bright_rotation"]
fig, axs = plt.subplots(1, 3, figsize=(18, 6.6))
for a, s in zip(axs, show):
    traj_panel(a, s)
axs[0].legend(fontsize=9, loc="best")
fig.suptitle("Quỹ đạo nhìn từ trên xuống: ATE thấp (trái, giữa) và ATE cao (phải)", fontsize=13.5, fontweight="bold", y=1.02)
fig.savefig(OUT / "ch4_quy_dao.png", dpi=150, bbox_inches="tight")
print("saved", OUT / "ch4_quy_dao.png")

src = RES / "table2" / "fig_table2.png"
if src.is_file():
    shutil.copy(src, OUT / "ch4_bang2.png")
    print("copied", OUT / "ch4_bang2.png")
