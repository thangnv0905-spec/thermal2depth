"""One figure per sequence, laid out like Fig. 6-8 of the paper (arXiv 2603.14998): scene, trajectory, X/Y/Z position over
time and absolute error per axis with its mean (ME). Green = ground truth, red = network depth + corners
tracked on the thermal image.

  python sim_room/paper_figure.py ~/datasets/sim_dataset/01_sang_di_thang_a --tag set_sim     # after evaluate.py --tag set_sim
Writes ~/t2d_out/sim_room/<tag>/paper_<name>.png and prints the mean errors.

No alignment: the estimate starts at the true first pose and is compared as it is.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ros2_ws/src/thermal_depth_sim")]
from thermal_depth_sim import core  # noqa: E402

GT, EST, ME = "#12a038", "#e0262b", "#7a7a7a"


def figure(seq_dir, tag):
    d = Path(seq_dir).expanduser()
    fps = json.loads((d / "scene.json").read_text()).get("fps", 15.0)
    out = Path("~/t2d_out/sim_room").expanduser() / tag
    seq = core.ThermalSequence(d, pose_offset=1)
    G = np.array([seq.pose(i)[:3, 3] for i in range(len(seq))])
    E = np.loadtxt(out / f"{d.name}_pred" / "traj_est.txt")[:, 1:4]
    n = min(len(G), len(E))
    G, E, t = G[:n], E[:n], np.arange(n) / fps
    err = np.abs(E - G)
    eu = np.linalg.norm(E - G, axis=1)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 10.2))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.35, 1, 1], hspace=.38, wspace=.9)
    ax = fig.add_subplot(gs[0, :2])
    ax.imshow(core.to_u8_percentile(seq.read_raw(n // 4).astype(np.float32)), cmap="gray")
    ax.set_title("(a) Ảnh camera nhiệt")
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 2:])
    ax.plot(G[:, 0], G[:, 1], color=GT, lw=1.6, label="Groundtruth")
    ax.plot(E[:, 0], E[:, 1], color=EST, lw=1.2, label="Mạng (ảnh nhiệt)")
    ax.plot(*G[0, :2], "ko", ms=5)
    ax.set(title="(b) Quỹ đạo nhìn từ trên", xlabel="X (m)", ylabel="Y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.25)
    ax.legend(frameon=False, loc="upper right")
    for i, a in enumerate("XYZ"):
        ax = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
        ax.plot(t, G[:, i], color=GT, lw=1.5)
        ax.plot(t, E[:, i], color=EST, lw=1.1)
        lo, hi = min(G[:, i].min(), E[:, i].min()), max(G[:, i].max(), E[:, i].max())
        c, h = (lo + hi) / 2, max(hi - lo, 1.0) * .55         # at least 1 m high, so flat axes are not blown up
        ax.set(title=f"({'cde'[i]}) Vị trí {a}", xlabel="Thời gian (s)", ylabel="Vị trí (m)" if i == 0 else "", ylim=(c - h, c + h))
        ax.grid(alpha=.25)
        ax = fig.add_subplot(gs[2, 2 * i:2 * i + 2])
        ax.plot(t, err[:, i], color=EST, lw=1.0)
        m = err[:, i].mean()
        ax.axhline(m, color=ME, ls="--", lw=1.2)
        ax.set(title=f"({'fgh'[i]}) Sai số {a}, trung bình {m:.3f} m", xlabel="Thời gian (s)", ylabel="Sai số (m)" if i == 0 else "")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
    L = np.linalg.norm(np.diff(G, axis=0), axis=1).sum()
    fig.suptitle(f"{d.name}: quãng đường {L:.0f} m, {n} frame, sai số trung bình {eu.mean():.2f} m", y=.955, fontsize=13)
    fig.savefig(out / f"paper_{d.name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"{d.name:26s} ME x {err[:, 0].mean():.3f}  y {err[:, 1].mean():.3f}  z {err[:, 2].mean():.3f}  | Euclidean {eu.mean():.3f} m over {L:.0f} m -> {out / f'paper_{d.name}.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqs", nargs="+")
    ap.add_argument("--tag", default="sim")
    a = ap.parse_args()
    for s in a.seqs:
        figure(s, a.tag)
