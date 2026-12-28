"""Compare the network trajectory (red) with the ground truth (green) on recorded simulation sequences.

  python sim_room/evaluate.py circle line            # sequences under ~/datasets/sim_room
  python sim_room/evaluate.py circle --checkpoint checkpoints/eff_liq_rat_64/best_model_ema.pt --tag base

Same odometry as the ROS node (odometry.py). Writes ~/t2d_out/sim_room/<tag>/trajectories.png and results.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
import eval_odometry as E  # noqa: E402
from thermal_depth_sim import core  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqs", nargs="+")
    ap.add_argument("--root", default="~/datasets/sim_room")
    ap.add_argument("--checkpoint", default=str(HERE.parent / "checkpoints/ft_sim/best.pt"))
    ap.add_argument("--tag", default="sim")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--track_on", default="raw", choices=["raw", "refined"], help="follow corners on the raw image or on the T-RefNet output")
    ap.add_argument("--no_icp", action="store_true", help="skip the (slow) ICP comparison")
    a = ap.parse_args()
    out = Path("~/t2d_out/sim_room").expanduser() / a.tag
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(a.seqs)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.4), squeeze=False)
    rows = []
    for ax, name in zip(axes[0], a.seqs):
        d = Path(a.root).expanduser() / name
        seq = core.ThermalSequence(d, pose_offset=1)
        G = np.array([seq.pose(i)[:3, 3] for i in range(len(seq))])
        ax.plot(G[:, 0], G[:, 1], color="#1a9850", lw=3.5, label="ground truth")
        row = {"sequence": name}
        # features = corners tracked on the thermal image + depth; icp = shape of the depth only
        for key, depth, method, col, lw, lab in (("gt_icp", "gt", "icp", "#888888", 1.0, "ICP + exact depth"),
                                                 ("pred_icp", "pred", "icp", "#fdae61", 1.0, "network + ICP"),
                                                 ("gt", "gt", "features", "#4575b4", 1.0, "features + exact depth"),
                                                 ("pred", "pred", "features", "#e31a1c", 1.8, "network + features")):
            if a.no_icp and method == "icp":
                row[f"mean_{key}"] = float("nan")
                continue
            args = E.build_parser().parse_args(["--seq", str(d), "--depth", depth, "--method", method, "--track_on", a.track_on, "--checkpoint", a.checkpoint,
                                                "--device", a.device, "--cache_dir", str(d / "cache"), "--out", str(out / f"{name}_{key}"), "--no_plot"])
            s = E.run(args, verbose=False)
            P = np.loadtxt(out / f"{name}_{key}" / "traj_est.txt")[:, 1:4]
            mean = float(np.linalg.norm(P - G, axis=1).mean())
            ax.plot(P[:, 0], P[:, 1], color=col, lw=lw, label=f"{lab}: mean error {mean:.2f} m")
            row.update({f"mean_{key}": mean, f"ate_{key}": s["ate_raw_rmse"], f"end_{key}": s["ate_raw_final"],
                        "length": s["gt_length"], f"lost_{key}": s["tracking_lost"]})
        ck = Path(a.checkpoint).resolve()
        c = d / "cache"
        if ck != (E.REPO / E.DEFAULT_CKPT).resolve():
            c = c / f"{ck.parent.name}_{ck.stem}"
        pred = np.load(c / f"{name}_pred_0_{len(seq)}.npy", mmap_mode="r")
        row["abs_rel"] = float(np.mean([core.depth_metrics(seq.read_gt(i), pred[i].astype(np.float32))["abs_rel"] for i in range(0, len(seq), 5)]))
        rows.append(row)
        print("{sequence:10s} {length:5.1f} m | AbsRel {abs_rel:.3f} | mean error: network + features {mean_pred:.2f} m (end {end_pred:.2f}, lost {lost_pred}) | "
              "network + ICP {mean_pred_icp:.2f} | exact depth: features {mean_gt:.2f}, ICP {mean_gt_icp:.3f}".format(**row), flush=True)
        ax.plot(G[0, 0], G[0, 1], "ko", ms=7)
        ax.set(title=f"{name} ({row['length']:.1f} m, AbsRel {row['abs_rel']:.3f})", xlabel="x (m)", ylabel="y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "trajectories.png", dpi=110)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print("->", out / "trajectories.png")


if __name__ == "__main__":
    main()
