"""Offline evaluation of depth-based visual odometry (phuong an A) against the VICON poses.

For one sequence: predicted depth (network) or Depth_T (upper bound) -> visual odometry
(ros2_ws/src/thermal_depth_sim/thermal_depth_sim/odometry.py) -> trajectory, compared with poses_T.txt.
VICON samples that jump away from their neighbours (position or orientation) are excluded from the
error, and the odometry starts at the first valid VICON sample.

Examples:
  python eval_odometry.py --seq zoom_hot_obj_dark_move                  # predicted depth, ICP
  python eval_odometry.py --seq zoom_hot_obj_dark_move --depth gt       # upper bound with true depth
  python eval_odometry.py --seq zoom_move_forward --local_map 1 --no_coarse --no_robust \
                          --no_velocity --keep_duplicates --pose_convention body_axes --pose_offset 0
                                                                        # the first version (baseline)

Writes to ~/t2d_out/odom/<seq>_<depth>_<method>[_<tag>]/: traj_est.txt, summary.json, trajectory.png.
Predicted depth is cached in ~/t2d_out/cache/ (float16) so later runs skip the network.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "ros2_ws" / "src" / "thermal_depth_sim"))
from thermal_depth_sim import core, odometry  # noqa: E402

DEFAULT_ROOT = os.environ.get("T2D_DATA", os.path.expanduser("~/datasets/thermal-to-depth/dataset/train"))
H, W = 256, 320
DEFAULT_CKPT = "checkpoints/eff_liq_rat_64/best_model_ema.pt"


def refined_images(seq, start, end, checkpoint, device, batch=16):
    """T-RefNet output (first block of the network) for every frame, in a count-like scale. It is close to the raw
    image with inverted contrast and less noise. Its outermost pixels are padding artefacts: replaced by their neighbours."""
    est = core.DepthEstimator(REPO, checkpoint, device=device, height=H, width=W)
    out = np.empty((end - start, H, W), np.float32)
    for b0 in range(start, end, batch):
        x = np.stack([core.normalize_thermal(seq.read_raw(i), H, W) for i in range(b0, min(b0 + batch, end))])
        with est.torch.no_grad():
            y = est.model.normalize(est.torch.from_numpy(x)[:, None].to(est.device))[:, 0].float().cpu().numpy()
        out[b0 - start:b0 - start + len(y)] = np.pad(y[:, 4:-4, 4:-4], ((0, 0), (4, 4), (4, 4)), mode="edge")
    return out * 10000


def predicted_depths(seq, start, end, cache_dir, checkpoint, device, batch=8):
    cache = Path(cache_dir) / f"{seq.dir.name}_pred_{start}_{end}.npy"
    if cache.is_file():
        print(f"[cache] {cache}")
        return np.load(cache, mmap_mode="r")
    full = Path(cache_dir) / f"{seq.dir.name}_pred_0_{len(seq)}.npy"
    if full.is_file():                                   # a sub-range of a cached full run
        print(f"[cache] {full} [{start}:{end}]")
        return np.load(full, mmap_mode="r")[start:end]
    cache.parent.mkdir(parents=True, exist_ok=True)
    est = core.DepthEstimator(REPO, checkpoint, device=device, height=H, width=W)
    out = np.lib.format.open_memmap(str(cache) + ".tmp.npy", mode="w+", dtype=np.float16, shape=(end - start, H, W))
    t0 = time.time()
    # Same sliding window as DepthEstimator.step (padded with the oldest frame at the start), run in batches.
    from concurrent.futures import ThreadPoolExecutor
    torch, L = est.torch, est.seq_len
    with ThreadPoolExecutor(4) as io:
        frames = list(io.map(lambda i: core.normalize_thermal(seq.read_raw(i), H, W).astype(np.float32),
                             range(start, end)))
    for b0 in range(0, end - start, batch):
        idx = range(b0, min(b0 + batch, end - start))
        x = np.stack([np.stack([frames[max(0, k - L + 1 + t)] for t in range(L)]) for k in idx])
        with torch.no_grad():
            d = est.model(torch.from_numpy(x)[:, :, None].to(est.device), decode_all=False)[0]
        d = (d[0] if isinstance(d, (list, tuple)) else d)[:, 0].float().cpu().numpy()
        out[b0:b0 + len(idx)] = d
        if (b0 // batch + 1) % 50 == 0:
            print(f"  network {b0 + len(idx)}/{end - start}  ({(time.time() - t0) / (b0 + len(idx)) * 1000:.0f} ms/frame)")
    out.flush()
    del out
    os.replace(str(cache) + ".tmp.npy", cache)
    return np.load(cache, mmap_mode="r")


def save_tum(path, frames, poses):
    from scipy.spatial.transform import Rotation
    with open(path, "w") as f:
        f.write("# frame tx ty tz qx qy qz qw\n")
        for fr, T in zip(frames, poses):
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{fr} " + " ".join(f"{v:.6f}" for v in (*T[:3, 3], *q)) + "\n")


def plot(path, title, gt, mask, est, aligned, breaks=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (a, b) in zip(axes, [(0, 2), (0, 1), (2, 1)]):
        names = "xyz"
        ax.plot(gt[mask, a], gt[mask, b], ".", ms=2, color="#1a9850", label="VICON (poses_T.txt)")
        if (~mask).any():
            ax.plot(gt[~mask, a], gt[~mask, b], "x", ms=4, color="#999999", label="VICON jump (excluded)")
        e = est.copy()
        e[list(breaks)] = np.nan                       # no line across a re-anchor
        ax.plot(e[:, a], e[:, b], "-", lw=1.4, color="#d73027", label="odometry (raw)")
        if len(breaks):
            ax.plot(est[list(breaks), a], est[list(breaks), b], "o", ms=4, color="#fdb827", label="re-anchor (gap)")
        else:
            ax.plot(aligned[:, a], aligned[:, b], "--", lw=1.0, color="#fc8d59", label="odometry (rigid-aligned)")
        ax.plot(est[0, a], est[0, b], "ko", ms=6)
        ax.set_xlabel(f"{names[a]} (m)")
        ax.set_ylabel(f"{names[b]} (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="sequence name under --root, or a sequence folder")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--depth", choices=["pred", "gt"], default="pred", help="network depth or Depth_T (upper bound)")
    ap.add_argument("--method", choices=["icp", "rgbd", "features"], default="icp",
                    help="features: corners tracked on the thermal image + depth (feature_odometry.py)")
    ap.add_argument("--track_on", choices=["raw", "refined"], default="raw",
                    help="with --method features: follow corners on the raw thermal image or on the T-RefNet output")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--pose_convention", default="body", choices=sorted(core.POSE_CONVENTIONS))
    ap.add_argument("--pose_offset", type=int, default=1,
                    help="poses_T.txt row k belongs to frame k+offset (1 fits the odometry best)")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--max_corr", type=float, default=0.08)
    ap.add_argument("--coarse_corr", type=float, default=0.25)
    ap.add_argument("--max_depth", type=float, default=5.0)
    ap.add_argument("--kf_trans", type=float, default=0.4)
    ap.add_argument("--kf_rot", type=float, default=5.0)
    ap.add_argument("--local_map", type=int, default=3, help="keyframes in the local map (1 = frame-to-keyframe)")
    ap.add_argument("--min_fitness", type=float, default=0.3)
    ap.add_argument("--max_step_trans", type=float, default=0.15, help="largest accepted motion per frame (m)")
    ap.add_argument("--max_step_rot", type=float, default=10.0, help="largest accepted rotation per frame (deg)")
    ap.add_argument("--select", action="store_true",
                    help="also run plain frame-to-keyframe ICP each frame and keep the better fit on the local map")
    ap.add_argument("--select_margin", type=float, default=0.02)
    ap.add_argument("--max_fail", type=int, default=3)
    ap.add_argument("--no_coarse", action="store_true")
    ap.add_argument("--no_robust", action="store_true")
    ap.add_argument("--no_velocity", action="store_true")
    ap.add_argument("--keep_duplicates", action="store_true", help="register repeated thermal frames too")
    ap.add_argument("--loop", action="store_true", help="pose graph with ICP loop closures on the keyframes")
    ap.add_argument("--loop_radius", type=float, default=1.5)
    ap.add_argument("--loop_fitness", type=float, default=0.5)
    ap.add_argument("--reanchor", action="store_true",
                    help="reset the odometry to VICON after every recording gap (dropped frames / VICON lost) "
                         "and score each continuous segment separately")
    ap.add_argument("--online", action="store_true",
                    help="with --loop or --method features: score the causal (online) poses instead of the final optimised trajectory")
    ap.add_argument("--checkpoint", default=str(REPO / DEFAULT_CKPT))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache_dir", default=os.path.expanduser("~/t2d_out/cache"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="", help="suffix of the output folder")
    ap.add_argument("--no_plot", action="store_true")
    return ap


def run(args, verbose=True):
    seq_dir = Path(args.seq) if Path(args.seq).is_dir() else Path(args.root) / args.seq
    seq = core.ThermalSequence(seq_dir, pose_offset=args.pose_offset, pose_convention=args.pose_convention)
    if seq.poses is None:
        sys.exit(f"{seq_dir.name} has no poses_T.txt: nothing to compare the odometry with.")
    start, end = args.start, (len(seq) if args.end < 0 else min(args.end, len(seq)))
    K = core.scale_intrinsics(seq.K, (seq.height, seq.width), (H, W))

    cache_dir = Path(args.cache_dir)
    ck = Path(args.checkpoint).resolve()
    if ck != (REPO / DEFAULT_CKPT).resolve():               # every other checkpoint gets its own cache
        cache_dir = cache_dir / f"{ck.parent.name}_{ck.stem}"
    depths = predicted_depths(seq, start, end, cache_dir, args.checkpoint, args.device) if args.depth == "pred" else None

    refined = (refined_images(seq, start, end, args.checkpoint, args.device)
               if args.method == "features" and args.track_on == "refined" else None)
    gt_T = np.array([seq.pose(i) for i in range(start, end)])
    gt_pos = gt_T[:, :3, 3]
    mask = odometry.valid_gt_mask(gt_pos, rotations=gt_T[:, :3, :3])
    first = int(np.argmax(mask))                      # start at the first valid VICON sample
    if args.method == "features":
        if args.loop:
            sys.exit("--loop works with icp / rgbd only")
        from thermal_depth_sim.feature_odometry import FeatureOdometry
        odo = FeatureOdometry(K, H, W)
    else:
        odo = odometry.DepthOdometry(K, H, W, method=args.method, voxel=args.voxel, max_corr=args.max_corr,
                                 max_depth=args.max_depth, kf_trans=args.kf_trans, kf_rot_deg=args.kf_rot,
                                 min_fitness=args.min_fitness, use_velocity=not args.no_velocity,
                                 max_step_trans=args.max_step_trans, max_step_rot_deg=args.max_step_rot,
                                 local_map_kf=args.local_map, coarse=not args.no_coarse,
                                 coarse_corr=args.coarse_corr, robust=not args.no_robust,
                                 max_fail=args.max_fail, select=args.select, select_margin=args.select_margin)
    tracker = odometry.LoopClosure(odo, radius=args.loop_radius, min_fitness=args.loop_fitness) if args.loop else odo
    tracker.reset(gt_T[first])
    gaps = odometry.detect_gaps(gt_T, mask)
    anchors = set(a for _, a in gaps if a > first) if args.reanchor else set()
    poses = [gt_T[first]] * first
    prev_raw = None
    t0 = time.time()
    for k in range(first, end - start):
        i = start + k
        raw = seq.read_raw(i)
        dup = (not args.keep_duplicates) and odometry.is_duplicate(raw, prev_raw)
        prev_raw = raw
        if depths is not None:
            depth = np.asarray(depths[k], dtype=np.float32)
        else:
            depth = seq.read_gt(i)
            if depth.shape != (H, W):
                depth = core.cv2.resize(depth, (W, H), interpolation=core.cv2.INTER_NEAREST)
        intensity = core.normalize_thermal(raw, H, W) if args.method != "icp" else None
        if refined is not None:
            intensity = refined[k]
        if k in anchors:
            tracker.reset(gt_T[k])                    # new continuous segment: start again from VICON
            dup = False
        r = tracker.step(depth, intensity, duplicate=dup)
        poses.append(r["pose"])
        if verbose and (k + 1) % 500 == 0:
            print(f"  odometry {k + 1}/{end - start}  ({(time.time() - t0) / (k + 1 - first) * 1000:.1f} ms/frame, "
                  f"lost {odo.n_fail}, keyframes {odo.n_kf}, duplicates {odo.n_dup})")
    odo_ms = (time.time() - t0) / max(1, end - start - first) * 1000
    poses = np.array(poses)
    if args.loop and not args.online:
        poses[first:] = tracker.final_trajectory()
    if args.method == "features" and not args.online and not args.reanchor:
        poses[first:] = odo.final_trajectory()        # with the corrections found when a place is seen again
    est_pos = poses[:, :3, 3]

    eval_mask = mask.copy()
    eval_mask[:first] = False
    err = odometry.trajectory_errors(est_pos, gt_pos, eval_mask, est_T=poses, gt_T=gt_T)
    aligned = (err.pop("align_R") @ est_pos.T).T + err.pop("align_t")
    segs, seg_agg = odometry.segment_errors(poses, gt_T, eval_mask, gaps, first)

    name = f"{seq.dir.name}_{args.depth}_{args.method}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.out) if args.out else Path(os.path.expanduser("~/t2d_out/odom")) / name
    out.mkdir(parents=True, exist_ok=True)
    save_tum(out / "traj_est.txt", seq.stems[start:end], poses)
    summary = {"sequence": seq.dir.name, "depth": args.depth, "method": args.method, "start": start, "end": end,
               "first_valid": first, "vicon_jumps_excluded": int((~mask).sum()),
               "duplicates_held": int(odo.n_dup), "tracking_lost": int(odo.n_fail),
               "keyframes": int(odo.n_kf), "selector_alt": int(getattr(odo, "n_alt", 0)), "loop_closures": int(getattr(tracker, "n_loops", 0)), "odometry_ms_per_frame": round(odo_ms, 1),
               "recording_gaps": len(gaps), "reanchored": bool(args.reanchor),
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in err.items()},
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in seg_agg.items()}}
    summary["drift_pct_of_path"] = round(100 * err["ate_raw_final"] / max(err["gt_length"], 1e-6), 1)
    summary["config"] = {k: v for k, v in vars(args).items() if k not in ("seq", "root", "checkpoint", "cache_dir", "out")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "segments.json").write_text(json.dumps(segs, indent=1))
    if not args.no_plot:
        title = (f"{seq.dir.name}  |  depth={args.depth}  method={args.method}  |  "
                 f"ATE raw {err['ate_raw_rmse']:.2f} m, aligned {err['ate_aligned_rmse']:.2f} m  |  "
                 f"path GT {err['gt_length']:.1f} m / est {err['est_length']:.1f} m")
        breaks = sorted(anchors)
        if args.reanchor:
            title += f"  |  {len(breaks)} re-anchors, segment drift {seg_agg.get('seg_drift_pct', float('nan')):.1f} %"
        plot(out / "trajectory.png", title, gt_pos, eval_mask, est_pos, aligned, breaks)
    if verbose:
        print(json.dumps(summary, indent=2))
        print(f"-> {out}")
    return summary


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
