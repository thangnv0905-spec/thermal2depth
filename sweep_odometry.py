"""Run eval_odometry over several sequences x configurations in parallel and print a comparison.

Each configuration is a string of eval_odometry.py options; predicted depth must already be cached
(run eval_odometry.py once per sequence first).

Example:
  python sweep_odometry.py --seqs zoom_hot_obj_dark_move,zoom_walking_far --depth pred \
      --config "base=--local_map 1 --no_coarse --no_robust --no_velocity --keep_duplicates" \
      --config "new="
"""
import argparse
import json
import os
import shlex
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")


def _job(seq, depth, name, opts):
    import eval_odometry as ev
    args = ev.build_parser().parse_args(["--seq", seq, "--depth", depth, "--tag", name, "--no_plot", *shlex.split(opts)])
    return seq, name, ev.run(args, verbose=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--depth", default="pred")
    ap.add_argument("--config", action="append", required=True, help="name=options")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save", default=None, help="write all summaries to this JSON file")
    args = ap.parse_args()
    seqs = args.seqs.split(",")
    configs = [c.split("=", 1) for c in args.config]
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(_job, s, args.depth, n, o) for n, o in configs for s in seqs]
        for f in as_completed(futs):
            s, n, r = f.result()
            results[(s, n)] = r
            print(f"  done {n:12s} {s:24s} drift {r['drift_pct_of_path']:5.1f} %  ATE {r['ate_raw_rmse']:.2f} m  "
                  f"seg drift {r.get('seg_drift_pct', float('nan')):5.1f} %  seg ATE {r.get('seg_ate_rmse', float('nan')):.2f} m  "
                  f"{r['odometry_ms_per_frame']:.0f} ms", flush=True)
    cols = ["ate_raw_rmse", "drift_pct_of_path", "seg_ate_rmse", "seg_drift_pct", "seg_drift_median_pct",
            "segments", "rpe50_trans", "rpe50_rot_deg", "tracking_lost", "odometry_ms_per_frame"]
    print(f"\n{'config':12s} {'seq':24s} " + " ".join(f"{c[:12]:>12s}" for c in cols))
    for n, _ in configs:
        for s in seqs:
            r = results[(s, n)]
            print(f"{n:12s} {s:24s} " + " ".join(f"{r.get(c, float('nan')):12.3f}" for c in cols))
        mean = [np.mean([results[(s, n)].get(c, np.nan) for s in seqs]) for c in cols]
        print(f"{n:12s} {'MEAN':24s} " + " ".join(f"{v:12.3f}" for v in mean) + "\n")
    if args.save:
        with open(args.save, "w") as f:
            json.dump({f"{n}|{s}": r for (s, n), r in results.items()}, f, indent=1)


if __name__ == "__main__":
    main()
