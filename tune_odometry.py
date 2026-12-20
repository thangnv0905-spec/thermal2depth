"""Tune the odometry parameters on the TRAIN sequences only (coordinate descent), never on valid/test.

Every candidate is scored with re-anchoring (one score per continuous segment, so recording gaps do
not decide the result):  score = mean over sequences of  seg_ate_rmse + 0.02 * seg_drift_pct.
One parameter is varied at a time around the current best; the best value is kept and the next
parameter is tried, for --rounds passes. Results go to --save (JSON) as the search runs.

Example:
  python tune_odometry.py --base="--reanchor --select" --save ~/t2d_out/tune.json
Then check the chosen options once on valid/test with sweep_odometry.py.
"""
import argparse
import json
import os
import shlex
from concurrent.futures import ProcessPoolExecutor

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")

TRAIN = ["zoom_hot_obj_dark_move", "zoom_walking_far", "no_zoom_dim", "zoom_move_forward"]
GRID = {
    "max_corr": [0.05, 0.08, 0.12],
    "voxel": [0.04, 0.05, 0.07],
    "coarse_corr": [0.15, 0.25, 0.4],
    "max_depth": [4.0, 5.0, 7.0],
    "kf_trans": [0.15, 0.25, 0.4],
    "kf_rot": [5.0, 10.0, 15.0],
    "min_fitness": [0.2, 0.3, 0.45],
    "local_map": [2, 3, 5],
}
DEFAULT = {"max_corr": 0.08, "voxel": 0.05, "coarse_corr": 0.25, "max_depth": 5.0, "kf_trans": 0.4,
           "kf_rot": 5.0, "min_fitness": 0.3, "local_map": 3}


def _job(seq, opts):
    import eval_odometry as ev
    args = ev.build_parser().parse_args(["--seq", seq, "--depth", "pred", "--tag", "tune", "--no_plot",
                                         *shlex.split(opts)])
    r = ev.run(args, verbose=False)
    return r["seg_ate_rmse"], r["seg_drift_pct"]


def opts_of(params, base):
    return base + " " + " ".join(f"--{k} {v}" for k, v in params.items())


def score(pool, params, base, cache):
    key = json.dumps(params, sort_keys=True)
    if key not in cache:
        res = list(pool.map(_job, TRAIN, [opts_of(params, base)] * len(TRAIN)))
        ate = float(np.mean([a for a, _ in res]))
        drift = float(np.mean([d for _, d in res]))
        cache[key] = {"params": params, "seg_ate": ate, "seg_drift": drift, "score": ate + 0.02 * drift,
                      "per_seq": dict(zip(TRAIN, res))}
        print(f"  {cache[key]['score']:.4f}  ATE {ate:.3f} m  drift {drift:5.2f} %  {params}", flush=True)
    return cache[key]["score"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="--reanchor", help="options shared by every run")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save", default=os.path.expanduser("~/t2d_out/tune.json"))
    args = ap.parse_args()
    cache = {}
    best = dict(DEFAULT)
    with ProcessPoolExecutor(args.workers) as pool:
        best_s = score(pool, best, args.base, cache)
        for rnd in range(args.rounds):
            changed = False
            for name, values in GRID.items():
                for v in values:
                    cand = {**best, name: v}
                    s = score(pool, cand, args.base, cache)
                    if s < best_s - 1e-4:
                        best, best_s, changed = cand, s, True
                        print(f"[round {rnd + 1}] {name} = {v}  -> best {best_s:.4f}", flush=True)
                with open(args.save, "w") as f:
                    json.dump({"base": args.base, "best": best, "best_score": best_s,
                               "all": list(cache.values())}, f, indent=1)
            if not changed:
                break
    print(f"\nBEST {best_s:.4f}: {opts_of(best, args.base)}")


if __name__ == "__main__":
    main()
