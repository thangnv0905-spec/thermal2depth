"""Fill the predicted-depth cache of eval_odometry.py for several checkpoints x sequences, one at a time on the GPU.

  python precompute_depth.py --ckpts checkpoints/ft_geo_a/ema_step3000.pt,... --seqs zoom_walking_far,...
"""
import argparse
import sys

import eval_odometry as ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--seqs", required=True)
    a = ap.parse_args()
    for ck in a.ckpts.split(","):
        for s in a.seqs.split(","):
            args = ev.build_parser().parse_args(["--seq", s, "--checkpoint", ck, "--end", "1"])
            seq = ev.core.ThermalSequence(ev.Path(args.root) / s, pose_offset=1)
            cache = ev.Path(args.cache_dir)
            p = ev.Path(ck).resolve()
            if p != (ev.REPO / ev.DEFAULT_CKPT).resolve():
                cache = cache / f"{p.parent.name}_{p.stem}"
            free = ev.shutil.disk_usage(ev.os.path.expanduser("~")).free / 2**30
            if free < 3.0:
                sys.exit(f"only {free:.1f} GB free on disk: stopping before {s}")
            print(f"{ck}  {s}  ({free:.1f} GB free)", flush=True)
            ev.predicted_depths(seq, 0, len(seq), cache, ck, "auto")
    sys.exit(0)


if __name__ == "__main__":
    main()
