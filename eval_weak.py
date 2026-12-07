"""Evaluate one or more checkpoints (optionally with flip test-time augmentation) on chosen sequences.

Example:
    .venv/Scripts/python.exe eval_weak.py --ckpt raw=checkpoints/eff_liq_rat_64/best_model.pt \
        ema=checkpoints/eff_liq_rat_64/best_model_ema.pt --flip --stride 30
The dataset root can be set with --root or the T2D_DATA environment variable.
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base

ROOT = Path(os.environ.get(
    "T2D_DATA", r"C:\kagglehub\datasets\hrkanahin\thermal-to-depth-image-dataset\versions\2\dataset\train"))
WEAK = {
    "test": ["aggresive", "aggresive2", "no_zoom_dark2"],
    "valid": ["room_cold_obj_2", "zoom_sixdof_bright", "no_zoom_dark", "move_back", "random"],
}


def predict(model, x, flip):
    with torch.no_grad():
        out = model(x, decode_all=False)[0]
        p = out[0] if isinstance(out, (list, tuple)) else out
        if flip:
            out2 = model(torch.flip(x, [-1]), decode_all=False)[0]
            p2 = out2[0] if isinstance(out2, (list, tuple)) else out2
            p = 0.5 * (p + torch.flip(p2, [-1]))
    return p.squeeze().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--ckpt", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--flip", action="store_true", help="also evaluate each checkpoint with flip TTA")
    ap.add_argument("--seq_len", type=int, default=5)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--out", type=Path, default=base.ROOT / "eval_weak_out.csv")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        m = base.get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                           temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(dev)
        base.load_checkpoint(m, Path(path), dev)
        models[name] = m.eval()
    configs = [(n, False) for n in models] + ([(n, True) for n in models] if args.flip else [])

    seqs = args.sequences or [s for v in WEAK.values() for s in v]
    split_of = {s: k for k, v in WEAK.items() for s in v}
    rows = []
    for s in seqs:
        th, dp, _, _ = base.pair_by_stem(args.root / s)
        acc = {c: [] for c in configs}
        cache = {}
        for t in range(args.seq_len - 1, len(th), args.stride):
            gt = cv2.resize(np.load(dp[t]).astype(np.float32), (320, 256), interpolation=cv2.INTER_NEAREST)
            valid = (gt > 0) & np.isfinite(gt)
            if valid.sum() < 100:
                continue
            frames = []
            for j in range(t - args.seq_len + 1, t + 1):
                if j not in cache:
                    cache[j] = base.read_thermal_14bit(th[j])
                frames.append(cache[j])
            for j in [k for k in cache if k <= t - args.seq_len]:
                del cache[j]
            x = torch.from_numpy(np.stack(frames))[None, :, None].to(dev)
            for name, flip in configs:
                m = base.compute_depth_metrics(gt, predict(models[name], x, flip), valid)
                acc[(name, flip)].append([m["abs_rel"], m["rmse"], m["delta1"]])
        for (name, flip), v in acc.items():
            a = np.nanmean(np.array(v), axis=0)
            rows.append(dict(split=split_of.get(s, "-"), sequence=s, config=name + ("+flip" if flip else ""),
                             frames=len(v), abs_rel=a[0], rmse=a[1], delta1=a[2]))
            print(f"{s:20s} {rows[-1]['config']:22s} AbsRel {a[0]:.4f}  RMSE {a[1]:.3f}  d1 {a[2]:.4f}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nMean over sequences:")
    for split in sorted({r["split"] for r in rows}):
        for cfg in dict.fromkeys(r["config"] for r in rows):
            r = [x for x in rows if x["split"] == split and x["config"] == cfg]
            print(f"  [{split}] {cfg:22s} AbsRel {np.mean([x['abs_rel'] for x in r]):.4f}  "
                  f"RMSE {np.mean([x['rmse'] for x in r]):.3f}  d1 {np.mean([x['delta1'] for x in r]):.4f}")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
