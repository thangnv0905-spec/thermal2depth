"""Generate depth-prediction images for sequences of the Kaggle thermal-to-depth dataset.

For each selected frame it writes one panel: thermal | GT depth | predicted depth | |error|,
plus the raw prediction as float32 .npy (metres) and an overview grid per sequence.
With --save_refined it also saves the T-RefNet (PreNormalizeNet) output and adds it to the panel:
  <seq>/refined/<frame>.png           exactly like the author's results/*/thermal_prenorm (value*255, grey)
  <seq>/refined_stretched/<frame>.png same image with a 2-98 % contrast stretch (easier to see)

Examples:
    .venv/Scripts/python.exe predict_dataset.py --split test --stride 20
    .venv/Scripts/python.exe predict_dataset.py --split all --stride 20
    python predict_dataset.py --root ~/datasets/thermal-to-depth/dataset/train --sequences room1
The dataset root can also be set with the T2D_DATA environment variable.
"""
import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base

DEFAULT_ROOT = Path(os.environ.get(
    "T2D_DATA", r"C:\kagglehub\datasets\hrkanahin\thermal-to-depth-image-dataset\versions\2\dataset\train"))


def thermal_to_u8(img, lo_pct=1.0, hi_pct=99.0):
    lo, hi = np.percentile(img, lo_pct), np.percentile(img, hi_pct)
    return (np.clip((img - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def refined_to_u8(refined):
    """Same conversion as liquid_network/test.py save_gray01 (thermal_prenorm in the author's results)."""
    return (np.clip(refined, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_panel(thermal, gt, pred, title, refined=None):
    valid = np.isfinite(gt) & (gt > 0)
    vals = gt[valid] if valid.any() else pred.ravel()
    lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    hi = max(hi, lo + 1e-6)

    th = cv2.cvtColor(thermal_to_u8(thermal), cv2.COLOR_GRAY2BGR)
    gt_vis = base.colorize_with_range(np.maximum(gt, 0), lo, hi)
    gt_vis[~valid] = 0
    pred_vis = base.colorize_with_range(np.maximum(pred, 0), lo, hi)

    err = np.abs(gt - pred)
    err[~valid] = 0
    err_hi = max(float(np.percentile(err[valid], 98)) if valid.any() else 1.0, 1e-6)
    err_vis = cv2.applyColorMap((np.clip(err / err_hi, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    err_vis[~valid] = 0

    cols = [label(th, "Thermal")]
    if refined is not None:
        ref = cv2.cvtColor(thermal_to_u8(refined, 2, 98), cv2.COLOR_GRAY2BGR)
        cols.append(label(ref, f"T-RefNet [{refined.min():.2f}-{refined.max():.2f}]"))
    row = np.concatenate(cols + [
        label(gt_vis, f"GT depth [{lo:.2f}-{hi:.2f} m]"),
        label(pred_vis, f"Predicted [{pred.min():.2f}-{pred.max():.2f} m]"),
        label(err_vis, f"|Error| (max {err_hi:.2f} m)"),
    ], axis=1)
    header = np.zeros((26, row.shape[1], 3), np.uint8)
    cv2.putText(header, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, row], axis=0)


def split_lookup(root):
    """sequence -> 'test' / 'valid' / 'train' (test wins when a sequence is listed twice)."""
    out = {}
    for split in ("train", "valid", "test"):
        f = root / f"{split}.txt"
        if f.is_file():
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    out[line.strip().split("/")[0]] = split
    return out


def select_sequences(root, split, names):
    if names:
        return names
    if split == "all":
        return [p.parent.name for p in sorted(root.glob("*/Thermal")) if (p.parent / "Depth_T").is_dir()]
    lines = (root / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()
    return list(dict.fromkeys(l.strip().split("/")[0] for l in lines if l.strip()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--split", default="test", help="test | train | valid | test_indoor | all")
    ap.add_argument("--sequences", nargs="*", default=None, help="explicit sequence names (overrides --split)")
    ap.add_argument("--checkpoint", type=Path,
                    default=base.ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt")
    ap.add_argument("--temporal_ch", type=int, default=128)
    ap.add_argument("--liquid_hidden", type=int, default=64)
    ap.add_argument("--output", type=Path, default=base.ROOT / "predictions_out")
    ap.add_argument("--stride", type=int, default=20, help="save every N-th frame")
    ap.add_argument("--seq_len", type=int, default=5)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--batch_size", type=int, default=8, help="windows per forward pass")
    ap.add_argument("--grid", type=int, default=8, help="frames per sequence in the overview image")
    ap.add_argument("--panel_format", choices=["jpg", "png"], default="jpg",
                    help="jpg is ~4x smaller; use png for lossless panels")
    ap.add_argument("--no_npy", action="store_true", help="do not save the float32 depth predictions")
    ap.add_argument("--save_refined", action="store_true",
                    help="save the T-RefNet output (refined/, refined_stretched/) and add it to the panels")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base.get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                           temporal_ch=args.temporal_ch, use_prenorm=True,
                           liquid_hidden=args.liquid_hidden).to(device)
    base.load_checkpoint(model, args.checkpoint, device)
    model.eval()
    print(f"Device: {device} | checkpoint: {args.checkpoint}")

    splits = split_lookup(args.root)
    img_params = [cv2.IMWRITE_JPEG_QUALITY, 90] if args.panel_format == "jpg" else []
    summary = []
    for name in select_sequences(args.root, args.split, args.sequences):
        t_start = time.time()
        thermal_files, depth_files, _, _ = base.pair_by_stem(args.root / name)
        if not thermal_files:
            print(f"skip {name}: no thermal/depth pairs")
            continue
        out = args.output / name
        (out / "panels").mkdir(parents=True, exist_ok=True)
        if not args.no_npy:
            (out / "depth_pred").mkdir(parents=True, exist_ok=True)
        if args.save_refined:
            (out / "refined").mkdir(parents=True, exist_ok=True)
            (out / "refined_stretched").mkdir(parents=True, exist_ok=True)

        targets = list(range(0, len(thermal_files), args.stride))
        grid_pick = set(np.linspace(0, len(targets) - 1, min(args.grid, len(targets))).round().astype(int).tolist())
        rows, grid_panels = [], []

        def window(t):
            return [max(0, j) for j in range(t - args.seq_len + 1, t + 1)]

        with torch.no_grad():
            for b in range(0, len(targets), args.batch_size):
                batch_t = targets[b:b + args.batch_size]
                # Read only the frames this batch needs; nothing is cached across batches.
                needed = sorted({j for t in batch_t for j in window(t)})
                frames = {j: base.read_thermal_14bit(thermal_files[j], args.height, args.width) for j in needed}
                x = torch.from_numpy(np.stack([np.stack([frames[j] for j in window(t)]) for t in batch_t]))
                out_d, refined_t = model(x[:, :, None].float().to(device), decode_all=False)[:2]
                preds = (out_d[0] if isinstance(out_d, (list, tuple)) else out_d).squeeze(1).cpu().numpy()
                refined_all = refined_t.squeeze(1).float().cpu().numpy()  # T-RefNet output of each last frame

                for k, t in enumerate(batch_t):
                    pred = preds[k]
                    if pred.shape != (args.height, args.width):
                        pred = cv2.resize(pred, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
                    gt = cv2.resize(np.load(depth_files[t]).astype(np.float32), (args.width, args.height),
                                    interpolation=cv2.INTER_NEAREST)
                    m = base.compute_depth_metrics(gt, pred, (gt > 0) & np.isfinite(gt))
                    stem = thermal_files[t].stem
                    title = (f"{name} | frame {stem} ({t + 1}/{len(thermal_files)}) | "
                             f"AbsRel {m['abs_rel']:.3f}  RMSE {m['rmse']:.3f} m  d1 {m['delta1']:.3f}")
                    refined = refined_all[k] if args.save_refined else None
                    if refined is not None:
                        cv2.imwrite(str(out / "refined" / f"{stem}.png"), refined_to_u8(refined))
                        cv2.imwrite(str(out / "refined_stretched" / f"{stem}.png"), thermal_to_u8(refined, 2, 98))
                    panel = make_panel(frames[t], gt, pred, title, refined)
                    cv2.imwrite(str(out / "panels" / f"{stem}.{args.panel_format}"), panel, img_params)
                    if not args.no_npy:
                        np.save(out / "depth_pred" / f"{stem}.npy", pred.astype(np.float32))
                    if b + k in grid_pick:
                        grid_panels.append(panel)
                    rows.append({"frame": stem, **m})

        with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        cv2.imwrite(str(args.output / f"overview_{name}.jpg"), np.concatenate(grid_panels, axis=0),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

        mean = {k: float(np.nanmean([r[k] for r in rows])) for k in ("abs_rel", "rmse", "mae", "delta1")}
        summary.append({"sequence": name, "split": splits.get(name, "-"), "frames_total": len(thermal_files),
                        "frames_saved": len(rows), **mean})
        print(f"{name:26s} [{splits.get(name, '-'):5s}] {len(rows):4d} panels | AbsRel {mean['abs_rel']:.4f} "
              f"RMSE {mean['rmse']:.3f} d1 {mean['delta1']:.4f} | {time.time() - t_start:.0f}s", flush=True)

    with open(args.output / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("\nMean over sequences:")
    for split in sorted({s["split"] for s in summary}):
        part = [s for s in summary if s["split"] == split]
        print(f"  {split:6s} ({len(part):2d} seq) AbsRel {np.mean([s['abs_rel'] for s in part]):.4f} "
              f"RMSE {np.mean([s['rmse'] for s in part]):.3f} d1 {np.mean([s['delta1'] for s in part]):.4f}")
    print("Saved to", args.output)


if __name__ == "__main__":
    main()
