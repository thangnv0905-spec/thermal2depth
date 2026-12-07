"""Generate depth-prediction images for sequences of the Kaggle thermal-to-depth dataset.

For each selected frame it writes one panel: thermal | GT depth | predicted depth | |error|,
plus the raw prediction as .npy and an overview grid per sequence.

Example:
    .venv/Scripts/python.exe predict_dataset.py --split test --stride 20
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base

DEFAULT_ROOT = Path(
    r"C:\kagglehub\datasets\hrkanahin\thermal-to-depth-image-dataset\versions\2\dataset\train"
)


def thermal_to_u8(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    return (np.clip((img - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def make_panel(thermal, gt, pred, title):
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

    row = np.concatenate([
        label(th, "Thermal"),
        label(gt_vis, f"GT depth [{lo:.2f}-{hi:.2f} m]"),
        label(pred_vis, f"Predicted [{pred.min():.2f}-{pred.max():.2f} m]"),
        label(err_vis, f"|Error| (max {err_hi:.2f} m)"),
    ], axis=1)
    header = np.zeros((26, row.shape[1], 3), np.uint8)
    cv2.putText(header, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([header, row], axis=0)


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
                    default=base.ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model.pt")
    ap.add_argument("--output", type=Path, default=base.ROOT / "predictions_out")
    ap.add_argument("--stride", type=int, default=20, help="save every N-th frame")
    ap.add_argument("--seq_len", type=int, default=5)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--grid", type=int, default=8, help="frames per sequence in the overview image")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base.get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0",
                           sequence=True, temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(device)
    base.load_checkpoint(model, args.checkpoint, device)
    model.eval()

    summary = []
    for name in select_sequences(args.root, args.split, args.sequences):
        seq = args.root / name
        thermal_files, depth_files, _, _ = base.pair_by_stem(seq)
        if not thermal_files:
            print(f"skip {name}: no thermal/depth pairs")
            continue
        out = args.output / name
        (out / "panels").mkdir(parents=True, exist_ok=True)
        (out / "depth_pred").mkdir(parents=True, exist_ok=True)

        cache = {}

        def thermal(i):
            if i not in cache:
                cache[i] = base.read_thermal_14bit(thermal_files[i], args.height, args.width)
                cache.pop(i - args.seq_len - 1, None)
            return cache[i]

        targets = list(range(0, len(thermal_files), args.stride))
        rows, panels = [], []
        with torch.no_grad():
            for t in targets:
                idx = [max(0, j) for j in range(t - args.seq_len + 1, t + 1)]
                x = torch.from_numpy(np.stack([thermal(j) for j in idx])).float()[None, :, None].to(device)
                out_d = model(x, decode_all=False)[0]
                pred = (out_d[0] if isinstance(out_d, (list, tuple)) else out_d).squeeze().cpu().numpy()
                if pred.shape != (args.height, args.width):
                    pred = cv2.resize(pred, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
                gt = cv2.resize(np.load(depth_files[t]).astype(np.float32), (args.width, args.height),
                                interpolation=cv2.INTER_NEAREST)
                m = base.compute_depth_metrics(gt, pred, (gt > 0) & np.isfinite(gt))
                stem = thermal_files[t].stem
                title = (f"{name} | frame {stem} ({t + 1}/{len(thermal_files)}) | "
                         f"AbsRel {m['abs_rel']:.3f}  RMSE {m['rmse']:.3f} m  d1 {m['delta1']:.3f}")
                panel = make_panel(thermal(t), gt, pred, title)
                cv2.imwrite(str(out / "panels" / f"{stem}.png"), panel)
                np.save(out / "depth_pred" / f"{stem}.npy", pred.astype(np.float32))
                panels.append(panel)
                rows.append({"frame": stem, **m})

        with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        pick = np.linspace(0, len(panels) - 1, min(args.grid, len(panels))).round().astype(int)
        overview = np.concatenate([panels[i] for i in pick], axis=0)
        cv2.imwrite(str(args.output / f"overview_{name}.jpg"), overview, [cv2.IMWRITE_JPEG_QUALITY, 90])

        mean = {k: float(np.nanmean([r[k] for r in rows])) for k in ("abs_rel", "rmse", "mae", "delta1")}
        summary.append({"sequence": name, "frames_total": len(thermal_files), "frames_saved": len(rows), **mean})
        print(f"{name}: {len(rows)} panels | AbsRel {mean['abs_rel']:.4f} RMSE {mean['rmse']:.3f} "
              f"d1 {mean['delta1']:.4f}")

    with open(args.output / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print("Saved to", args.output)


if __name__ == "__main__":
    main()
