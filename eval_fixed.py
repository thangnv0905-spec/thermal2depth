import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def list_sequence(sequence_dir):
    thermal_dir = sequence_dir / "Thermal"
    depth_dir = sequence_dir / "Depth_T"
    thermals = sorted(
        [p for p in thermal_dir.iterdir() if p.suffix.lower() in base.IMAGE_EXTS],
        key=natural_key,
    )
    depths = sorted(depth_dir.glob("*.npy"), key=natural_key)
    if len(thermals) != len(depths):
        raise RuntimeError(f"Thermal/Depth_T mismatch: {len(thermals)} vs {len(depths)}")
    for t, d in zip(thermals, depths):
        if t.stem != d.stem:
            raise RuntimeError(f"Name mismatch: {t.name} vs {d.name}")
    return thermals, depths


def window_indices(target, seq_len, stride):
    idx = [target - k * stride for k in range(seq_len - 1, -1, -1)]
    return [max(0, i) for i in idx]


def build_model(checkpoint, device, temporal_ch, liquid_hidden, encoder):
    model = base.get_model(
        pretrained=False,
        num_channel=1,
        encoder_variant=encoder,
        sequence=True,
        temporal_ch=temporal_ch,
        use_prenorm=True,
        liquid_hidden=liquid_hidden,
    ).to(device)
    base.load_checkpoint(model, Path(checkpoint), device)
    model.eval()
    return model


def predict(model, device, frames, indices, height, width):
    seq = np.stack([frames(i) for i in indices], axis=0)
    tensor = torch.from_numpy(seq).float().unsqueeze(0).unsqueeze(2).to(device)
    with torch.no_grad():
        out = model(tensor, decode_all=False)[0]
    if isinstance(out, (list, tuple)):
        out = out[0]
    pred = out.squeeze().detach().cpu().numpy().astype(np.float32)
    if pred.shape != (height, width):
        pred = cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)
    return pred


def median_scale(gt, pred, mask):
    valid = mask & (pred > 0) & np.isfinite(pred)
    if valid.sum() == 0:
        return pred
    return pred * (np.median(gt[valid]) / np.median(pred[valid]))


def run_config(model, device, thermals, depths, args, stride, pstretch, clahe):
    cache = {}

    def frames(i):
        if i not in cache:
            cache[i] = base.read_thermal_14bit(
                thermals[i],
                height=args.height,
                width=args.width,
                use_percentile_stretch=pstretch,
                use_clahe=clahe,
            )
        return cache[i]

    total = len(thermals)
    first = (args.seq_len - 1) * stride
    targets = list(range(first, total, args.frame_step))
    if args.num_frames > 0:
        targets = targets[: args.num_frames]

    raw_rows = []
    scaled_rows = []
    for target in targets:
        gt = np.load(str(depths[target])).astype(np.float32)
        gt = cv2.resize(gt, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
        mask = (gt > 0) & np.isfinite(gt)
        if args.max_depth > 0:
            mask &= gt <= args.max_depth

        pred = predict(
            model, device, frames, window_indices(target, args.seq_len, stride),
            args.height, args.width,
        )
        raw_rows.append(base.compute_depth_metrics(gt, pred, mask))
        scaled_rows.append(base.compute_depth_metrics(gt, median_scale(gt, pred, mask), mask))

    return raw_rows, scaled_rows


def summarize(rows):
    keys = ["abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"]
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument("--checkpoint", default=str(base.ROOT / "checkpoints" / "best_model_ema.pt"))
    parser.add_argument("--encoder", default="efficientnet_b0")
    parser.add_argument("--temporal_ch", type=int, default=32)
    parser.add_argument("--liquid_hidden", type=int, default=64)
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--num_frames", type=int, default=60)
    parser.add_argument("--frame_step", type=int, default=1)
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--pstretch", action="store_true")
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--csv", default=str(base.ROOT / "eval_fixed_results.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequence_dir = Path(args.sequence_dir)
    thermals, depths = list_sequence(sequence_dir)
    print(f"Device: {device} | frames: {len(thermals)} | first files: {[p.name for p in thermals[:5]]}")

    model = build_model(args.checkpoint, device, args.temporal_ch, args.liquid_hidden, args.encoder)

    if args.sweep:
        configs = [
            (stride, ps, cl)
            for stride in (1, 3)
            for ps, cl in ((False, False), (True, False), (False, True))
        ]
    else:
        configs = [(args.stride, args.pstretch, args.clahe)]

    header = ["stride", "pstretch", "clahe", "mode", "abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"]
    table = []
    for stride, ps, cl in configs:
        raw_rows, scaled_rows = run_config(model, device, thermals, depths, args, stride, ps, cl)
        for mode, rows in (("raw", raw_rows), ("median_scaled", scaled_rows)):
            s = summarize(rows)
            table.append([stride, int(ps), int(cl), mode] + [round(s[k], 4) for k in header[4:]])
            print(
                f"stride={stride} pstretch={int(ps)} clahe={int(cl)} {mode:>13} | "
                f"AbsRel={s['abs_rel']:.4f} RMSE={s['rmse']:.4f} MAE={s['mae']:.4f} "
                f"d1={s['delta1']:.4f} d2={s['delta2']:.4f} d3={s['delta3']:.4f}"
            )

    with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(table)
    print(f"Saved: {args.csv}")


if __name__ == "__main__":
    main()