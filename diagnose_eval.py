import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def stats(name, x):
    x = x[np.isfinite(x)]
    print(f"    {name:<6} min={x.min():.4f} max={x.max():.4f} mean={x.mean():.4f} median={np.median(x):.4f}")


def report(tag, gt, pred):
    mask = (gt > 0) & np.isfinite(gt)
    m = base.compute_depth_metrics(gt, pred, mask)
    print(f"    {tag:<24} AbsRel={m['abs_rel']:.4f} RMSE={m['rmse']:.4f} d1={m['delta1']:.4f}")


def median_scale(gt, pred):
    mask = (gt > 0) & (pred > 0) & np.isfinite(gt) & np.isfinite(pred)
    return pred * (np.median(gt[mask]) / np.median(pred[mask]))


def predict(model, device, thermals, idx, seq_len, h, w, pstretch, clahe):
    start = max(0, idx - seq_len + 1)
    window = [
        base.read_thermal_14bit(
            thermals[i], height=h, width=w,
            use_percentile_stretch=pstretch, use_clahe=clahe
        )
        for i in range(start, idx + 1)
    ]
    while len(window) < seq_len:
        window.insert(0, window[0])
    seq = torch.from_numpy(np.stack(window, axis=0)).float()
    seq = seq.unsqueeze(0).unsqueeze(2).to(device)
    with torch.no_grad():
        out = model(seq, decode_all=False)[0]
    if isinstance(out, (list, tuple)):
        out = out[0]
    pred = out.squeeze().detach().cpu().numpy().astype(np.float32)
    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument("--checkpoint", default=str(base.ROOT / "checkpoints" / "best_model_ema.pt"))
    parser.add_argument("--indices", type=int, nargs="+", default=[15, 16, 17])
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    args = parser.parse_args()

    seq_dir = Path(args.sequence_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = base.get_model(
        pretrained=False, num_channel=1, encoder_variant="efficientnet_b0",
        sequence=True, temporal_ch=32, use_prenorm=True, liquid_hidden=64
    ).to(device)
    base.load_checkpoint(model, Path(args.checkpoint), device)
    model.eval()

    thermal_all = sorted(base.sorted_thermal_files(seq_dir / "Thermal"), key=lambda p: str(p))
    depth_all = sorted((seq_dir / "Depth_T").glob("*.npy"), key=lambda p: str(p))

    orders = {
        "lexicographic": (thermal_all, depth_all),
        "natural": (
            sorted(thermal_all, key=natural_key),
            sorted(depth_all, key=natural_key),
        ),
    }
    variants = {
        "default": (False, False),
        "pstretch": (True, False),
        "clahe": (False, True),
    }

    for order_name, (thermals, depths) in orders.items():
        for var_name, (ps, cl) in variants.items():
            print(f"\n===== order={order_name} | preprocess={var_name} =====")
            for idx in args.indices:
                gt = np.load(str(depths[idx])).astype(np.float32)
                gt = cv2.resize(gt, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
                pred = predict(model, device, thermals, idx, args.seq_len,
                               args.height, args.width, ps, cl)
                print(f"  frame idx={idx} thermal={thermals[idx].name} gt={depths[idx].name}")
                stats("gt", gt[gt > 0])
                stats("pred", pred)
                report("raw", gt, pred)
                report("median-scaled", gt, median_scale(gt, np.maximum(pred, 1e-6)))
                inv = 1.0 / np.maximum(pred, 1e-6)
                report("1/pred median-scaled", gt, median_scale(gt, inv))


if __name__ == "__main__":
    main()
