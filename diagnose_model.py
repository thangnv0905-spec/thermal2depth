import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base
from eval_fixed import list_sequence, build_model, window_indices


def forward_pred(model, device, seq_np, height, width):
    tensor = torch.from_numpy(seq_np).float().unsqueeze(0).unsqueeze(2).to(device)
    with torch.no_grad():
        out = model(tensor, decode_all=False)
    depth = out[0]
    if isinstance(depth, (list, tuple)):
        depth = depth[0]
    pred = depth.squeeze().detach().cpu().numpy().astype(np.float32)
    if pred.shape != (height, width):
        pred = cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)
    return pred


def prenorm_stats(model, device, frame):
    tensor = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model.normalize(tensor).squeeze().cpu().numpy()
    return out


def corr(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument("--checkpoint", default=str(base.ROOT / "checkpoints" / "best_model_ema.pt"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thermals, depths = list_sequence(Path(args.sequence_dir))
    model = build_model(args.checkpoint, device, 32, 64, "efficientnet_b0")

    cache = {}

    def frame(i):
        if i not in cache:
            cache[i] = base.read_thermal_14bit(thermals[i], height=args.height, width=args.width)
        return cache[i]

    total = len(thermals)
    first = (args.seq_len - 1) * args.stride
    targets = np.linspace(first, total - 1, args.samples).astype(int).tolist()

    print("target | in_min in_max in_std | prenorm_std | pred_min pred_med pred_max | gt_med | corr(pred,gt) | corr(pred,pred_otherframe) | corr(pred,pred_const)")
    for t in targets:
        idx = window_indices(t, args.seq_len, args.stride)
        seq = np.stack([frame(i) for i in idx], axis=0)
        gt = np.load(str(depths[t])).astype(np.float32)
        gt = cv2.resize(gt, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
        valid = (gt > 0) & np.isfinite(gt) & (gt <= 10.0)

        pred = forward_pred(model, device, seq, args.height, args.width)

        other = (t + total // 2) % total
        other_idx = window_indices(other, args.seq_len, args.stride)
        other_seq = np.stack([frame(i) for i in other_idx], axis=0)
        pred_other = forward_pred(model, device, other_seq, args.height, args.width)

        const_seq = np.full_like(seq, float(seq.mean()))
        pred_const = forward_pred(model, device, const_seq, args.height, args.width)

        xn = prenorm_stats(model, device, seq[-1])
        print(
            f"{t:>6} | {seq[-1].min():.4f} {seq[-1].max():.4f} {seq[-1].std():.4f} | "
            f"{xn.std():.4f} | {pred.min():.2f} {np.median(pred):.2f} {pred.max():.2f} | "
            f"{np.median(gt[valid]):.2f} | {corr(pred[valid], gt[valid]):.3f} | "
            f"{corr(pred, pred_other):.3f} | {corr(pred, pred_const):.3f}"
        )


if __name__ == "__main__":
    main()
