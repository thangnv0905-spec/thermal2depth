import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base
from eval_fixed import list_sequence, build_model, window_indices, median_scale


def forward_pred(model, device, seq_np, height, width):
    tensor = torch.from_numpy(seq_np).float().unsqueeze(0).unsqueeze(2).to(device)
    with torch.no_grad():
        out = model(tensor, decode_all=False)[0]
    if isinstance(out, (list, tuple)):
        out = out[0]
    pred = out.squeeze().detach().cpu().numpy().astype(np.float32)
    if pred.shape != (height, width):
        pred = cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)
    return pred


def prenorm_std(model, device, frame):
    tensor = torch.from_numpy(frame).float().unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model.normalize(tensor).squeeze().cpu().numpy()
    return float(out.std())


def corr(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def make_transform(mode, param, gmin, gmax):
    if mode == "orig":
        return lambda x: x
    if mode == "gain_keep":
        return lambda x: np.clip((x - x.mean()) * param + x.mean(), 0.0, 1.0)
    if mode == "gain_center":
        return lambda x: np.clip((x - x.mean()) * param + 0.5, 0.0, 1.0)
    if mode == "minmax_frame":
        return lambda x: np.clip((x - x.min()) / (x.max() - x.min() + 1e-8), 0.0, 1.0)
    if mode == "global_pct":
        return lambda x: np.clip((x - gmin) / (gmax - gmin + 1e-8), 0.0, 1.0)
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument("--checkpoint", default=str(base.ROOT / "checkpoints" / "best_model_ema.pt"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thermals, depths = list_sequence(Path(args.sequence_dir))
    model = build_model(args.checkpoint, device, 32, 64, "efficientnet_b0")

    raw_cache = {}

    def raw_frame(i):
        if i not in raw_cache:
            raw_cache[i] = base.read_thermal_14bit(thermals[i], height=args.height, width=args.width)
        return raw_cache[i]

    total = len(thermals)
    first = (args.seq_len - 1) * args.stride
    targets = np.linspace(first, total - 1, args.samples).astype(int).tolist()

    sample_ids = np.linspace(0, total - 1, 40).astype(int).tolist()
    pool = np.concatenate([raw_frame(i).reshape(-1) for i in sample_ids])
    gmin, gmax = float(np.percentile(pool, 1)), float(np.percentile(pool, 99))
    print(f"global 1-99 percentile of input: {gmin:.4f} .. {gmax:.4f}")

    configs = [("orig", 1.0)]
    for k in (5, 20, 50, 100, 200):
        configs.append(("gain_keep", k))
    for k in (5, 20, 50, 100, 200):
        configs.append(("gain_center", k))
    configs.append(("minmax_frame", 1.0))
    configs.append(("global_pct", 1.0))

    gts = {}
    for t in targets:
        gt = np.load(str(depths[t])).astype(np.float32)
        gt = cv2.resize(gt, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
        gts[t] = gt

    print("mode | param | in_std | prenorm_std | pred_std | corr(pred,gt) | AbsRel raw | AbsRel med-scaled | d1 med-scaled")
    for mode, param in configs:
        fn = make_transform(mode, param, gmin, gmax)
        in_std, pn_std, pr_std, cors, ar_raw, ar_med, d1_med = [], [], [], [], [], [], []
        for t in targets:
            idx = window_indices(t, args.seq_len, args.stride)
            seq = np.stack([fn(raw_frame(i)) for i in idx], axis=0).astype(np.float32)
            gt = gts[t]
            mask = (gt > 0) & np.isfinite(gt) & (gt <= 10.0)
            pred = forward_pred(model, device, seq, args.height, args.width)
            in_std.append(float(seq[-1].std()))
            pn_std.append(prenorm_std(model, device, seq[-1]))
            pr_std.append(float(pred.std()))
            cors.append(corr(pred[mask], gt[mask]))
            ar_raw.append(base.compute_depth_metrics(gt, pred, mask)["abs_rel"])
            scaled = base.compute_depth_metrics(gt, median_scale(gt, pred, mask), mask)
            ar_med.append(scaled["abs_rel"])
            d1_med.append(scaled["delta1"])
        print(
            f"{mode:>12} | {param:>5} | {np.mean(in_std):.4f} | {np.mean(pn_std):.4f} | "
            f"{np.mean(pr_std):.3f} | {np.nanmean(cors):.3f} | {np.nanmean(ar_raw):.3f} | "
            f"{np.nanmean(ar_med):.3f} | {np.nanmean(d1_med):.3f}"
        )


if __name__ == "__main__":
    main()
