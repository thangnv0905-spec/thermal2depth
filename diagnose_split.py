import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch

import local_demo_eval as base


VARIANTS = {
    "default": (False, False),
    "pstretch": (True, False),
    "clahe": (False, True),
}


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def median_scale(gt, pred):
    mask = (gt > 0) & (pred > 0) & np.isfinite(gt) & np.isfinite(pred)
    if not mask.any():
        return pred
    return pred * (np.median(gt[mask]) / np.median(pred[mask]))


def run_config(model, device, thermals, depths, indices, args, use_pstretch, use_clahe, single):
    cache = {}

    def get(i):
        if i not in cache:
            cache[i] = base.read_thermal_14bit(
                thermals[i],
                height=args.height,
                width=args.width,
                use_percentile_stretch=use_pstretch,
                use_clahe=use_clahe,
            )
        return cache[i]

    rows = []
    for b in range(0, len(indices), args.batch_size):
        chunk = indices[b:b + args.batch_size]
        batch = []
        for t in chunk:
            if single:
                ids = [t] * args.seq_len
            else:
                ids = list(range(max(0, t - args.seq_len + 1), t + 1))
                while len(ids) < args.seq_len:
                    ids.insert(0, 0)
            batch.append(np.stack([get(i) for i in ids], axis=0))

        seq = torch.from_numpy(np.stack(batch, axis=0)).float().unsqueeze(2).to(device)
        with torch.inference_mode():
            out = model(seq, decode_all=False)[0]
        if isinstance(out, (list, tuple)):
            out = out[0]
        preds = out.detach().float().cpu().numpy()
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        for k, t in enumerate(chunk):
            pred = preds[k]
            if pred.shape != (args.height, args.width):
                pred = cv2.resize(
                    pred, (args.width, args.height), interpolation=cv2.INTER_LINEAR
                )
            gt = np.load(str(depths[t])).astype(np.float32)
            gt = cv2.resize(gt, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
            mask = (gt > 0) & np.isfinite(gt)
            if args.max_depth > 0:
                mask &= gt <= args.max_depth
            raw = base.compute_depth_metrics(gt, pred, mask)
            scaled = base.compute_depth_metrics(gt, median_scale(gt, pred), mask)
            if mask.any():
                ratio = float(np.median(pred) / np.median(gt[mask]))
            else:
                ratio = float("nan")
            rows.append((raw, scaled, ratio))
    return rows


def print_row(order_name, var_name, window_name, rows):
    abs_rel = np.array([r[0]["abs_rel"] for r in rows], dtype=np.float64)
    rmse = np.array([r[0]["rmse"] for r in rows], dtype=np.float64)
    d1 = np.array([r[0]["delta1"] for r in rows], dtype=np.float64)
    s_abs = np.array([r[1]["abs_rel"] for r in rows], dtype=np.float64)
    s_d1 = np.array([r[1]["delta1"] for r in rows], dtype=np.float64)
    ratio = np.array([r[2] for r in rows], dtype=np.float64)
    thirds = [float(np.nanmean(c)) for c in np.array_split(abs_rel, 3)]
    print(
        f"{order_name:<14}{var_name:<10}{window_name:<8}"
        f"{np.nanmean(abs_rel):>8.4f}{np.nanmean(rmse):>8.3f}{np.nanmean(d1):>8.3f}"
        f"{np.nanmean(s_abs):>10.4f}{np.nanmean(s_d1):>8.3f}"
        f"{np.nanmean(ratio):>9.3f}"
        f"   {thirds[0]:.3f} / {thirds[1]:.3f} / {thirds[2]:.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_dir", required=True)
    parser.add_argument(
        "--checkpoint",
        default=str(base.ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt"),
    )
    parser.add_argument("--temporal_ch", type=int, default=128)
    parser.add_argument("--liquid_hidden", type=int, default=64)
    parser.add_argument("--num_frames", type=int, default=30)
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_depth", type=float, default=0.0)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["default", "pstretch", "clahe"],
        choices=list(VARIANTS.keys()),
    )
    args = parser.parse_args()

    seq_dir = Path(args.sequence_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = base.get_model(
        pretrained=False,
        num_channel=1,
        encoder_variant="efficientnet_b0",
        sequence=True,
        temporal_ch=args.temporal_ch,
        use_prenorm=True,
        liquid_hidden=args.liquid_hidden,
    ).to(device)
    base.load_checkpoint(model, Path(args.checkpoint), device)
    model.eval()

    thermal_lex = base.sorted_thermal_files(seq_dir / "Thermal")
    depth_lex = sorted((seq_dir / "Depth_T").glob("*.npy"), key=lambda p: str(p))
    if len(thermal_lex) != len(depth_lex) or not thermal_lex:
        raise RuntimeError(f"Thermal/Depth_T mismatch: {len(thermal_lex)} vs {len(depth_lex)}")

    orders = {
        "lexicographic": (thermal_lex, depth_lex),
        "natural": (
            sorted(thermal_lex, key=natural_key),
            sorted(depth_lex, key=natural_key),
        ),
    }

    print(f"\nSequence: {seq_dir.name} | frames: {len(thermal_lex)} | sampled: {args.num_frames}")
    print(
        f"{'order':<14}{'preproc':<10}{'window':<8}"
        f"{'AbsRel':>8}{'RMSE':>8}{'d1':>8}{'sc.AbsRel':>10}{'sc.d1':>8}"
        f"{'pred/gt':>9}   AbsRel thirds (start / mid / end of sampled list)"
    )

    for order_name, (thermals, depths) in orders.items():
        indices = sorted(
            set(np.linspace(0, len(thermals) - 1, args.num_frames).astype(int).tolist())
        )
        for var_name in args.variants:
            use_pstretch, use_clahe = VARIANTS[var_name]
            for window_name, single in (("causal", False), ("single", True)):
                rows = run_config(
                    model, device, thermals, depths, indices, args,
                    use_pstretch, use_clahe, single
                )
                print_row(order_name, var_name, window_name, rows)


if __name__ == "__main__":
    main()
