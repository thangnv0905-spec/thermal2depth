import argparse
import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
LIQUID_DIR = ROOT / "liquid_network"
sys.path.insert(0, str(LIQUID_DIR))

from model import get_model


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def natural_key(text):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def sorted_thermal_files(folder: Path):
    """Thermal frames in temporal order (1, 2, ..., 10), not string order (1, 10, 100, 2)."""
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_key(p.name)
    )


def pair_by_stem(seq: Path):
    thermal = {p.stem: p for p in sorted_thermal_files(seq / "Thermal")}
    depth = {p.stem: p for p in (seq / "Depth_T").glob("*.npy")}
    common = sorted(set(thermal) & set(depth), key=natural_key)
    return (
        [thermal[s] for s in common],
        [depth[s] for s in common],
        len(thermal) - len(common),
        len(depth) - len(common),
    )


def read_thermal_14bit(path: Path, height=256, width=320,
                       use_percentile_stretch=False, p_stretch=5.0,
                       use_clahe=False, clahe_clip=3.0):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read thermal image: {path}")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float32)
    max_val = 16383.0 if image.max() <= 16383.0 else 65535.0
    image = np.clip(image / max_val, 0.0, 1.0)

    if use_percentile_stretch:
        low = np.percentile(image, p_stretch)
        high = np.percentile(image, 100.0 - p_stretch)
        image = np.clip((image - low) / (high - low + 1e-8), 0.0, 1.0)

    if use_clahe:
        image_8u = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        image_8u = clahe.apply(image_8u)
        image = image_8u.astype(np.float32) / 255.0

    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def load_checkpoint(model, checkpoint_path: Path, device):
    state = torch.load(
        str(checkpoint_path),
        map_location=device,
        weights_only=True
    )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    model.load_state_dict(cleaned, strict=True)
    print(f"Checkpoint loaded: {checkpoint_path}")


def compute_depth_metrics(gt, pred, mask, eps=1e-6):
    gt = np.asarray(gt, dtype=np.float32).squeeze()
    pred = np.asarray(pred, dtype=np.float32).squeeze()
    mask = np.asarray(mask).squeeze().astype(bool)

    valid = mask & (gt > 0) & (pred > 0) & np.isfinite(gt) & np.isfinite(pred)
    gt_valid = gt[valid]
    pred_valid = pred[valid]

    if gt_valid.size == 0:
        return {
            "valid_pixels": 0,
            "abs_rel": np.nan,
            "rmse": np.nan,
            "mae": np.nan,
            "delta1": np.nan,
            "delta2": np.nan,
            "delta3": np.nan,
        }

    thresh = np.maximum(
        gt_valid / (pred_valid + eps),
        pred_valid / (gt_valid + eps)
    )

    return {
        "valid_pixels": int(gt_valid.size),
        "abs_rel": float(np.mean(np.abs(gt_valid - pred_valid) / (gt_valid + eps))),
        "rmse": float(np.sqrt(np.mean((gt_valid - pred_valid) ** 2))),
        "mae": float(np.mean(np.abs(gt_valid - pred_valid))),
        "delta1": float(np.mean(thresh < 1.25)),
        "delta2": float(np.mean(thresh < (1.25 ** 2))),
        "delta3": float(np.mean(thresh < (1.25 ** 3))),
    }


def colorize_with_range(depth, lo, hi):
    scaled = np.clip((depth - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    gray = (scaled * 255.0).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)


def save_pair_visualization(gt, pred, output_path: Path):
    valid_gt = gt[np.isfinite(gt) & (gt > 0)]
    valid_pred = pred[np.isfinite(pred) & (pred > 0)]

    if valid_gt.size == 0:
        lo, hi = 0.0, 1.0
    else:
        combined = np.concatenate([valid_gt, valid_pred]) if valid_pred.size else valid_gt
        lo = float(np.percentile(combined, 2))
        hi = float(np.percentile(combined, 98))
        if hi <= lo:
            hi = lo + 1e-6

    gt_vis = colorize_with_range(np.maximum(gt, 0), lo, hi)
    pred_vis = colorize_with_range(np.maximum(pred, 0), lo, hi)

    abs_error = np.abs(gt - pred)
    valid = np.isfinite(abs_error) & (gt > 0)
    if np.any(valid):
        err_hi = float(np.percentile(abs_error[valid], 98))
        err_hi = max(err_hi, 1e-6)
    else:
        err_hi = 1.0
    err_gray = (np.clip(abs_error / err_hi, 0, 1) * 255).astype(np.uint8)
    err_vis = cv2.applyColorMap(err_gray, cv2.COLORMAP_TURBO)

    combined_vis = np.concatenate([gt_vis, pred_vis, err_vis], axis=1)
    cv2.imwrite(str(output_path), combined_vis)


def clear_files(folder: Path):
    for p in folder.iterdir():
        if p.is_file():
            p.unlink()


def load_state(path: Path):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(path: Path, sequence_dir: Path, next_start: int):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"sequence_dir": str(sequence_dir), "next_start": next_start}, f)


def main():
    parser = argparse.ArgumentParser(
        description="Each run evaluates the next 5 frames of a sequence (natural temporal order) and writes them to the output folder."
    )
    parser.add_argument("--sequence_dir", type=str, required=True)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt")
    )
    parser.add_argument("--temporal_ch", type=int, default=128)
    parser.add_argument("--liquid_hidden", type=int, default=64)
    parser.add_argument("--output", type=str, default=str(ROOT / "demo_out_eval"))
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=5)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--pstretch", action="store_true")
    parser.add_argument("--clahe", action="store_true")

    args = parser.parse_args()

    sequence_dir = Path(args.sequence_dir)
    source_thermal_dir = sequence_dir / "Thermal"
    depth_dir = sequence_dir / "Depth_T"
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output)

    for required_path in [source_thermal_dir, depth_dir, checkpoint_path]:
        if not required_path.exists():
            raise FileNotFoundError(f"Path does not exist: {required_path}")

    thermal_files, depth_files, extra_thermal, extra_depth = pair_by_stem(sequence_dir)
    if extra_thermal or extra_depth:
        print(
            f"Warning: {extra_thermal} thermal and {extra_depth} depth files "
            f"have no partner with the same name and are ignored."
        )

    total = len(thermal_files)
    if total == 0:
        raise RuntimeError(f"No thermal/depth pair with the same file name in {sequence_dir}")

    pred_dir = output_dir / "depth_pred"
    gt_out_dir = output_dir / "depth_gt"
    comparison_dir = output_dir / "comparison"
    for d in (pred_dir, gt_out_dir, comparison_dir):
        d.mkdir(parents=True, exist_ok=True)

    state_path = output_dir / "progress.json"

    if args.reset:
        start = 0
    elif args.start is not None:
        start = args.start
    else:
        state = load_state(state_path)
        if state.get("sequence_dir") == str(sequence_dir):
            start = int(state.get("next_start", 0))
        else:
            start = 0

    if start < 0 or start >= total:
        if args.start is not None:
            raise RuntimeError(f"--start must be in [0, {total - 1}]")
        print("Reached the end of the sequence, starting again from frame 1.")
        start = 0

    end = min(start + args.chunk, total)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Sequence: {sequence_dir} ({total} frames)")
    print(f"Processing frames {start + 1}-{end} / {total}")

    model = get_model(
        pretrained=False,
        num_channel=1,
        encoder_variant="efficientnet_b0",
        sequence=True,
        temporal_ch=args.temporal_ch,
        use_prenorm=True,
        liquid_hidden=args.liquid_hidden
    ).to(device)

    load_checkpoint(model, checkpoint_path, device)
    model.eval()

    @lru_cache(maxsize=16)
    def get_thermal(idx):
        return read_thermal_14bit(
            thermal_files[idx],
            height=args.height,
            width=args.width,
            use_percentile_stretch=args.pstretch,
            use_clahe=args.clahe
        )

    def get_gt(idx):
        gt = np.load(str(depth_files[idx])).astype(np.float32)
        return cv2.resize(
            gt, (args.width, args.height),
            interpolation=cv2.INTER_NEAREST
        )

    for d in (pred_dir, gt_out_dir, comparison_dir):
        clear_files(d)

    rows = []

    with torch.no_grad():
        for local_idx, target_idx in enumerate(range(start, end)):
            start_idx = max(0, target_idx - args.seq_len + 1)
            window = [get_thermal(i) for i in range(start_idx, target_idx + 1)]
            while len(window) < args.seq_len:
                window.insert(0, get_thermal(0))

            seq_np = np.stack(window, axis=0)
            seq_tensor = torch.from_numpy(seq_np).float()
            seq_tensor = seq_tensor.unsqueeze(0).unsqueeze(2).to(device)

            result = model(seq_tensor, decode_all=False)
            depth_outputs = result[0]

            if isinstance(depth_outputs, (list, tuple)):
                pred_tensor = depth_outputs[0]
            else:
                pred_tensor = depth_outputs

            pred = pred_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
            if pred.shape != (args.height, args.width):
                pred = cv2.resize(
                    pred, (args.width, args.height),
                    interpolation=cv2.INTER_LINEAR
                )

            gt = get_gt(target_idx)
            mask = (gt > 0) & np.isfinite(gt)
            metrics = compute_depth_metrics(gt, pred, mask)

            sample_id = local_idx + 1
            stem = thermal_files[target_idx].stem

            np.save(pred_dir / f"{sample_id:04d}_{stem}_pred.npy", pred)
            np.save(gt_out_dir / f"{sample_id:04d}_{stem}_gt.npy", gt)
            save_pair_visualization(
                gt, pred,
                comparison_dir / f"{sample_id:04d}_{stem}_comparison.png"
            )

            rows.append({
                "sample": sample_id,
                "frame_index": target_idx + 1,
                "thermal_file": thermal_files[target_idx].name,
                "gt_file": depth_files[target_idx].name,
                **metrics
            })

            print(
                f"[{sample_id}/{end - start}] {thermal_files[target_idx].name} | "
                f"AbsRel={metrics['abs_rel']:.5f}, "
                f"RMSE={metrics['rmse']:.5f}, "
                f"MAE={metrics['mae']:.5f}, "
                f"d1={metrics['delta1']:.4f}"
            )

    metrics_csv = output_dir / "metrics_per_sample.csv"
    fieldnames = [
        "sample", "frame_index", "thermal_file", "gt_file", "valid_pixels",
        "abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"
    ]
    with open(metrics_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metric_names = ["abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"]
    summary = {}
    for name in metric_names:
        values = [r[name] for r in rows if np.isfinite(r[name])]
        summary[name + "_mean"] = float(np.mean(values)) if values else np.nan
        summary[name + "_std"] = float(np.std(values)) if values else np.nan

    summary_csv = output_dir / "metrics_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    next_start = end if end < total else 0
    save_state(state_path, sequence_dir, next_start)

    print(f"\n========== METRICS SUMMARY (mean over {len(rows)} frames) ==========")
    for name in metric_names:
        print(f"{name:>8}: {summary[name + '_mean']:.6f} "
              f"+/- {summary[name + '_std']:.6f}")

    if end >= total:
        print("\nThis was the last group. The next run will start again from frame 1.")
    else:
        print(f"\nNext run will process frames {end + 1}-{min(end + args.chunk, total)}.")
    print(f"Output folder: {output_dir}")


if __name__ == "__main__":
    main()
