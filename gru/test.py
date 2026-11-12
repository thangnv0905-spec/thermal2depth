#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import cv2

# ---------------------------------------------------------------------
# Project-specific imports
# ---------------------------------------------------------------------
from model import get_model                       # builds encoder + ConvGRU + prenorm (if enabled)
from dataset import SequenceThermalDepthDataset   # dataset loader for thermal sequences

# ---------------------------------------------------------------------
# Metric utilities (fallbacks if utils not available)
# ---------------------------------------------------------------------
try:
    from utils import evaluate_metrics
except Exception:
    try:
        from utils import compute_metrics as evaluate_metrics
    except Exception:
        def evaluate_metrics(pred, gt, mask, eps=1e-6):
            """Fallback metric implementation (AbsRel, RMSE, MAE, δ<1.25/1.25²/1.25³)."""
            gt = np.asarray(gt).squeeze()
            pred = np.asarray(pred).squeeze()
            mask = np.asarray(mask).astype(bool).squeeze()
            valid = mask & (gt > 0) & (pred > 0)
            if valid.sum() == 0:
                return {'abs_rel':0., 'rmse':0., 'mae':0., 'a1':0., 'a2':0., 'a3':0.}
            gt = gt[valid]; pred = pred[valid]
            thresh = np.maximum(gt / (pred + eps), pred / (gt + eps))
            a1 = float((thresh < 1.25).mean())
            a2 = float((thresh < 1.25**2).mean())
            a3 = float((thresh < 1.25**3).mean())
            abs_rel = float(np.mean(np.abs(gt - pred) / (gt + eps)))
            rmse = float(np.sqrt(np.mean((gt - pred) ** 2)))
            mae = float(np.mean(np.abs(gt - pred)))
            return {'abs_rel':abs_rel, 'rmse':rmse, 'mae':mae, 'a1':a1, 'a2':a2, 'a3':a3}

# ---------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------
def save_colormap_image(array, save_path, colormap=cv2.COLORMAP_VIRIDIS):
    """Array → normalize(0..255) → colormap → PNG."""
    arr = np.asarray(array)
    if arr.ndim == 3:
        arr = arr.squeeze()
    normed = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(normed, colormap)
    cv2.imwrite(save_path, colored)

def save_thermal_image(thermal_tensor, save_path, colormap=cv2.COLORMAP_INFERNO):
    """Thermal tensor → percentile stretch (5–90) → 8-bit → colormap → PNG."""
    thermal_np = thermal_tensor.squeeze().detach().cpu().numpy()
    p2, p98 = np.percentile(thermal_np, [5, 90])
    thermal_np = (thermal_np - p2) / (p98 - p2 + 1e-8)
    thermal_np = np.clip(thermal_np, 0, 1)
    thermal_8bit = (thermal_np * 255).astype(np.uint8)
    colored = cv2.applyColorMap(thermal_8bit, colormap)
    cv2.imwrite(save_path, colored)

def save_gray01(array01, save_path):
    """Assumes input ∈ [0,1], converts to 8-bit grayscale PNG."""
    arr = array01.detach().cpu().numpy() if hasattr(array01, "detach") else np.asarray(array01)
    arr = np.clip(arr.squeeze(), 0.0, 1.0)
    img = (arr * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(save_path, img)

# ---------------------------------------------------------------------
# Flexible checkpoint loader
# ---------------------------------------------------------------------
def load_state_dict_flex(path):
    """
    Load checkpoint from disk. Handles multiple formats:
    - raw state_dict
    - {'state_dict': ...}
    - {'model': ...}
    Also strips 'module.' prefix from DataParallel checkpoints.
    """
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            sd = ckpt["state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            sd = ckpt["model"]
        else:
            sd = ckpt
    else:
        sd = ckpt
    new_sd = { (k[7:] if k.startswith("module.") else k): v for k, v in sd.items() }
    return new_sd

# ---------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------
def evaluate(model, loader, device, save_predictions_dir=None, save_all_steps=False,
             decode_all=False, prenorm_enabled=False):
    """
    Run model evaluation:
      - Forward pass on each sequence
      - Compute metrics on last frame
      - Optionally save predictions, ground truth, thermal inputs, and prenorm outputs
      - Can also save all intermediate predictions if decode_all is enabled
    """
    model.eval()
    metrics_list = []
    counter = 0

    # Prepare directories for saving predictions
    pred_dir = gt_dir = thermal_dir = normed_dir = None
    if save_predictions_dir:
        pred_dir = os.path.join(save_predictions_dir, "depth_pred")
        gt_dir = os.path.join(save_predictions_dir, "depth_gt")
        thermal_dir = os.path.join(save_predictions_dir, "thermal")
        os.makedirs(pred_dir, exist_ok=True)
        os.makedirs(gt_dir, exist_ok=True)
        os.makedirs(thermal_dir, exist_ok=True)
        if prenorm_enabled:
            normed_dir = os.path.join(save_predictions_dir, "thermal_prenorm")
            os.makedirs(normed_dir, exist_ok=True)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            thermal_seq = batch["thermal_seq"].to(device, dtype=torch.float32)

            # Supervision targets (always use last frame for metrics)
            if "depth" in batch:
                depth_gt = batch["depth"].to(device, dtype=torch.float32)
                mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)
            else:
                depth_seq = batch["depth_seq"].to(device, dtype=torch.float32)
                depth_gt  = depth_seq[:, -1]
                if "mask_seq" in batch:
                    mask_seq = batch["mask_seq"].to(device, dtype=torch.float32)
                    mask     = mask_seq[:, -1]
                else:
                    mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)

            # Model output: (pred_list, x_norm_last, aux, [optional pred_seq])
            out = model(thermal_seq, decode_all=decode_all)
            pred_seq = None
            if isinstance(out, (list, tuple)) and len(out) == 4:
                pred_list, x_norm_last, _, pred_seq = out
            else:
                pred_list, x_norm_last, _ = out
            pred = pred_list[0].squeeze(1)  # (B,H,W)

            # Metrics on last frame
            m = evaluate_metrics(pred, depth_gt, mask)
            metrics_list.append([m['abs_rel'], m['rmse'], m['mae'], m['a1'], m['a2'], m['a3']])

            # Save predictions/inputs if requested
            if save_predictions_dir:
                B = pred.shape[0]
                for b in range(B):
                    save_colormap_image(pred[b].cpu().numpy(),   os.path.join(pred_dir, f"depth_pred_{counter:06d}.png"))
                    save_colormap_image(depth_gt[b].cpu().numpy(), os.path.join(gt_dir, f"depth_gt_{counter:06d}.png"))
                    # Thermal input (last frame of sequence)
                    if thermal_seq.dim() == 5:
                        save_thermal_image(thermal_seq[b, -1], os.path.join(thermal_dir, f"thermal_{counter:06d}.png"))
                    else:
                        save_thermal_image(thermal_seq[b],     os.path.join(thermal_dir, f"thermal_{counter:06d}.png"))
                    # PreNorm outputs (if enabled during training/inference)
                    if prenorm_enabled and (x_norm_last is not None) and (normed_dir is not None):
                        save_thermal_image(x_norm_last[b], os.path.join(normed_dir, f"thermal_prenorm_{counter:06d}.png"))
                    # Save step-wise predictions if decode_all was enabled
                    if save_all_steps and (pred_seq is not None):
                        step_dir = os.path.join(save_predictions_dir, "depth_pred_steps")
                        os.makedirs(step_dir, exist_ok=True)
                        T = pred_seq.shape[1]
                        for t in range(T):
                            save_colormap_image(
                                pred_seq[b, t].squeeze(0).cpu().numpy(),
                                os.path.join(step_dir, f"depth_pred_{counter:06d}_t{t:02d}.png")
                            )
                    counter += 1

    metrics_arr = np.array(metrics_list, dtype=np.float64)
    mean_metrics = metrics_arr.mean(axis=0) if len(metrics_arr) else np.zeros(6, dtype=np.float64)
    return mean_metrics  # abs_rel, rmse, mae, a1, a2, a3

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument("--root", type=str, required=True, help="Dataset root folder")
    parser.add_argument("--test_list", type=str, required=True, help="File with test sequence paths")
    # Model / checkpoint
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--encoder", type=str, default="efficientnet_b0", help="Encoder variant")
    parser.add_argument("--prenorm", action="store_true", help="Enable PreNorm block (match training)")
    # Sequence / preprocessing
    parser.add_argument("--seq_len", type=int, default=5, help="sequence length")
    parser.add_argument("--stride", type=int, default=1, help="frame stride inside sequences")
    parser.add_argument("--H", type=int, default=256, help="image height")
    parser.add_argument("--W", type=int, default=320, help="image width")
    parser.add_argument("--clahe", action="store_true", help="apply CLAHE preprocessing")
    parser.add_argument("--pstretch", action="store_true", help="apply percentile stretch preprocessing")
    parser.add_argument("--full_seq", action="store_true", help="dataset returns full sequences")
    # Runtime
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decode_all", action="store_true", help="Decode all timesteps (requires --full_seq)")
    parser.add_argument("--save_predictions", type=str, default=None, help="Directory to save predictions")
    parser.add_argument("--save_all_steps", action="store_true", help="Save per-timestep predictions when decode_all")

    args = parser.parse_args()

    # Build model (GRU config fixed to match training setup)
    model = get_model(
        pretrained=False, num_channel=1,
        encoder_variant=args.encoder,
        sequence=True,
        gru_hidden=128, gru_layers=1,
        use_prenorm=args.prenorm
    )

    # Load checkpoint
    state_dict = load_state_dict_flex(args.model_path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:    print("[warn] Missing keys:", missing)
    if unexpected: print("[warn] Unexpected keys:", unexpected)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Build dataset/loader
    test_set = SequenceThermalDepthDataset(
        root_dir=args.root, list_file=args.test_list,
        seq_len=args.seq_len, stride=args.stride,
        out_h=args.H, out_w=args.W,
        return_last_only=not args.full_seq,
        use_percentile_stretch=args.pstretch, p_stretch=5.0,
        use_clahe=args.clahe, clahe_clip=3.0,
        augment_flip=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )

    print("===== TEST CONFIG =====")
    print(f"encoder={args.encoder} | prenorm={args.prenorm} | GRU=(hidden=128, layers=1)")
    print(f"checkpoint={args.model_path}")
    print(f"dataset={len(test_set)} clips, seq_len={args.seq_len}, HxW={args.H}x{args.W}")
    decode_all = bool(args.decode_all and args.full_seq)

    # Run evaluation
    abs_rel, rmse, mae, a1, a2, a3 = evaluate(
        model, test_loader, device,
        save_predictions_dir=args.save_predictions,
        save_all_steps=args.save_all_steps,
        decode_all=decode_all,
        prenorm_enabled=args.prenorm
    )

    print("\n📊 Average Test Set Results:")
    print(f"AbsRel: {abs_rel:.4f}")
    print(f"RMSE:   {rmse:.4f}")
    print(f"MAE:    {mae:.4f}")
    print(f"a1:     {a1:.4f}")
    print(f"a2:     {a2:.4f}")
    print(f"a3:     {a3:.4f}")
