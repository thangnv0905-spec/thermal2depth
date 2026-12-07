#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------
# Thermal depth estimation training script (Liquid temporal model)
# - Builds train/val datasets of thermal sequences
# - Trains with multi-term loss (core + SSIM + smooth + optional temporal)
# - Uses EMA (Exponential Moving Average) weights for stabler validation
# - CosineAnnealingWarmRestarts with fractional-step updates per iteration
# - Logs to TensorBoard and saves timestamped checkpoints
# ---------------------------------------------------------------------

import argparse
import os
import torch
import datetime
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import get_model
from dataset import SequenceThermalDepthDataset
from utils import save_model, log_images_to_tensorboard, evaluate_metrics
from loss_functions import combined_loss_seq
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts


def compute_errors(gt, pred, mask, eps=1e-6):
    """
    Compute standard depth metrics on valid pixels only.
    - Masked & positive depths are considered valid.
    - Returns tuple: (AbsRel, RMSE, MAE, δ<1.25, δ<1.25^2, δ<1.25^3)
    """
    gt = np.asarray(gt).squeeze()
    pred = np.asarray(pred).squeeze()
    mask = np.asarray(mask).squeeze().astype(bool)

    # valid where mask is true and depths are positive
    valid = mask & (gt > 0) & (pred > 0)
    gt = gt[valid]
    pred = pred[valid]
    if len(gt) == 0:
        # Edge-case guard: if no valid pixels, return zeros (prevents crash)
        return 0, 0, 0, 0, 0, 0

    # Threshold accuracy metrics (δ)
    thresh = np.maximum(gt / (pred + eps), pred / (gt + eps))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    # Absolute relative error
    abs_rel = np.mean(np.abs(gt - pred) / (gt + eps))
    # Root mean squared error
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    # Mean absolute error
    mae = np.mean(np.abs(gt - pred))
    return abs_rel, rmse, mae, a1, a2, a3


def report_trainable(model):
    """
    Print parameter counts for the whole model and notable submodules.
    Helpful to verify freezing, fine-tuning, and Liquid block sizes.
    """
    def cnt(m):
        tot = sum(p.numel() for p in m.parameters())
        trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return tot, trn

    all_tot, all_tr = cnt(model)
    print("\n[Model Parameters]")
    print(f"  Total: {all_tot:,} | Trainable: {all_tr:,} ({(all_tr/all_tot*100 if all_tot>0 else 0):.1f}%)")

    if hasattr(model, "encoder"):
        enc_tot, enc_tr = cnt(model.encoder)
        print(f"  Encoder:  {enc_tot:,} | Trainable: {enc_tr:,} ({(enc_tr/enc_tot*100 if enc_tot>0 else 0):.1f}%)")

    if hasattr(model, "decoder"):
        dec_tot, dec_tr = cnt(model.decoder)
        print(f"  Decoder:  {dec_tot:,} | Trainable: {dec_tr:,} ({(dec_tr/dec_tot*100 if dec_tot>0 else 0):.1f}%)")

    if hasattr(model, "normalize"):
        pre_tot, pre_tr = cnt(model.normalize)
        print(f"  PreNorm:  {pre_tot:,} | Trainable: {pre_tr:,} ({(pre_tr/pre_tot*100 if pre_tot>0 else 0):.1f}%)")

    if hasattr(model, "temporal"):
        tmp_tot, tmp_tr = cnt(model.temporal)
        mode = getattr(model.temporal, "mode", None)
        if mode is None and hasattr(model.temporal, "liquid"):
            mode = "liquid"
        if mode == "liquid":
            print(f"  Liquid:   {tmp_tot:,} | Trainable: {tmp_tr:,} ({(tmp_tr/tmp_tot*100 if tmp_tot>0 else 0):.1f}%)")
        else:
            print(f"  Temporal({mode or 'unknown'}): {tmp_tot:,} | Trainable: {tmp_tr:,} ({(tmp_tr/tmp_tot*100 if tmp_tot>0 else 0):.1f}%)")


class EMA:
    """
    Exponential Moving Average of model weights.
    - Keeps a smoothed copy of weights in 'shadow'
    - During validation, we temporarily swap model weights with EMA weights
      (apply_to), then restore original train weights afterwards.
    - Decay close to 1.0 => slower but smoother tracking.
    """
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        # Only track floating-point tensors (skip buffers like ints)
        self.shadow = {k: v.clone().detach()
                       for k, v in model.state_dict().items()
                       if getattr(v, "dtype", None) is not None and v.dtype.is_floating_point}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        # EMA update per-parameter after each optimizer step
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model):
        # Store current weights and load EMA shadow for evaluation
        self._backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**self._backup, **self.shadow}, strict=False)

    @torch.no_grad()
    def restore(self, model):
        # Restore original (non-EMA) train weights after evaluation
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=False)
            self._backup = None


def train(model, train_loader, val_loader, optimizer, device, epochs, save_root, args):
    """
    End-to-end training routine:
      1) Train for one epoch with mixed losses
      2) Update EMA each iteration
      3) Validate with EMA weights (apply_to/restore)
      4) Log metrics & images to TensorBoard
      5) Save best/last checkpoints
    """
    model.to(device)
    writer = SummaryWriter(log_dir=os.path.join(save_root, "tensorboard"))
    log_txt_path = os.path.join(save_root, "logs.txt")
    ema = EMA(model, decay=0.999)

    # Cosine restarts; eta_min sets LR floor (prevents collapsing to 0)
    base_lr = args.lr
    eta_min = args.lr_min if args.lr_min is not None else base_lr * 1e-2
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=args.warm_t0,      # first restart period (in "epochs", but we drive it fractionally)
        T_mult=args.warm_tmult,
        eta_min=eta_min
    )

    best_abs_rel = float("inf")

    for epoch in range(epochs):
        # -------------------- TRAIN --------------------
        model.train()
        train_loss = 0.0
        train_metrics = []

        # Log the LR taken from the first param group (assumes single group)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Epoch {epoch+1}/{epochs}] lr={current_lr:.6e}")
        writer.add_scalar("LR", current_lr, epoch)

        for it, batch in enumerate(train_loader):
            # Thermal input shape expected: (B, T, 1, H, W)
            thermal_seq = batch["thermal_seq"].to(device, dtype=torch.float32)

            # Depth supervision may be single-frame ('depth') or full sequence ('depth_seq')
            mask_seq = None
            if "depth" in batch:
                depth_gt = batch["depth"].to(device, dtype=torch.float32)      # (B, H, W)
                # If mask absent, fall back to all-ones (supervise everywhere)
                mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)
            else:
                depth_seq = batch["depth_seq"].to(device, dtype=torch.float32) # (B, T, H, W)
                depth_gt  = depth_seq[:, -1]                                   # supervise on last frame
                if "mask_seq" in batch:
                    mask_seq = batch["mask_seq"].to(device, dtype=torch.float32)  # (B, T, H, W)
                    mask     = mask_seq[:, -1]
                else:
                    mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)

            optimizer.zero_grad()

            # Decide whether to decode all time steps for temporal loss.
            # Only do this when:
            #  - temporal loss is enabled (temporal_lambda > 0)
            #  - dataset returns full sequences (args.full_seq)
            #  - temporal mode is Liquid
            tm = getattr(model, "temporal_mode", "gru")
            decode_all = (args.temporal_lambda > 0.0) and args.full_seq and (tm == "liquid") and model.training

            # Forward pass; some models return (pred_list, aux, meta, pred_seq) if decode_all=True
            out = model(thermal_seq, decode_all=decode_all)

            # Normalize outputs to a uniform view
            if isinstance(out, (list, tuple)) and len(out) == 4:
                pred_list, x_norm_last, meta, pred_seq = out
            else:
                pred_list, x_norm_last, meta = out
                pred_seq = None

            # Primary prediction for loss: first scale head, squeeze channel dim -> (B, H, W)
            pred = pred_list[0].squeeze(1)

            # Prepare teacher signals for temporal term (if available)
            pred_seq_in, mask_seq_in = None, None
            if (args.temporal_lambda > 0.0) and (pred_seq is not None) and (mask_seq is not None):
                # 'sel_idx' tells which time steps were decoded for Liquid
                sel_idx = meta.get("sel_idx", None) if isinstance(meta, dict) else None
                assert sel_idx is not None, "Liquid decode_all requires meta['sel_idx']."
                # Align masks to the decoded frames; list-of-(B,H,W) to match pred_seq list
                mask_seq_in = [mask_seq[:, t].contiguous() for t in sel_idx]
                pred_seq_in = pred_seq

            # ------ Loss: spatial + optional temporal terms ------
            loss = combined_loss_seq(
                pred, depth_gt, mask, image=x_norm_last,
                alpha=args.w_core, beta=args.w_ssim, gamma=args.w_smooth,
                delta=args.w_berhu, theta=args.w_ordinal,
                temporal_lambda=args.temporal_lambda,
                pred_seq=pred_seq_in, mask_seq=mask_seq_in, t_mode=args.t_mode,
                use_silog=not args.no_silog  # True => use SiLog core; False => use L1 core
            )

            # Standard backward + gradient clipping to prevent exploding grads
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Fractional step for cosine restarts:
            # advance scheduler inside the epoch using epoch + progress fraction
            scheduler.step(epoch + (it + 1) / max(1, len(train_loader)))

            # Update EMA after optimizer step for smoothed weights
            ema.update(model)

            train_loss += float(loss.detach().cpu())

            # Train metrics on the supervised (last) frame; robust fallback if evaluate_metrics fails
            try:
                m = evaluate_metrics(
                    pred,
                    depth_gt if depth_gt.dim()==3 else depth_gt[:, -1],
                    mask     if mask.dim()==3     else mask[:, -1]
                )
                train_metrics.append([m['abs_rel'], m['rmse'], m['mae'], m['a1'], m['a2'], m['a3']])
            except Exception:
                pm = pred.detach().cpu().numpy()
                gm = (depth_gt if depth_gt.dim()==3 else depth_gt[:, -1]).detach().cpu().numpy()
                mm = (mask     if mask.dim()==3     else mask[:, -1]).detach().cpu().numpy()
                train_metrics.append(list(compute_errors(gm, pm, mm)))

        avg_train_loss = train_loss / max(1, len(train_loader))
        # Note: mean_train_metrics is computed but not logged individually here; TB logs happen below
        mean_train_metrics = np.mean(np.stack(train_metrics), axis=0) if train_metrics else np.zeros(6)

        # -------------------- VALIDATE (EMA) --------------------
        model.eval()
        ema.apply_to(model)  # swap in EMA weights for evaluation

        val_loss = 0.0
        val_metrics = []

        with torch.no_grad():
            for batch in val_loader:
                thermal_seq = batch["thermal_seq"].to(device, dtype=torch.float32)

                # Same target/mask handling as train
                mask_seq = None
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

                # During eval, keep decode_all=False for speed/stability
                decode_all = False
                out = model(thermal_seq, decode_all=decode_all)
                if isinstance(out, (list, tuple)) and len(out) == 4:
                    pred_list, x_norm_last, _, pred_seq = out
                else:
                    pred_list, x_norm_last, _ = out
                    pred_seq = None
                pred = pred_list[0].squeeze(1)

                # Evaluate with the same spatial terms; temporal term not applied on val here
                loss = combined_loss_seq(
                    pred, depth_gt, mask, image=x_norm_last,
                    alpha=args.w_core, beta=args.w_ssim, gamma=args.w_smooth,
                    delta=args.w_berhu, theta=args.w_ordinal,
                    temporal_lambda=args.temporal_lambda,
                    pred_seq=None, mask_seq=None, t_mode=args.t_mode,
                    use_silog=not args.no_silog
                )
                val_loss += float(loss.detach().cpu())

                # Metrics with fallback to numpy path on errors
                try:
                    m = evaluate_metrics(
                        pred,
                        depth_gt if depth_gt.dim()==3 else depth_gt[:, -1],
                        mask     if mask.dim()==3     else mask[:, -1]
                    )
                    val_metrics.append([m['abs_rel'], m['rmse'], m['mae'], m['a1'], m['a2'], m['a3']])
                except Exception:
                    pm = pred.detach().cpu().numpy()
                    gm = (depth_gt if depth_gt.dim()==3 else depth_gt[:, -1]).detach().cpu().numpy()
                    mm = (mask     if mask.dim()==3     else mask[:, -1]).detach().cpu().numpy()
                    val_metrics.append(list(compute_errors(gm, pm, mm)))

        avg_val_loss = val_loss / max(1, len(val_loader)) if len(val_loader) > 0 else 0.0
        abs_rel, rmse, mae, a1, a2, a3 = np.mean(np.stack(val_metrics), axis=0) if val_metrics else (0,0,0,0,0,0)

        # -------- Console + TensorBoard logging --------
        print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}")
        print(f"AbsRel: {abs_rel:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | "
              f"a1: {a1:.4f} | a2: {a2:.4f} | a3: {a3:.4f}")

        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Val", avg_val_loss, epoch)
        writer.add_scalar("Metrics/AbsRel", abs_rel, epoch)
        writer.add_scalar("Metrics/RMSE", rmse, epoch)
        writer.add_scalar("Metrics/MAE", mae, epoch)
        writer.add_scalar("Metrics/a1", a1, epoch)
        writer.add_scalar("Metrics/a2", a2, epoch)
        writer.add_scalar("Metrics/a3", a3, epoch)

        # Append a CSV-like line for easy plotting later
        with open(log_txt_path, "a") as f:
            f.write(f"{epoch+1},{avg_train_loss:.6f},{avg_val_loss:.6f},"
                    f"{abs_rel:.6f},{rmse:.6f},{mae:.6f},{a1:.6f},{a2:.6f},{a3:.6f}\n")

        # Try to log one sample image set; guarded to avoid breaking training
        try:
            if args.full_seq:
                # Visualize last thermal frame (channel-mean to 1xHxW)
                writer.add_image("train/thermal_last", batch["thermal_seq"][:, -1].mean(1, keepdim=True)[0], epoch)
            else:
                log_images_to_tensorboard(
                    writer,
                    batch["thermal_seq"][:, -1],
                    depth_gt if depth_gt.dim()==3 else depth_gt[:, -1],
                    pred,
                    epoch
                )
        except Exception:
            pass  # image logging is best-effort

        # --------- Checkpointing: keep both EMA and raw best ---------
        improved = abs_rel < best_abs_rel
        if improved:
            best_abs_rel = abs_rel
            save_model(model, os.path.join(save_root, "best_model_ema.pt"))
            print(f"📉 New best model (EMA) saved (AbsRel: {best_abs_rel:.4f})")

        # Restore train weights before saving the non-EMA snapshot
        ema.restore(model)
        if improved:
            save_model(model, os.path.join(save_root, "best_model.pt"))

    # Final snapshots at the end of training
    ema.apply_to(model)
    save_model(model, os.path.join(save_root, "final_model_ema.pt"))
    ema.restore(model)
    save_model(model, os.path.join(save_root, "final_model.pt"))
    writer.close()


if __name__ == "__main__":
    # ---------------- Argument parser ----------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="dataset root folder")
    parser.add_argument("--train_list", type=str, required=True, help="path to training list file")
    parser.add_argument("--val_list", type=str, required=True, help="path to validation list file")

    # Experiment naming & runtime
    parser.add_argument("--name", type=str, default="seq_liquid", help="experiment/run name (used in checkpoints/)")
    parser.add_argument("--epochs", type=int, default=50, help="number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size per GPU/process")
    parser.add_argument("--workers", type=int, default=8, help="data loading workers (increase if I/O bound)")

    # Optimization & scheduler
    parser.add_argument("--encoder", type=str, default="efficientnet_b0", help="encoder backbone variant")
    parser.add_argument("--lr", type=float, default=2e-4, help="initial learning rate for Adam")
    parser.add_argument("--lr_min", type=float, default=1e-6, help="scheduler floor learning rate")
    parser.add_argument("--warm_t0", type=int, default=10, help="CosineAnnealingWarmRestarts: first period length")
    parser.add_argument("--warm_tmult", type=int, default=2, help="CosineAnnealingWarmRestarts: period multiplier")

    # Sequence / dataset controls
    parser.add_argument("--seq_len", type=int, default=5, help="number of frames per sequence")
    parser.add_argument("--stride", type=int, default=1, help="temporal stride between frames")
    parser.add_argument("--H", type=int, default=256, help="output height (images will be resized/cropped)")
    parser.add_argument("--W", type=int, default=320, help="output width (images will be resized/cropped)")
    parser.add_argument("--clahe", action="store_true", help="apply CLAHE contrast enhancement to inputs")
    parser.add_argument("--pstretch", action="store_true", help="apply percentile stretch (e.g., 5th-95th)")
    parser.add_argument("--full_seq", action="store_true", help="return full sequences for temporal loss training")

    # Loss weights (set one place; used for both train/val)
    parser.add_argument("--w_core", type=float, default=0.90, help="paper loss weight for SiLog core")
    parser.add_argument("--w_ssim", type=float, default=0.40, help="paper loss weight for SSIM")
    parser.add_argument("--w_smooth", type=float, default=0.10, help="paper loss weight for edge-aware smoothness")
    parser.add_argument("--w_berhu", type=float, default=0.00, help="BerHu is not used in the paper loss")
    parser.add_argument("--w_ordinal", type=float, default=0.10, help="paper loss weight for ordinal ranking")
    parser.add_argument("--no_silog", action="store_true", help="use L1 as core instead of SiLog")

    # Temporal loss (Liquid): enable via --full_seq and temporal_lambda > 0
    parser.add_argument("--temporal_lambda", type=float, default=0.0, help="temporal consistency loss weight")
    parser.add_argument("--t_mode", type=str, default="l1", choices=["l1", "si"], help="temporal residual type")

    # Liquid-specific hyperparameters
    parser.add_argument("--liquid_hidden", type=int, default=64, help="number of hidden neurons in Liquid module")
    parser.add_argument("--temporal_ch", type=int, default=128, help="feature width projected into Liquid")
    parser.add_argument("--init_checkpoint", type=str, default=None,
                        help="optional weights to initialize matching layers from")
    parser.add_argument("--max_frame_skip", type=int, default=1,
                        help="sample a random temporal step in [1, N] per training clip (simulates fast motion)")
    parser.add_argument("--aug_photometric", action="store_true",
                        help="AGC gain/offset drift, motion blur and noise augmentation on training clips")

    args = parser.parse_args()

    # ---------------- Datasets & loaders ----------------
    # Note: return_last_only = not args.full_seq keeps memory usage manageable when temporal loss is off.
    train_set = SequenceThermalDepthDataset(
        root_dir=args.root, list_file=args.train_list,
        seq_len=args.seq_len, stride=args.stride,
        out_h=args.H, out_w=args.W,
        return_last_only=not args.full_seq,
        use_percentile_stretch=args.pstretch, p_stretch=5.0,  # typical choice for thermal normalization
        use_clahe=args.clahe, clahe_clip=3.0,                 # clip-limit tuned for thermal contrast
        augment_flip=True,                                    # simple augmentation to improve generalization
        max_frame_skip=args.max_frame_skip,
        augment_photometric=args.aug_photometric,
    )
    val_set = SequenceThermalDepthDataset(
        root_dir=args.root, list_file=args.val_list,
        seq_len=args.seq_len, stride=args.stride,
        out_h=args.H, out_w=args.W,
        return_last_only=not args.full_seq,
        use_percentile_stretch=args.pstretch, p_stretch=5.0,
        use_clahe=args.clahe, clahe_clip=3.0,
        augment_flip=False                                    # keep validation deterministic
    )

    # pin_memory speeds host->GPU copies; drop_last keeps batch shapes consistent
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    # Echo config for reproducibility/debug
    print("\n Training Configuration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    print("\n Dataset Summary:")
    print(f"  Train clips: {len(train_set)}")
    print(f"  Val clips:   {len(val_set)}\n")

    # Timestamped run directory: checkpoints/<name>/YYYY-MM-DD_HH-MM/
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    save_root = os.path.join("checkpoints", args.name, timestamp)
    os.makedirs(save_root, exist_ok=True)

    # Use CUDA if available; falls back to CPU otherwise
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Build Liquid model ----------------
    # Key knobs:
    # - num_channel=1       : thermal is single-channel
    # - sequence=True       : enable temporal pathway
    # - temporal_ch=128     : temporal feature width before Liquid
    # - use_prenorm=True    : learned/pre-defined normalization of thermal input
    # - liquid_hidden=...   : Liquid internal neuron count (capacity vs. speed)
    model = get_model(pretrained=(args.init_checkpoint is None), num_channel=1,
                      encoder_variant=args.encoder,
                      sequence=True, temporal_ch=args.temporal_ch,
                      use_prenorm=True,
                      liquid_hidden=args.liquid_hidden)
    if args.init_checkpoint:
        try:
            initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            initial = torch.load(args.init_checkpoint, map_location="cpu")
        if isinstance(initial, dict):
            initial = initial.get("state_dict", initial.get("model_state_dict", initial))
        initial = {(k[7:] if k.startswith("module.") else k): v
                   for k, v in initial.items() if torch.is_tensor(v)}
        current = model.state_dict()
        matched = {k: v for k, v in initial.items()
                   if k in current and current[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(matched, strict=False)
        print(f"Initialized {len(matched)}/{len(current)} tensors from {args.init_checkpoint}")
        print(f"Uninitialized tensors: {len(missing)}; skipped checkpoint tensors: {len(initial) - len(matched)}")
    report_trainable(model)

    # Adam with a fixed LR; scheduler handles adaptation over time
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Kick off training loop
    train(model, train_loader, val_loader, optimizer, device, args.epochs, save_root, args)
