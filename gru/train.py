#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------
# ConvGRU-based thermal depth estimation training script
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
    Numpy fallback for standard depth metrics on valid pixels.
    Returns: (AbsRel, RMSE, MAE, δ<1.25, δ<1.25^2, δ<1.25^3)
    """
    gt = np.asarray(gt).squeeze()
    pred = np.asarray(pred).squeeze()
    mask = np.asarray(mask).squeeze().astype(bool)

    valid = mask & (gt > 0) & (pred > 0)
    gt = gt[valid]
    pred = pred[valid]
    if len(gt) == 0:
        # Guard against empty valid sets
        return 0, 0, 0, 0, 0, 0

    thresh = np.maximum(gt / (pred + eps), pred / (gt + eps))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    abs_rel = np.mean(np.abs(gt - pred) / (gt + eps))
    rmse = np.sqrt(np.mean((gt - pred) ** 2))
    mae = np.mean(np.abs(gt - pred))
    return abs_rel, rmse, mae, a1, a2, a3


def report_trainable(model):
    """
    Print parameter counts for model and submodules (encoder/decoder/normalize/GRU).
    Useful to verify which parts are trainable/frozen and overall capacity.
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

    if hasattr(model, "gru"):
        gru_tot, gru_tr = cnt(model.gru)
        print(f"  ConvGRU:  {gru_tot:,} | Trainable: {gru_tr:,} ({(gru_tr/gru_tot*100 if gru_tot>0 else 0):.1f}%)")
    print()


class EMA:
    """
    Exponential Moving Average (EMA) of model weights.
    - Keeps a smoothed copy ('shadow') of FP tensors from state_dict.
    - apply_to(): temporarily swaps to EMA weights (e.g., for validation).
    - restore(): brings back the original train-time weights.
    """
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.clone().detach()
                       for k, v in model.state_dict().items()
                       if getattr(v, "dtype", None) is not None and v.dtype.is_floating_point}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        # EMA update per parameter after optimizer.step()
        for k, v in model.state_dict().items():
            if k in self.shadow and v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model):
        # Save current weights and load EMA shadow for evaluation
        self._backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**self._backup, **self.shadow}, strict=False)

    @torch.no_grad()
    def restore(self, model):
        # Restore original (non-EMA) weights
        if self._backup is not None:
            model.load_state_dict(self._backup, strict=False)
            self._backup = None


def train(model, train_loader, val_loader, optimizer, device, epochs, save_root, args):
    """
    End-to-end training:
      1) Train one epoch with combined losses (optionally temporal)
      2) Update EMA every iteration
      3) Validate with EMA weights
      4) Log metrics & images
      5) Save best (by val loss) and final checkpoints
    """
    model.to(device)
    writer = SummaryWriter(log_dir=os.path.join(save_root, "tensorboard"))
    log_txt_path = os.path.join(save_root, "logs.txt")
    ema = EMA(model, decay=0.999)

    # Cosine scheduler with restarts; eta_min keeps LR from collapsing to 0
    base_lr = args.lr
    eta_min = args.lr_min if args.lr_min is not None else base_lr * 1e-2
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=args.warm_t0,
        T_mult=args.warm_tmult,
        eta_min=eta_min
    )

    best_val_err = float("inf")

    for epoch in range(epochs):
        # ---------------- TRAIN ----------------
        model.train()
        train_loss = 0.0
        train_metrics = []

        # Monitor LR from first param group (assumes single group)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[Epoch {epoch+1}/{epochs}] lr={current_lr:.6e}")
        writer.add_scalar("LR", current_lr, epoch)

        for it, batch in enumerate(train_loader):
            thermal_seq = batch["thermal_seq"].to(device, dtype=torch.float32)  # (B,T,1,H,W)

            # Supervision targets: single-frame or sequence; metrics use last frame
            mask_seq = None
            if "depth" in batch:
                depth_gt = batch["depth"].to(device, dtype=torch.float32)      # (B,H,W)
                mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)
            else:
                depth_seq = batch["depth_seq"].to(device, dtype=torch.float32) # (B,T,H,W)
                depth_gt  = depth_seq[:, -1]                                   # last frame supervision
                if "mask_seq" in batch:
                    mask_seq = batch["mask_seq"].to(device, dtype=torch.float32)  # (B,T,H,W)
                    mask     = mask_seq[:, -1]
                else:
                    mask     = batch.get("mask", torch.ones_like(depth_gt)).to(device, dtype=torch.float32)

            optimizer.zero_grad()

            # Forward pass: ConvGRU can optionally decode multiple steps if temporal loss enabled
            decode_all = (args.temporal_lambda > 0.0) and args.full_seq
            # (Optional profiler block removed; forward kept minimal)
            out = model(thermal_seq, decode_all=decode_all)

            # Normalize outputs to a uniform view
            if isinstance(out, (list, tuple)) and len(out) == 4:
                pred_list, _, _, pred_seq = out
            else:
                pred_list, _, _ = out
                pred_seq = None
            pred = pred_list[0].squeeze(1)  # (B,H,W) — use primary head

            # ------ Combined loss: spatial + optional temporal terms ------
            loss = combined_loss_seq(
                pred, depth_gt, mask,
                alpha=args.w_core, beta=args.w_ssim, gamma=args.w_smooth,
                delta=args.w_berhu, theta=args.w_ordinal,
                temporal_lambda=args.temporal_lambda,
                pred_seq=pred_seq, mask_seq=mask_seq, t_mode=args.t_mode,
                use_silog=not args.no_silog
            )

            # Backprop, clip, step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Fractional scheduler step within epoch (it/len(loader))
            scheduler.step(epoch + (it + 1) / max(1, len(train_loader)))
            # Update EMA after optimizer step
            ema.update(model)

            train_loss += float(loss.detach().cpu())

            # Train metrics on last supervised frame; robust numpy fallback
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
        mean_train_metrics = np.mean(np.stack(train_metrics), axis=0) if train_metrics else np.zeros(6)

        # ---------------- VALIDATION (EMA) ----------------
        model.eval()
        ema.apply_to(model)  # swap in EMA weights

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

                # During validation we can still decode_all if temporal loss is used
                decode_all = (args.temporal_lambda > 0.0) and args.full_seq
                out = model(thermal_seq, decode_all=decode_all)
                if isinstance(out, (list, tuple)) and len(out) == 4:
                    pred_list, _, _, pred_seq = out
                else:
                    pred_list, _, _ = out
                    pred_seq = None
                pred = pred_list[0].squeeze(1)

                # Use same loss config; temporal loss included if enabled
                loss = combined_loss_seq(
                    pred, depth_gt, mask,
                    alpha=args.w_core, beta=args.w_ssim, gamma=args.w_smooth,
                    delta=args.w_berhu, theta=args.w_ordinal,
                    temporal_lambda=args.temporal_lambda,
                    pred_seq=pred_seq, mask_seq=mask_seq, t_mode=args.t_mode,
                    use_silog=not args.no_silog
                )
                val_loss += float(loss.detach().cpu())

                # Metrics with safe fallback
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

        # CSV-like line for later plotting
        with open(log_txt_path, "a") as f:
            f.write(f"{epoch+1},{avg_train_loss:.6f},{avg_val_loss:.6f},"
                    f"{abs_rel:.6f},{rmse:.6f},{mae:.6f},{a1:.6f},{a2:.6f},{a3:.6f}\n")

        # Best-effort example image logging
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
            pass  # do not interrupt training if image logging fails

        # Checkpointing by best validation loss (EMA snapshot + raw snapshot)
        improved = avg_val_loss < best_val_err
        if improved:
            best_val_err = avg_val_loss
            save_model(model, os.path.join(save_root, "best_model_ema.pt"))
            print(f"📉 New best model (EMA) saved (ValidErr: {best_val_err:.4f})")

        # Restore train weights before saving non-EMA checkpoint
        ema.restore(model)
        if improved:
            save_model(model, os.path.join(save_root, "best_model.pt"))

    # Final snapshots at training end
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

    # Experiment/runtime
    parser.add_argument("--name", type=str, default="seq_gru", help="experiment/run name")
    parser.add_argument("--epochs", type=int, default=200, help="number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="batch size")
    parser.add_argument("--workers", type=int, default=8, help="data loader workers")

    # Optimization & scheduler
    parser.add_argument("--encoder", type=str, default="efficientnet_b0", help="encoder backbone variant")
    parser.add_argument("--lr", type=float, default=2e-4, help="initial learning rate")
    parser.add_argument("--lr_min", type=float, default=1e-6, help="minimum LR for cosine scheduler")
    parser.add_argument("--warm_t0", type=int, default=10, help="cosine scheduler first cycle length")
    parser.add_argument("--warm_tmult", type=int, default=2, help="cosine scheduler cycle multiplier")

    # Sequence / dataset settings
    parser.add_argument("--seq_len", type=int, default=5, help="sequence length")
    parser.add_argument("--stride", type=int, default=1, help="frame stride inside sequences")
    parser.add_argument("--H", type=int, default=256, help="output image height")
    parser.add_argument("--W", type=int, default=320, help="output image width")
    parser.add_argument("--clahe", action="store_true", help="apply CLAHE preprocessing")
    parser.add_argument("--pstretch", action="store_true", help="apply percentile stretch preprocessing")
    parser.add_argument("--full_seq", action="store_true", help="dataset returns full sequences for temporal loss")

    # Loss weights (used for both train/val)
    parser.add_argument("--w_core", type=float, default=1.0, help="weight of core (Silog/L1) term")
    parser.add_argument("--w_ssim", type=float, default=0.15, help="weight of SSIM term")
    parser.add_argument("--w_smooth", type=float, default=0.10, help="weight of smoothness term")
    parser.add_argument("--w_berhu", type=float, default=0.25, help="weight of BerHu term")
    parser.add_argument("--w_ordinal", type=float, default=0.00, help="weight of ordinal term")
    parser.add_argument("--no_silog", action="store_true", help="use L1 core instead of Silog")
    parser.add_argument("--temporal_lambda", type=float, default=0.0, help="temporal consistency weight (naive only)")
    parser.add_argument("--t_mode", type=str, default="l1", choices=["l1", "si"], help="temporal difference mode")

    args = parser.parse_args()

    # ---------------- Datasets & loaders ----------------
    # return_last_only = not args.full_seq keeps memory reasonable if temporal loss is off
    train_set = SequenceThermalDepthDataset(
        root_dir=args.root, list_file=args.train_list,
        seq_len=args.seq_len, stride=args.stride,
        out_h=args.H, out_w=args.W,
        return_last_only=not args.full_seq,
        use_percentile_stretch=args.pstretch, p_stretch=5.0,
        use_clahe=args.clahe, clahe_clip=3.0,
        augment_flip=True
    )
    val_set = SequenceThermalDepthDataset(
        root_dir=args.root, list_file=args.val_list,
        seq_len=args.seq_len, stride=args.stride,
        out_h=args.H, out_w=args.W,
        return_last_only=not args.full_seq,
        use_percentile_stretch=args.pstretch, p_stretch=5.0,
        use_clahe=args.clahe, clahe_clip=3.0,
        augment_flip=False
    )

    # Efficient DataLoaders (pin_memory for faster host->GPU copies)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        prefetch_factor=4, persistent_workers=True
    )
    val_loader   = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        prefetch_factor=4, persistent_workers=True
    )

    # Echo config for reproducibility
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Build ConvGRU model ----------------
    # Key knobs:
    # - num_channel=1      : thermal input is single-channel
    # - sequence=True      : enable temporal pathway (ConvGRU)
    # - gru_hidden=128     : width of GRU hidden state
    # - gru_layers=1       : number of stacked GRU layers
    # - use_prenorm=False  : follow your default (matches this GRU variant)
    model = get_model(pretrained=True, num_channel=1,
                      encoder_variant=args.encoder,
                      sequence=True, gru_hidden=128, gru_layers=1,
                      use_prenorm=True)

    report_trainable(model)

    # Optimizer (Adam); you can switch to AdamW (commented) if weight decay desired
    # optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Kick off training
    train(model, train_loader, val_loader, optimizer, device, args.epochs, save_root, args)
