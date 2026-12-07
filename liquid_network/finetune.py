"""Short fine-tuning from an existing checkpoint, sized for a small (4 GB) GPU.

Adds fast-motion (random frame skip) and AGC/blur/noise augmentation, which the original
training lacked, to make the model robust on the sequences where it scored worst.
Trains only on the train list; picks the best EMA weights on a subset of the validation list.

Example (from repo root):
    .venv/Scripts/python.exe liquid_network/finetune.py --root <dataset>/train \
        --init_checkpoint checkpoints/eff_liq_rat_64/best_model.pt --steps 4000
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from dataset import SequenceThermalDepthDataset
from loss_functions import combined_loss_seq
from model import get_model
from train import EMA
from utils import evaluate_metrics, save_model


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model_state_dict", state))
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    vals = []
    for batch in loader:
        x = batch["thermal_seq"].to(device)
        pred = model(x, decode_all=False)[0][0].squeeze(1)
        m = evaluate_metrics(pred, batch["depth"].to(device), batch["mask"].to(device))
        vals.append([m["abs_rel"], m["rmse"], m["a1"]])
    return np.mean(np.array(vals, dtype=np.float64), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--train_list", default=None)
    ap.add_argument("--val_list", default=None)
    ap.add_argument("--init_checkpoint", required=True)
    ap.add_argument("--out_dir", default="checkpoints/finetune_motion_aug")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--val_stride", type=int, default=40, help="use every N-th validation clip")
    ap.add_argument("--max_frame_skip", type=int, default=4)
    ap.add_argument("--no_photometric", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=5)
    args = ap.parse_args()

    train_list = args.train_list or os.path.join(args.root, "train.txt")
    val_list = args.val_list or os.path.join(args.root, "valid.txt")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_set = SequenceThermalDepthDataset(
        args.root, train_list, seq_len=args.seq_len, return_last_only=True, augment_flip=True,
        max_frame_skip=args.max_frame_skip, augment_photometric=not args.no_photometric)
    val_full = SequenceThermalDepthDataset(args.root, val_list, seq_len=args.seq_len, return_last_only=True)
    val_set = Subset(val_full, list(range(0, len(val_full), args.val_stride)))

    sampler = RandomSampler(train_set, replacement=True, num_samples=args.steps * args.batch_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_set, batch_size=4, shuffle=False, num_workers=args.workers)
    print(f"train clips {len(train_set)} | val clips {len(val_set)} | steps {args.steps}", flush=True)

    model = get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                      temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(device)
    load_weights(model, args.init_checkpoint)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * s / args.steps))) / args.lr)

    best = validate(model, val_loader, device)
    print(f"[step 0] val AbsRel {best[0]:.4f} RMSE {best[1]:.4f} a1 {best[2]:.4f} (initial)", flush=True)
    best_absrel = best[0]
    log = open(os.path.join(args.out_dir, "log.csv"), "a")
    log.write("step,train_loss,val_abs_rel,val_rmse,val_a1\n")
    log.write(f"0,,{best[0]:.6f},{best[1]:.6f},{best[2]:.6f}\n")

    model.train()
    t0, running = time.time(), []
    for step, batch in enumerate(train_loader, start=1):
        x = batch["thermal_seq"].to(device, non_blocking=True)
        gt = batch["depth"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pred_list, x_norm_last, _ = model(x, decode_all=False)[:3]
        loss = combined_loss_seq(pred_list[0].squeeze(1), gt, mask, image=x_norm_last,
                                 alpha=0.9, beta=0.4, gamma=0.1, delta=0.0, theta=0.1, temporal_lambda=0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        running.append(float(loss))

        if step % 50 == 0:
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss {np.mean(running[-50:]):.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"elapsed {el / 60:.1f} min, eta {el / step * (args.steps - step) / 60:.1f} min", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ema.apply_to(model)
            v = validate(model, val_loader, device)
            tag = ""
            if v[0] < best_absrel:
                best_absrel = v[0]
                save_model(model, os.path.join(args.out_dir, "best_model_ema.pt"))
                tag = "  <- best, saved"
            save_model(model, os.path.join(args.out_dir, "last_model_ema.pt"))
            ema.restore(model)
            model.train()
            print(f"[step {step}] val AbsRel {v[0]:.4f} RMSE {v[1]:.4f} a1 {v[2]:.4f}{tag}", flush=True)
            log.write(f"{step},{np.mean(running[-args.eval_every:]):.6f},{v[0]:.6f},{v[1]:.6f},{v[2]:.6f}\n")
            log.flush()
    log.close()
    print("done; best val AbsRel", best_absrel)


if __name__ == "__main__":
    main()
