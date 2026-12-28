"""Fine-tune the depth network for visual odometry: multi-view geometric consistency + surface normals.

The original loss only scores each frame on its own (SILog/SSIM/...). Odometry needs more: the same
wall must get the same depth in consecutive frames, and flat surfaces must stay flat. Each training
step therefore uses a PAIR of clips from one sequence, ending at frames a = k-s and b = k (s random in
[min_gap, max_gap]), with the VICON relative pose between them (calibrated optical frame, see
ros2_ws/.../core.py), and adds to the usual per-frame loss:

  lambda_geo    * geometric consistency (pred A moved into B vs pred B, and B -> A)
  lambda_normal * normal loss (pred normals vs GT normals)

Pixels count in the consistency term only where the GT depths agree under the same pose, so VICON
noise, occlusions and recording gaps are ignored; pairs across a recording gap are never drawn.
Pairs are drawn more often where the camera rotates (the weak case for odometry). One ordinary clip
from the whole train list (also the sequences without poses) is added to every step so the model
does not forget them.

Trains only on the train list; validation (AbsRel on a subset of valid.txt) only decides which
checkpoints are kept, exactly like finetune.py.

Example (repo root):
  ~/t2d_venv/bin/python liquid_network/finetune_geo.py --root ~/datasets/thermal-to-depth/dataset/train \
      --init_checkpoint checkpoints/eff_liq_rat_64/best_model_ema.pt --steps 3000 --out_dir checkpoints/ft_geo
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, Subset, WeightedRandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ros2_ws", "src", "thermal_depth_sim"))
from thermal_depth_sim import core, odometry  # noqa: E402

import geo_losses as G  # noqa: E402
from dataset import (SequenceThermalDepthDataset, _make_mask, _read_depth_npy, _read_thermal_14bit,  # noqa: E402
                     _resize_pair, _sorted_image_list, _sorted_npy_list)
from loss_functions import combined_loss_seq  # noqa: E402
from model import get_model  # noqa: E402
from utils import evaluate_metrics, save_model  # noqa: E402

H, W = 256, 320


# load_weights / validate / EMA as in finetune.py and train.py (imported there with tensorboard, which
# the inference venv does not have)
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
        pred = model(batch["thermal_seq"].to(device), decode_all=False)[0][0].squeeze(1)
        m = evaluate_metrics(pred, batch["depth"].to(device), batch["mask"].to(device))
        vals.append([m["abs_rel"], m["rmse"], m["a1"]])
    return np.mean(np.array(vals, dtype=np.float64), axis=0)


def set_train(model, freeze_bn):
    """model.train(), but BatchNorm keeps its running statistics when freeze_bn (tiny, correlated batches)."""
    model.train()
    if freeze_bn:
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model):
        self._backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**self._backup, **self.shadow}, strict=False)

    @torch.no_grad()
    def restore(self, model):
        model.load_state_dict(self._backup, strict=True)
        self._backup = None


class PairDataset(Dataset):
    """Two clips of one sequence ending at frames a < b, with K and the relative pose T_ba (a -> b)."""

    def __init__(self, root, names, seq_len=5, min_gap=3, max_gap=10, rot_weight=0.2):
        self.seq_len, self.min_gap, self.max_gap = seq_len, min_gap, max_gap
        self.seqs, self.index, self.weights = [], [], []
        for name in names:
            path = os.path.join(root, name)
            if not os.path.isfile(os.path.join(path, "poses_T.txt")):
                continue
            seq = core.ThermalSequence(path, pose_offset=1)
            th, dp = _sorted_image_list(os.path.join(path, "Thermal")), _sorted_npy_list(os.path.join(path, "Depth_T"))
            n = min(len(th), len(dp), len(seq))
            T = np.array([seq.pose(i) for i in range(n)])
            ok = odometry.valid_gt_mask(T[:, :3, 3], rotations=T[:, :3, :3])
            for lo, hi in odometry.detect_gaps(T, ok):           # frames inside a recording gap
                ok[lo:hi] = False
            # a pair (k - s, k) is usable when every frame between them has a good VICON pose
            bad = np.concatenate([[0], np.cumsum(~ok)])
            K = core.scale_intrinsics(seq.K, (seq.height, seq.width), (H, W)).astype(np.float32)
            sid = len(self.seqs)
            self.seqs.append({"name": name, "th": th, "dp": dp, "T": T, "K": K, "bad": bad})
            for k in range(seq_len - 1 + max_gap, n):
                if bad[k + 1] - bad[k - max_gap] == 0:
                    rel = np.linalg.inv(T[k]) @ T[k - 5]
                    ang = odometry.rot_angle_deg(rel)
                    self.index.append((sid, k))
                    self.weights.append(1.0 + rot_weight * min(ang, 15.0))
        self.weights = np.array(self.weights)

    def __len__(self):
        return len(self.index)

    def _clip(self, s, end):
        ths, dps = [], []
        for i in range(end - self.seq_len + 1, end + 1):
            th, dp = _resize_pair(_read_thermal_14bit(s["th"][i]), _read_depth_npy(s["dp"][i]), (H, W))
            ths.append(th[None])
            dps.append(dp)
        return np.stack(ths), dps[-1]

    def __getitem__(self, idx):
        sid, b = self.index[idx]
        s = self.seqs[sid]
        a = b - random.randint(self.min_gap, self.max_gap)
        xa, da = self._clip(s, a)
        xb, db = self._clip(s, b)
        T_ba = (np.linalg.inv(s["T"][b]) @ s["T"][a]).astype(np.float32)
        return {"xa": torch.from_numpy(xa), "xb": torch.from_numpy(xb),
                "da": torch.from_numpy(da), "db": torch.from_numpy(db),
                "ma": torch.from_numpy(_make_mask(da)), "mb": torch.from_numpy(_make_mask(db)),
                "K": torch.from_numpy(s["K"]), "T_ba": torch.from_numpy(T_ba)}


def base_loss(pred, gt, mask, image):
    return combined_loss_seq(pred, gt, mask, image=image, alpha=0.9, beta=0.4, gamma=0.1, delta=0.0, theta=0.1,
                             temporal_lambda=0.0)


@torch.no_grad()
def geo_metrics(model, loader, device, n_batches=40):
    """Consistency of the PREDICTIONS between the two frames of a pair, and normal error (diagnostic)."""
    model.eval()
    cons, nerr = [], []
    for i, p in enumerate(loader):
        if i >= n_batches:
            break
        p = {k: v.to(device) for k, v in p.items()}
        B = p["xa"].shape[0]
        pred = model(torch.cat([p["xa"], p["xb"]]), decode_all=False)[0][0].squeeze(1)
        pa, pb = pred[:B], pred[B:]
        w, _ = G.gt_weight(p["da"], p["db"], p["K"], p["T_ba"])
        cons.append(float(G.geometric_consistency(pa, pb, p["K"], p["T_ba"], w)))
        nerr.append(float(G.normal_loss(pa, p["da"], p["ma"], p["K"])))
    return float(np.mean(cons)), float(np.mean(nerr))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--train_list", default=None)
    ap.add_argument("--val_list", default=None)
    ap.add_argument("--init_checkpoint", required=True)
    ap.add_argument("--out_dir", default="checkpoints/ft_geo")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr_min", type=float, default=1e-6)
    ap.add_argument("--lambda_geo", type=float, default=2.0)
    ap.add_argument("--lambda_normal", type=float, default=0.2)
    ap.add_argument("--plain_clips", type=int, default=1, help="ordinary clips added to every step (no forgetting)")
    ap.add_argument("--plain_root", default=None, help="take the ordinary clips from another dataset (default: --root)")
    ap.add_argument("--plain_list", default=None)
    ap.add_argument("--min_gap", type=int, default=3)
    ap.add_argument("--max_gap", type=int, default=10)
    ap.add_argument("--rot_weight", type=float, default=0.2, help="pair weight = 1 + rot_weight * rotation (deg, 5 frames)")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--val_stride", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--freeze_bn", action="store_true", help="keep BatchNorm running statistics fixed")
    ap.add_argument("--start_step", type=int, default=0,
                    help="continue an interrupted run at this step (init_checkpoint = its ema_step file, or last_state.pt "
                         "in out_dir when it was saved at this step: then optimiser and EMA are restored too)")
    args = ap.parse_args()

    args.seed += args.start_step                                  # other clips than the first part of the run
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_list = args.train_list or os.path.join(args.root, "train.txt")
    val_list = args.val_list or os.path.join(args.root, "valid.txt")
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    names = [ln.strip() for ln in open(train_list) if ln.strip() and not ln.startswith("#")]
    pairs = PairDataset(args.root, names, args.seq_len, args.min_gap, args.max_gap, args.rot_weight)
    print(f"pair clips {len(pairs)} from {[s['name'] for s in pairs.seqs]}", flush=True)
    pair_loader = DataLoader(pairs, batch_size=1, num_workers=args.workers, drop_last=True, pin_memory=True,
                             sampler=WeightedRandomSampler(pairs.weights, args.steps, replacement=True),
                             persistent_workers=args.workers > 0)
    plain_root = args.plain_root or args.root
    plain_list = args.plain_list or (os.path.join(plain_root, "train.txt") if args.plain_root else train_list)
    plain = SequenceThermalDepthDataset(plain_root, plain_list, seq_len=args.seq_len, return_last_only=True,
                                        augment_flip=True)
    plain_iter = iter(DataLoader(plain, batch_size=max(1, args.plain_clips), num_workers=2, drop_last=True,
                                 sampler=RandomSampler(plain, replacement=True,
                                                       num_samples=args.steps * max(1, args.plain_clips)),
                                 persistent_workers=True)) if args.plain_clips > 0 else None
    val_full = SequenceThermalDepthDataset(args.root, val_list, seq_len=args.seq_len, return_last_only=True)
    val_loader = DataLoader(Subset(val_full, list(range(0, len(val_full), args.val_stride))), batch_size=4,
                            num_workers=args.workers)
    # fixed diagnostic pairs (train sequences, deterministic)
    diag = Subset(pairs, list(range(0, len(pairs), max(1, len(pairs) // 40)))[:40])
    diag_loader = DataLoader(diag, batch_size=1, shuffle=False, num_workers=2)

    model = get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                      temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(device)
    load_weights(model, args.init_checkpoint)
    ema = EMA(model, decay=0.999)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    last = os.path.join(args.out_dir, "last_state.pt")
    if args.start_step and os.path.isfile(last):
        st = torch.load(last, map_location=device, weights_only=True)
        if st["step"] == args.start_step:
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            ema.shadow = st["ema"]
            print("restored", last, flush=True)
    for gr in opt.param_groups:
        gr["initial_lr"] = args.lr
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, last_epoch=args.start_step - 1 if args.start_step else -1, lr_lambda=lambda s: (args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * s / args.steps))) / args.lr)

    v0 = validate(model, val_loader, device)
    g0 = geo_metrics(model, diag_loader, device)
    print(f"[step {args.start_step}] val AbsRel {v0[0]:.4f} RMSE {v0[1]:.4f} a1 {v0[2]:.4f} | train-pair consistency {g0[0]:.4f} "
          f"normal {g0[1]:.4f} (initial)", flush=True)
    log = open(os.path.join(args.out_dir, "log.csv"), "a" if args.start_step else "w")
    if not args.start_step:
        log.write("step,loss,base,geo,normal,val_abs_rel,val_rmse,val_a1,pair_consistency,pair_normal\n")
        log.write(f"0,,,,,{v0[0]:.6f},{v0[1]:.6f},{v0[2]:.6f},{g0[0]:.6f},{g0[1]:.6f}\n")
    best_absrel = v0[0]

    set_train(model, args.freeze_bn)
    t0, hist = time.time(), []
    for step, p in enumerate(pair_loader, start=args.start_step + 1):
        p = {k: v.to(device, non_blocking=True) for k, v in p.items()}
        x = torch.cat([p["xa"], p["xb"]])
        gts, masks = torch.cat([p["da"], p["db"]]), torch.cat([p["ma"], p["mb"]])
        n_plain = 0
        if plain_iter is not None:
            q = next(plain_iter)
            x = torch.cat([x, q["thermal_seq"].to(device)])
            gts, masks = torch.cat([gts, q["depth"].to(device)]), torch.cat([masks, q["mask"].to(device)])
            n_plain = q["depth"].shape[0]
        pred_list, x_last, _ = model(x, decode_all=False)[:3]
        pred = pred_list[0].squeeze(1)
        l_base = base_loss(pred, gts, masks, x_last)
        pa, pb = pred[0:1], pred[1:2]
        w_ab, _ = G.gt_weight(p["da"], p["db"], p["K"], p["T_ba"])
        T_ab = torch.linalg.inv(p["T_ba"])
        w_ba, _ = G.gt_weight(p["db"], p["da"], p["K"], T_ab)
        l_geo = 0.5 * (G.geometric_consistency(pa, pb, p["K"], p["T_ba"], w_ab)
                       + G.geometric_consistency(pb, pa, p["K"], T_ab, w_ba))
        l_nrm = G.normal_loss(pred[:2], gts[:2], masks[:2], torch.cat([p["K"], p["K"]]))
        loss = l_base + args.lambda_geo * l_geo + args.lambda_normal * l_nrm
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        hist.append([float(loss), float(l_base), float(l_geo), float(l_nrm)])

        if step % 50 == 0:
            el = time.time() - t0
            m = np.mean(hist[-50:], axis=0)
            print(f"step {step}/{args.steps} loss {m[0]:.4f} (base {m[1]:.4f} geo {m[2]:.4f} normal {m[3]:.4f}) "
                  f"lr {sched.get_last_lr()[0]:.2e} {el / 60:.1f} min, eta {el / (step - args.start_step) * (args.steps - step) / 60:.0f} min"
                  + (f", {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if device.type == "cuda" else ""),
                  flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ema.apply_to(model)
            v = validate(model, val_loader, device)
            g = geo_metrics(model, diag_loader, device)
            save_model(model, os.path.join(args.out_dir, f"ema_step{step}.pt"))
            tag = ""
            if v[0] < best_absrel:
                best_absrel = v[0]
                save_model(model, os.path.join(args.out_dir, "best_model_ema.pt"))
                tag = "  <- best AbsRel"
            ema.restore(model)
            torch.save({"step": step, "model": model.state_dict(), "ema": ema.shadow, "opt": opt.state_dict()}, last)
            set_train(model, args.freeze_bn)
            m = np.mean(hist[-args.eval_every:], axis=0)
            print(f"[step {step}] val AbsRel {v[0]:.4f} RMSE {v[1]:.4f} a1 {v[2]:.4f} | train-pair consistency "
                  f"{g[0]:.4f} normal {g[1]:.4f}{tag}", flush=True)
            log.write(f"{step},{m[0]:.6f},{m[1]:.6f},{m[2]:.6f},{m[3]:.6f},{v[0]:.6f},{v[1]:.6f},{v[2]:.6f},"
                      f"{g[0]:.6f},{g[1]:.6f}\n")
            log.flush()
        if step == args.steps:
            break
    log.close()
    print("done; best val AbsRel", best_absrel)


if __name__ == "__main__":
    main()
