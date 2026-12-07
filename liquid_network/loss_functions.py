# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------
# Helpers
# --------------------------------
def masked_l1_loss(pred, gt, mask, eps=1e-6):
    """Mean |pred-gt| over valid mask."""
    diff = (pred - gt).abs()
    if mask is None:
        return diff.mean()
    num = (diff * mask).sum()
    den = mask.sum().clamp_min(eps)
    return num / den

def silog_loss(pred, gt, mask=None, lam=0.85, eps=1e-6):
    """
    Scale-Invariant Log RMSE (Silog)
    silog = sqrt( (1/n) sum (d^2) - lam * ( (1/n) sum d )^2 ), d = log(pred) - log(gt)
    """
    if mask is not None:
        pred = pred[mask > 0]
        gt   = gt[mask > 0]
    pred = pred.clamp_min(eps)
    gt   = gt.clamp_min(eps)
    d = (pred.log() - gt.log())
    mse = (d ** 2).mean()
    bias = (d.mean()) ** 2
    return torch.sqrt((mse - lam * bias).clamp_min(0.0))*10

def ssim(x, y, C1=0.01**2, C2=0.03**2):
    """SSIM on single-channel images; returns dissimilarity (1-ssim)/2."""
    # expect (B,1,H,W)
    pad = 1
    mu_x = F.avg_pool2d(x, 3, 1, pad)
    mu_y = F.avg_pool2d(y, 3, 1, pad)
    sigma_x  = F.avg_pool2d(x * x, 3, 1, pad) - mu_x * mu_x
    sigma_y  = F.avg_pool2d(y * y, 3, 1, pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, pad) - mu_x * mu_y
    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
    ssim_map = ssim_n / (ssim_d + 1e-6)
    return torch.clamp((1 - ssim_map) / 2, 0, 1)

def ssim_loss(pred, gt, mask=None):
    """Mean SSIM dissimilarity on (B,1,H,W)."""
    if pred.dim() == 3: pred = pred.unsqueeze(1)
    if gt.dim()   == 3: gt   = gt.unsqueeze(1)
    loss_map = ssim(pred, gt)
    if mask is None:
        return loss_map.mean()
    if mask.dim() == 3: mask = mask.unsqueeze(1)
    return (loss_map * mask).sum() / mask.sum().clamp_min(1e-6)

def gradient_x(img):  # (B,1,H,W)
    gx = img[:, :, :, 1:] - img[:, :, :, :-1]
    return F.pad(gx, (0,1,0,0))

def gradient_y(img):
    gy = img[:, :, 1:, :] - img[:, :, :-1, :]
    return F.pad(gy, (0,0,0,1))

def edge_aware_smoothness(depth, image=None):
    """
    Depth smoothness with optional image-guidance.
    depth: (B,1,H,W) or (B,H,W)
    image: (B,1,H,W) normalized [0,1] (optional)
    """
    if depth.dim() == 3: depth = depth.unsqueeze(1)
    dx = gradient_x(depth)
    dy = gradient_y(depth)
    if image is not None:
        if image.dim() == 3: image = image.unsqueeze(1)
        wx = torch.exp(-torch.mean(torch.abs(gradient_x(image)), dim=1, keepdim=True))
        wy = torch.exp(-torch.mean(torch.abs(gradient_y(image)), dim=1, keepdim=True))
        dx = dx * wx
        dy = dy * wy
    return (dx.abs().mean() + dy.abs().mean()) * 0.5

def berhu_loss(pred, gt, mask=None):
    """Reverse Huber (BerHu) loss over valid pixels."""
    diff = (pred - gt).abs()
    if mask is not None:
        diff = diff[mask > 0]
    if diff.numel() == 0:
        return pred.new_tensor(0.0)
    c = 0.2 * diff.max().detach()
    l1 = diff[diff <= c]
    l2 = diff[diff >  c]
    berhu = l1.sum()
    if l2.numel() > 0:
        berhu = berhu + ((l2**2 + c**2) / (2*c)).sum()
    return berhu / diff.numel()

def ordinal_loss(pred, gt, mask=None, tau=0.15, num_pairs=4096):
    """Pairwise ranking loss over valid pixels with sufficiently different GT depth."""
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    if gt.dim() == 4:
        gt = gt.squeeze(1)
    if mask is not None and mask.dim() == 4:
        mask = mask.squeeze(1)

    pred = pred.flatten(1)
    gt = gt.flatten(1)
    mask = (gt > 0) if mask is None else (mask.flatten(1) > 0) & (gt > 0)
    batch_losses = []

    for b in range(pred.shape[0]):
        valid_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(1)
        if valid_idx.numel() < 2:
            continue
        count = min(num_pairs, max(256, valid_idx.numel()))
        a = valid_idx[torch.randint(valid_idx.numel(), (count,), device=pred.device)]
        c = valid_idx[torch.randint(valid_idx.numel(), (count,), device=pred.device)]
        gt_delta = gt[b, a] - gt[b, c]
        keep = gt_delta.abs() > tau
        if keep.any():
            rank = gt_delta[keep].sign()
            pred_delta = pred[b, a[keep]] - pred[b, c[keep]]
            batch_losses.append(F.softplus(-rank * pred_delta).mean())

    if not batch_losses:
        return pred.new_tensor(0.0)
    return torch.stack(batch_losses).mean()

# --------------------------------
# Composite (frame-wise)
# --------------------------------
def combined_loss(pred, gt, mask=None, image=None,
                  alpha=1.0,   # L1 or SILog weight (we'll use SILog by default)
                  beta=0.15,   # SSIM
                  gamma=0.10,  # smoothness
                  delta=0.25,  # BerHu
                  theta=0.00,  # Ordinal
                  use_silog=True):
    """
    Weighted sum of per-frame losses. pred, gt, mask are (B,H,W) or (B,1,H,W).
    """
    if pred.dim() == 3: pred = pred.unsqueeze(1)
    if gt.dim()   == 3: gt   = gt.unsqueeze(1)
    if mask is not None and mask.dim() == 3:
        mask = mask.unsqueeze(1)

    # core terms
    l_core = silog_loss(pred, gt, mask, lam=0.85) if use_silog else masked_l1_loss(pred, gt, mask)
    l_ssim = ssim_loss(pred, gt, mask)
    l_smth = edge_aware_smoothness(pred, image)
    l_berh = berhu_loss(pred, gt, mask)
    l_ord  = ordinal_loss(pred, gt, mask)

    total = (alpha * l_core) + (beta * l_ssim) + (gamma * l_smth) + (delta * l_berh) + (theta * l_ord)
    return total

# --------------------------------
# Temporal consistency (NAIVE ONLY)
# --------------------------------
def _safe_squeeze(x):
    return x.squeeze(1) if x.dim() == 4 and x.shape[1] == 1 else x

def _mask_and(m1, m2):
    if m1 is None and m2 is None: return None
    if m1 is None: return m2
    if m2 is None: return m1
    return (m1 > 0).float() * (m2 > 0).float()

def _l1_mean(x, w=None, eps=1e-6):
    if w is None: return x.abs().mean()
    return (x.abs() * w).sum() / w.sum().clamp_min(eps)

def _log_diff(a, b, eps=1e-6):
    return (a.clamp_min(eps).log() - b.clamp_min(eps).log())

def temporal_consistency_pair(pred_t, pred_tm1, mask_t=None, mask_tm1=None, t_mode="l1"):
    """
    NAIVE pairwise temporal penalty (NO WARP).
    t_mode: "l1" for |D_t - D_{t-1}|, "si" for |log D_t - log D_{t-1}|
    """
    Dt  = _safe_squeeze(pred_t)
    Dm1 = _safe_squeeze(pred_tm1)
    M = _mask_and(mask_t, mask_tm1)
    if t_mode == "si":
        diff = _log_diff(Dt, Dm1)
    else:
        diff = Dt - Dm1
    return _l1_mean(diff, M)

def temporal_consistency_loss_naive(pred_seq, mask_seq=None, t_mode="l1"):
    """
    NAIVE temporal consistency over a sequence (NO WARP).
    pred_seq: list/tuple of length T with tensors (B,1,H,W) or (B,H,W)
              or a tensor (B,T,1,H,W)/(T,B,1,H,W)
    mask_seq: same structure (optional)
    """
    # normalize inputs
    if isinstance(pred_seq, (list, tuple)):
        seq = pred_seq
    elif torch.is_tensor(pred_seq):
        assert pred_seq.dim() == 5, "pred_seq tensor must be 5D"
        if pred_seq.shape[0] < pred_seq.shape[1]:   # (B,T,1,H,W)
            seq = [pred_seq[:, t] for t in range(pred_seq.shape[1])]
        else:                                       # (T,B,1,H,W)
            seq = [pred_seq[t] for t in range(pred_seq.shape[0])]
    else:
        raise TypeError("pred_seq must be list/tuple or 5D tensor")

    if mask_seq is None:
        masks = [None] * len(seq)
    elif isinstance(mask_seq, (list, tuple)):
        masks = mask_seq
    elif torch.is_tensor(mask_seq):
        if mask_seq.dim() == 5:  # (B,T,1,H,W) or (T,B,1,H,W)
            if mask_seq.shape[0] < mask_seq.shape[1]:
                masks = [mask_seq[:, t] for t in range(mask_seq.shape[1])]
            else:
                masks = [mask_seq[t] for t in range(mask_seq.shape[0])]
        elif mask_seq.dim() == 4:  # (B,T,H,W) or (T,B,H,W)
            if mask_seq.shape[0] < mask_seq.shape[1]:
                masks = [mask_seq[:, t] for t in range(mask_seq.shape[1])]
            else:
                masks = [mask_seq[t] for t in range(mask_seq.shape[0])]
        else:
            raise ValueError("mask_seq must be 4D or 5D when provided as a tensor.")
    else:
        raise TypeError("mask_seq must be list/tuple or 5D tensor")

    total = 0.0
    count = 0
    for t in range(1, len(seq)):
        total = total + temporal_consistency_pair(seq[t], seq[t-1], masks[t], masks[t-1], t_mode=t_mode)
        count += 1
    return total / max(1, count)

def combined_loss_seq(pred, gt, mask, image=None,
                      alpha=1.0, beta=0.15, gamma=0.10, delta=0.25, theta=0.00,
                      temporal_lambda: float = 0.0,
                      pred_seq=None, mask_seq=None, t_mode: str = "l1",
                      temporal: dict = None,  # backward-compat only
                      use_silog: bool = True):
    """
    Frame-wise combined_loss + OPTIONAL temporal consistency (NAIVE only).
    Use either the explicit args (recommended):
        temporal_lambda, pred_seq, mask_seq, t_mode
    or pass a legacy `temporal` dict with keys:
        {"lambda": float, "pred_seq": ..., "mask_seq": ..., "t_mode": "l1"|"si"}
    """
    # base per-frame loss
    base = combined_loss(pred, gt, mask, image,
                         alpha=alpha, beta=beta, gamma=gamma, delta=delta, theta=theta,
                         use_silog=use_silog)

    # backward-compat: read from `temporal` if provided
    if temporal is not None:
        temporal_lambda = float(temporal.get("lambda", temporal_lambda))
        pred_seq = temporal.get("pred_seq", pred_seq)
        mask_seq = temporal.get("mask_seq", mask_seq)
        t_mode = temporal.get("t_mode", t_mode)

    # add naive temporal term if requested
    if temporal_lambda > 0.0 and pred_seq is not None:
        ltemp = temporal_consistency_loss_naive(pred_seq, mask_seq=mask_seq, t_mode=t_mode)
        return base + temporal_lambda * ltemp

    return base
