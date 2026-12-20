"""Geometric losses for fine-tuning the depth network for visual odometry.

Both losses work on metric depth maps (B,H,W) with pinhole intrinsics K (B,3,3), optical camera
convention (x right, y down, z forward).

* geometric_consistency: depth A, moved into camera B with the relative pose T_BA (A->B), must agree
  with depth B at the reprojected pixel (normalised difference, as in SC-SfMLearner). Pixels are
  only used where the ground-truth depths agree under the same pose (gt_weight), which rejects
  occlusions, moving objects, VICON noise and frames where the pose is simply wrong.
* normal_loss: surface normals of the prediction vs. normals of the ground truth (1 - cos), so that
  walls stay flat and corners stay sharp, which point-to-plane ICP relies on.
"""
import torch
import torch.nn.functional as F


def pixel_grid(H, W, device):
    v, u = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                          torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack([u, v, torch.ones_like(u)], 0).view(3, -1)          # (3,HW)


def backproject(depth, K):
    """depth (B,H,W) -> points (B,3,HW) in the camera frame."""
    B, H, W = depth.shape
    rays = torch.linalg.inv(K) @ pixel_grid(H, W, depth.device)            # (B,3,HW)
    return rays * depth.view(B, 1, -1)


def warp(depth_a, K, T_ba):
    """Move depth A into camera B. Returns (uv grid for grid_sample (B,H,W,2), z in B (B,H,W), inside (B,H,W))."""
    B, H, W = depth_a.shape
    X = backproject(depth_a, K)
    X = T_ba[:, :3, :3] @ X + T_ba[:, :3, 3:]
    z = X[:, 2]
    uv = (K @ X)[:, :2] / z.clamp_min(1e-3).unsqueeze(1)
    u, v = uv[:, 0].view(B, H, W), uv[:, 1].view(B, H, W)
    inside = (u > 0) & (u < W - 1) & (v > 0) & (v < H - 1) & (z.view(B, H, W) > 0.1)
    grid = torch.stack([2 * u / (W - 1) - 1, 2 * v / (H - 1) - 1], -1)
    return grid, z.view(B, H, W), inside


def sample(depth, grid, mode="bilinear"):
    return F.grid_sample(depth.unsqueeze(1), grid, mode=mode, padding_mode="zeros", align_corners=True)[:, 0]


@torch.no_grad()
def gt_weight(gt_a, gt_b, K, T_ba, max_diff=0.05):
    """Pixels of A whose GT depth, moved into B, agrees with GT depth of B (and both are valid)."""
    grid, z, inside = warp(gt_a, K, T_ba)
    db = sample(gt_b, grid, mode="nearest")
    diff = (z - db).abs() / (z + db).clamp_min(1e-3)
    return (inside & (gt_a > 0) & (db > 0) & (diff < max_diff)).float(), diff


def geometric_consistency(pred_a, pred_b, K, T_ba, weight):
    grid, z, inside = warp(pred_a, K, T_ba)
    db = sample(pred_b, grid)
    diff = (z - db).abs() / (z + db).clamp_min(1e-3)
    w = weight * inside.float()
    return (diff * w).sum() / w.sum().clamp_min(1.0)


def normals(depth, K, step=2):
    """Surface normals (B,3,H,W) from a depth map, by finite differences over `step` pixels."""
    B, H, W = depth.shape
    X = backproject(depth, K).view(B, 3, H, W)
    dx = X[:, :, :, step:] - X[:, :, :, :-step]
    dy = X[:, :, step:, :] - X[:, :, :-step, :]
    dx = dx[:, :, : H - step, :]
    dy = dy[:, :, :, : W - step]
    n = torch.cross(dx, dy, dim=1)
    return F.normalize(n, dim=1, eps=1e-6)


def normal_loss(pred, gt, mask, K, step=2, smooth=3):
    """1 - cos(normal_pred, normal_gt) on pixels where the GT neighbourhood is fully valid."""
    if smooth > 1:   # sensor depth is noisy: compare normals of lightly smoothed maps
        pad = smooth // 2
        m = mask.unsqueeze(1)
        den = F.avg_pool2d(m, smooth, 1, pad)
        gt_s = (F.avg_pool2d(gt.unsqueeze(1) * m, smooth, 1, pad) / den.clamp_min(1e-6))[:, 0]
        full = (den[:, 0] > 0.999).float()
    else:
        gt_s, full = gt, mask
    n_p = normals(pred, K, step)
    n_g = normals(gt_s, K, step)
    H, W = pred.shape[1:]
    valid = (full[:, : H - step, : W - step] * full[:, step:, : W - step] * full[:, : H - step, step:])
    cos = (n_p * n_g).sum(1)
    return ((1 - cos) * valid).sum() / valid.sum().clamp_min(1.0)
