"""ROS-independent core of the thermal-to-depth simulation.

Everything here works with plain numpy / torch so it can be tested without ROS:
  * ThermalSequence  - reads one dataset sequence (Thermal, Depth_T, cam_T.txt, poses_T.txt)
  * DepthEstimator   - T-RefNet (PreNormalizeNet) + EfficientNet-B0 + Liquid recurrent block + decoder
  * backproject      - depth map + intrinsics -> XYZ points (camera optical frame)
  * metrics / colour helpers
"""
import os
import re
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


def natural_key(text):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(text))]


# --------------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------------
class ThermalSequence:
    """One sequence folder: <seq>/Thermal/*.png, <seq>/Depth_T/*.npy, optional cam_T.txt, poses_T.txt.

    Frames are paired by file stem (1.png <-> 1.npy) and ordered numerically (1, 2, ..., 10),
    never by plain string order.
    """

    def __init__(self, seq_dir, pose_offset=0):
        self.dir = Path(seq_dir)
        th_dir, dp_dir = self.dir / "Thermal", self.dir / "Depth_T"
        if not th_dir.is_dir():
            raise FileNotFoundError(f"Missing Thermal folder: {th_dir}")
        thermal = {p.stem: p for p in th_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
        depth = {p.stem: p for p in dp_dir.glob("*.npy")} if dp_dir.is_dir() else {}
        self.stems = sorted(thermal, key=natural_key)
        self.thermal_paths = [thermal[s] for s in self.stems]
        self.depth_paths = [depth.get(s) for s in self.stems]
        self.unpaired_depth = len(set(depth) - set(thermal))

        first = cv2.imread(str(self.thermal_paths[0]), cv2.IMREAD_UNCHANGED)
        self.height, self.width = first.shape[:2]
        self.K = self._read_intrinsics(self.dir / "cam_T.txt")
        self.poses = self._read_poses(self.dir / "poses_T.txt")
        self.pose_offset = int(pose_offset)

    def __len__(self):
        return len(self.stems)

    def _read_intrinsics(self, path):
        if not path.is_file():
            return None
        K = np.loadtxt(path).reshape(3, 3).astype(np.float64)
        # The dataset stores K multiplied by a scalar (K[2,2] == 0.5); normalise it so K[2,2] == 1.
        return K / K[2, 2]

    @staticmethod
    def _read_poses(path):
        """KITTI-style 3x4 rows -> list of 4x4 camera-to-world matrices."""
        if not path.is_file():
            return None
        rows = np.loadtxt(path).reshape(-1, 12)
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        poses[:, :3, :4] = rows.reshape(-1, 3, 4)
        return poses

    def pose(self, idx):
        """Pose for frame idx (None if the sequence has no poses).

        poses_T.txt has one row fewer than the number of frames; pose_offset decides whether row k
        belongs to frame k (offset 0) or frame k+1 (offset 1). Out-of-range indices are clamped.
        """
        if self.poses is None:
            return None
        k = int(np.clip(idx - self.pose_offset, 0, len(self.poses) - 1))
        return self.poses[k]

    def read_raw(self, idx):
        img = cv2.imread(str(self.thermal_paths[idx]), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Cannot read {self.thermal_paths[idx]}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def read_gt(self, idx):
        p = self.depth_paths[idx]
        return None if p is None else np.load(p).astype(np.float32)


def normalize_thermal(raw, height, width):
    """Same preprocessing as training (liquid_network/dataset.py): 14-bit -> [0,1], INTER_AREA resize."""
    img = raw.astype(np.float32)
    max_val = 16383.0 if img.max() <= 16383 else 65535.0
    img = np.clip(img / max_val, 0.0, 1.0)
    if img.shape != (height, width):
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return img


def scale_intrinsics(K, src_hw, dst_hw):
    sy, sx = dst_hw[0] / src_hw[0], dst_hw[1] / src_hw[1]
    K = K.copy()
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return K


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
class DepthEstimator:
    """Wraps DispNetSeq from liquid_network/. Keeps a sliding window of the last seq_len frames."""

    def __init__(self, repo_root, checkpoint, device="auto", seq_len=5, height=256, width=320,
                 temporal_ch=128, liquid_hidden=64, encoder="efficientnet_b0"):
        import torch
        self.torch = torch
        liquid_dir = Path(repo_root) / "liquid_network"
        if not liquid_dir.is_dir():
            raise FileNotFoundError(f"liquid_network not found under repo_root: {repo_root}")
        if str(liquid_dir) not in sys.path:
            sys.path.insert(0, str(liquid_dir))
        from model import get_model

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.seq_len, self.height, self.width = int(seq_len), int(height), int(width)

        self.model = get_model(pretrained=False, num_channel=1, encoder_variant=encoder, sequence=True,
                               temporal_ch=int(temporal_ch), use_prenorm=True,
                               liquid_hidden=int(liquid_hidden)).to(self.device)
        state = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state_dict", state))
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.window = deque(maxlen=self.seq_len)

    def reset(self):
        self.window.clear()

    def step(self, frame01):
        """Push one normalised frame (H,W in [0,1]); returns (refined, depth) for that frame.

        refined = T-RefNet (PreNormalizeNet) output of the newest frame, values in [0,1]
        depth   = predicted depth in metres, float32 (H,W)
        Until seq_len frames have arrived, the window is padded with the oldest frame.
        """
        torch = self.torch
        self.window.append(frame01.astype(np.float32))
        frames = list(self.window)
        while len(frames) < self.seq_len:
            frames.insert(0, frames[0])
        x = torch.from_numpy(np.stack(frames))[None, :, None].to(self.device)  # [1,T,1,H,W]
        with torch.no_grad():
            depth_list, refined, *_ = self.model(x, decode_all=False)
        depth = depth_list[0] if isinstance(depth_list, (list, tuple)) else depth_list
        depth = depth.squeeze().float().cpu().numpy()
        refined = refined.squeeze().float().cpu().numpy()
        if depth.shape != (self.height, self.width):
            depth = cv2.resize(depth, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return refined, depth.astype(np.float32)


# --------------------------------------------------------------------------------------------
# Geometry, metrics, visualisation
# --------------------------------------------------------------------------------------------
def backproject(depth, K, stride=1, min_depth=0.05, max_depth=20.0):
    """Pinhole back-projection. Returns (N,3) float32 XYZ in the camera optical frame
    (x right, y down, z forward) and the (rows, cols) of the kept pixels."""
    h, w = depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[v, u]
    keep = np.isfinite(z) & (z > min_depth) & (z < max_depth)
    u, v, z = u[keep].astype(np.float32), v[keep].astype(np.float32), z[keep].astype(np.float32)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1).astype(np.float32), (v.astype(int), u.astype(int))


def depth_metrics(gt, pred):
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
    if valid.sum() == 0:
        return None
    g, p = gt[valid], pred[valid]
    ratio = np.maximum(g / p, p / g)
    return {
        "abs_rel": float(np.mean(np.abs(g - p) / g)),
        "rmse": float(np.sqrt(np.mean((g - p) ** 2))),
        "mae": float(np.mean(np.abs(g - p))),
        "delta1": float(np.mean(ratio < 1.25)),
        "valid_px": int(valid.sum()),
    }


def to_u8_percentile(img, lo_pct=1.0, hi_pct=99.0):
    lo, hi = np.percentile(img, lo_pct), np.percentile(img, hi_pct)
    return (np.clip((img - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def colorize_depth(depth, d_min, d_max, invalid_black=True):
    """BGR uint8 inferno colour map with a fixed metric range (same colours for GT and prediction)."""
    scaled = np.clip((depth - d_min) / (d_max - d_min + 1e-8), 0, 1)
    bgr = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    if invalid_black:
        bgr[~(np.isfinite(depth) & (depth > 0))] = 0
    return bgr


def colorize_error(gt, pred, max_err=1.0):
    err = np.abs(gt - pred)
    bgr = cv2.applyColorMap((np.clip(err / max_err, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    bgr[~(np.isfinite(gt) & (gt > 0))] = 0
    return bgr


def default_repo_root():
    """Repo root = folder that contains liquid_network/, searched upwards from this file or $T2D_REPO."""
    env = os.environ.get("T2D_REPO")
    if env:
        return env
    for parent in Path(__file__).resolve().parents:
        if (parent / "liquid_network").is_dir():
            return str(parent)
    return ""
