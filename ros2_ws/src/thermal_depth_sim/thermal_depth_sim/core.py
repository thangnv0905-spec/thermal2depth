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

# poses_T.txt stores the pose of the camera *body* (VICON rigid body) in ROS convention
# (x forward, y left, z up), not of the optical frame (x right, y down, z forward) used by the depth
# maps and back-projection. Columns of the rotation = optical axes expressed in the body frame.
#
# BODY_AXES_FROM_OPTICAL is the pure axis permutation. BODY_FROM_OPTICAL is the hand-eye calibration
# (B X = X A, depth odometry vs VICON relative motions, 2561 motion pairs from the train sequences
# zoom_hot_obj_dark_move, zoom_walking_far, no_zoom_dim, zoom_move_forward): the optical centre sits
# ~20 cm behind and 8 cm to the right of the VICON body origin, and the camera is tilted ~2.8 deg.
# On the held-out sequences (zoom_sixdof_bright, no_zoom_dark) it lowers the 20-frame relative
# translation error by 15-25 % compared with the permutation alone.
BODY_AXES_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0, 0.0],
                                   [-1.0, 0.0, 0.0, 0.0],
                                   [0.0, -1.0, 0.0, 0.0],
                                   [0.0, 0.0, 0.0, 1.0]])


def _calibrated_extrinsic():
    T = np.array([[0.00823, -0.04595, 0.99891, -0.19955],
                  [-0.99990, 0.01149, 0.00877, -0.08241],
                  [-0.01188, -0.99888, -0.04585, 0.02897],
                  [0.0, 0.0, 0.0, 1.0]])
    U, _, Vt = np.linalg.svd(T[:3, :3])          # re-orthonormalise the rounded rotation
    T[:3, :3] = U @ Vt
    return T


BODY_FROM_OPTICAL = _calibrated_extrinsic()
POSE_CONVENTIONS = {"body": BODY_FROM_OPTICAL, "body_axes": BODY_AXES_FROM_OPTICAL, "optical": np.eye(4)}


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

    def __init__(self, seq_dir, pose_offset=0, pose_convention="body"):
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
        if pose_convention not in POSE_CONVENTIONS:
            raise ValueError(f"pose_convention must be one of {sorted(POSE_CONVENTIONS)}, got {pose_convention!r}")
        self.pose_convention = pose_convention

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
        """3x4 rows (row-major [R | t]) -> array of 4x4 body-to-world matrices, as stored in the file."""
        if not path.is_file():
            return None
        rows = np.loadtxt(path).reshape(-1, 12)
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        poses[:, :3, :4] = rows.reshape(-1, 3, 4)
        return poses

    def pose(self, idx):
        """Camera-to-world pose of the optical frame for frame idx (None if the sequence has no poses).

        pose_convention="body" (default): the stored body pose times the calibrated BODY_FROM_OPTICAL
        (x right, y down, z forward, at the optical centre); "body_axes": axis permutation only;
        "optical": the stored matrix unchanged (old behaviour).

        poses_T.txt has one row fewer than the number of frames; pose_offset decides whether row k
        belongs to frame k (offset 0) or frame k+1 (offset 1). Out-of-range indices are clamped.
        """
        if self.poses is None:
            return None
        k = int(np.clip(idx - self.pose_offset, 0, len(self.poses) - 1))
        return self.poses[k] @ POSE_CONVENTIONS[self.pose_convention]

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
    """Wraps DispNetSeq from liquid_network/ for streaming, one frame at a time.

    The network sees the last seq_len frames. Running T-RefNet + encoder on all of them at every step
    (what DispNetSeq.forward does) repeats seq_len-1 encoder passes per frame, so the per-frame encoder
    bottleneck (after proj_in) is cached and only the newest frame goes through the encoder; the
    temporal block and decoder then run exactly as in DispNetSeq.forward(x, decode_all=False). In eval
    mode (BatchNorm frozen) every frame is encoded independently, so the result is the same as the
    full-window forward pass. cache=False runs the original full-window path.
    """

    def __init__(self, repo_root, checkpoint, device="auto", seq_len=5, height=256, width=320,
                 temporal_ch=128, liquid_hidden=64, encoder="efficientnet_b0", cache=True):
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
        self.cache = bool(cache)

        self.model = get_model(pretrained=False, num_channel=1, encoder_variant=encoder, sequence=True,
                               temporal_ch=int(temporal_ch), use_prenorm=True,
                               liquid_hidden=int(liquid_hidden)).to(self.device)
        state = torch.load(str(checkpoint), map_location=self.device, weights_only=True)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model_state_dict", state))
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.window = deque(maxlen=self.seq_len)       # normalised frames (cache=False)
        self.bottlenecks = deque(maxlen=self.seq_len)  # proj_in(encoder bottleneck) per frame (cache=True)

    def reset(self):
        self.window.clear()
        self.bottlenecks.clear()

    def step(self, frame01):
        """Push one normalised frame (H,W in [0,1]); returns (refined, depth) for that frame.

        refined = T-RefNet (PreNormalizeNet) output of the newest frame (raw values, a narrow band
                  around 0.57: use refined_to_u8() to look at it)
        depth   = predicted depth in metres, float32 (H,W)
        Until seq_len frames have arrived, the window is padded with the oldest frame.
        """
        torch = self.torch
        x = torch.from_numpy(frame01.astype(np.float32))[None, None].to(self.device)  # [1,1,H,W]
        with torch.no_grad():
            if self.cache:
                m = self.model
                refined = m.normalize(x)
                feats = m.encoder(refined)
                self.bottlenecks.append(m.proj_in(feats[-1]))
                seq = list(self.bottlenecks)
                while len(seq) < self.seq_len:
                    seq.insert(0, seq[0])
                y = m.temporal(torch.stack(seq, dim=1))             # [1,1,Ch,Hb,Wb]
                feats = list(feats)
                feats[-1] = m.proj_out(y.squeeze(1))
                depth = m.decoder(feats)[0]
            else:
                self.window.append(x[0])
                frames = list(self.window)
                while len(frames) < self.seq_len:
                    frames.insert(0, frames[0])
                depth_list, refined, *_ = self.model(torch.stack(frames)[None], decode_all=False)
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


def refined_to_u8(refined, border=4, lo_pct=1.0, hi_pct=99.0):
    """T-RefNet output -> mono8 for viewing.

    Its values sit in a narrow band (about 0.566-0.583), so x255 gives a flat grey image; stretch it
    between percentiles instead. The outermost pixels are much brighter (convolution padding), so the
    percentiles are taken inside a `border`-pixel margin.
    """
    inner = refined[border:-border, border:-border] if border > 0 and min(refined.shape) > 4 * border else refined
    lo, hi = np.percentile(inner, lo_pct), np.percentile(inner, hi_pct)
    return (np.clip((refined - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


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
