# It supports:
# - Sliding-window clips with seq_len and stride
# - return_last_only option
# - Optional temporal-consistent augmentations (resize, flip)
# - Optional CLAHE and percentile stretch for 14-bit thermal
# - Works with the user's dataset layout described in memories:
#   each sample is a "sequence folder" that contains subfolders Thermal (images) and Depth_T (npy depths)
#   and the train/val/test text files list those sequence folder names.
#
# The dataset returns:
#   thermal_seq: (T,1,H,W) float32  in [0,1]
#   depth_seq or depth_last: (...,H,W) float32 (meters)
#   mask_seq or mask_last:   (...,H,W) float32 {0,1}
#
# It keeps all interfaces simple so it will plug into their existing train.py with minimal edits.


from typing import List, Tuple, Optional, Dict
import os, glob, random, re
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


def _natural_key(path: str):
    """Sort numbered frame names in temporal order (1, 2, ..., 10)."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", os.path.basename(path))]


def _sorted_image_list(folder: str, exts=(".png", ".jpg", ".jpeg", ".tiff")) -> List[str]:
    files = [f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(exts)]
    files.sort(key=_natural_key)
    return files


def _sorted_npy_list(folder: str) -> List[str]:
    files = sorted(glob.glob(os.path.join(folder, "*.npy")), key=_natural_key)
    return files


def _read_thermal_14bit(path: str, clip_limit: Optional[float]=None, p_stretch: Optional[float]=None) -> np.ndarray:
    """Read 14-bit thermal PNG (or 16-bit) and normalize to [0,1].
       Optional: percentile stretch and CLAHE (on 8-bit after normalization)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"Could not read thermal image: {path}")
    im = im.astype(np.float32)

    # Handle 16-bit containers for 14-bit content gracefully
    max_val = 16383.0 if im.max() <= 16383 else 65535.0
    im = np.clip(im, 0, max_val) / max_val  # [0,1]

    # Percentile stretch (optional)
    if p_stretch is not None and 0 < p_stretch < 50:
        lo = np.percentile(im, p_stretch)
        hi = np.percentile(im, 100.0 - p_stretch)
        if hi > lo:
            im = (im - lo) / (hi - lo)
            im = np.clip(im, 0.0, 1.0)

    # CLAHE on 8-bit (optional)
    if clip_limit is not None and clip_limit > 0:
        im8 = (im * 255.0 + 0.5).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        im8 = clahe.apply(im8)
        im = im8.astype(np.float32) / 255.0

    return im  # HxW, [0,1] float32


def _read_depth_npy(path: str) -> np.ndarray:
    d = np.load(path).astype(np.float32)  # meters, 0 for invalid
    return d


def _resize_pair(thermal: np.ndarray, depth: np.ndarray, size_hw: Tuple[int,int]) -> Tuple[np.ndarray,np.ndarray]:
    H, W = size_hw
    th = cv2.resize(thermal, (W, H), interpolation=cv2.INTER_AREA)
    # Depth: use nearest to keep masks crisp
    dp = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
    return th, dp


def _make_mask(depth: np.ndarray) -> np.ndarray:
    return (depth > 0).astype(np.float32)


def _motion_blur(img: np.ndarray, length: int, angle: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def _photometric_aug(seq: np.ndarray, rng) -> np.ndarray:
    """Simulate thermal AGC / gain drift, motion blur and sensor noise on a (T,1,H,W) clip in [0,1].

    The raw 14-bit frames only span ~0.01-0.05 of the [0,1] range, so offsets are kept small.
    """
    T = seq.shape[0]
    mean = float(seq.mean())
    gain = rng.uniform(0.8, 1.25)
    offset = rng.uniform(-0.01, 0.01)
    drift = rng.uniform(-0.003, 0.003)  # gradual per-frame AGC change inside the clip
    blur = rng.random() < 0.3
    length = rng.choice([3, 5, 7, 9])
    angle = rng.uniform(0, 180)
    noise = rng.uniform(0.0, 5e-4)
    out = np.empty_like(seq)
    for t in range(T):
        f = seq[t, 0]
        if blur:
            f = _motion_blur(f, length, angle)
        f = (f - mean) * gain + mean + offset + drift * t
        if noise > 0:
            f = f + np.random.normal(0.0, noise, f.shape).astype(np.float32)
        out[t, 0] = np.clip(f, 0.0, 1.0)
    return out


class SequenceThermalDepthDataset(Dataset):
    """
    Expected directory layout per sequence folder:
      <root>/<seq_name>/Thermal/*.png   # 14/16-bit PNGs sorted by name
      <root>/<seq_name>/Depth_T/*.npy   # float depth maps (meters), 0 = invalid
    File lists:
      a text file (e.g., train.txt) where each line contains a sequence folder name relative to root.
    """
    def __init__(
        self,
        root_dir: str,
        list_file: str,
        seq_len: int = 5,
        stride: int = 1,
        out_h: int = 256,
        out_w: int = 320,
        return_last_only: bool = True,
        use_percentile_stretch: bool = False,
        p_stretch: float = 5.0,
        use_clahe: bool = False,
        clahe_clip: float = 3.0,
        augment_flip: bool = False,
        seed: int = 1337,
        max_frame_skip: int = 1,
        augment_photometric: bool = False,
    ):
        super().__init__()
        assert seq_len >= 1 and stride >= 1
        self.root_dir = root_dir
        self.seq_len = seq_len
        self.stride = stride
        self.out_h = out_h
        self.out_w = out_w
        self.return_last_only = return_last_only
        self.use_percentile_stretch = use_percentile_stretch
        self.p_stretch = p_stretch
        self.use_clahe = use_clahe
        self.clahe_clip = clahe_clip
        self.augment_flip = augment_flip
        # max_frame_skip > 1 samples a random temporal step per clip (simulates fast camera motion)
        self.max_frame_skip = max(1, int(max_frame_skip))
        self.augment_photometric = augment_photometric

        random.seed(seed)

        # Read sequence names
        with open(list_file, "r") as f:
            seq_names = [ln.strip() for ln in f.readlines() if ln.strip() and not ln.strip().startswith("#")]

        # Build clip index: (seq_path, start_index)
        self.index: List[Tuple[str,int]] = []
        for name in seq_names:
            seq_path = os.path.join(root_dir, name)

            th_dir = os.path.join(seq_path, "Thermal")
            dp_dir = os.path.join(seq_path, "Depth_T")

            th_list = _sorted_image_list(th_dir)
            dp_list = _sorted_npy_list(dp_dir)

            if not th_list or not dp_list:
                continue

            # Align by count (assume 1:1)
            n = min(len(th_list), len(dp_list))

            # possible starting indices for a clip of length seq_len with given stride
            # frames used: i, i+stride, i+2*stride, ..., i+(seq_len-1)*stride  <= n-1
            max_start = n - (self.seq_len - 1) * self.stride
            for i in range(0, max_start):
                self.index.append((seq_path, i))

        if len(self.index) == 0:
            raise RuntimeError("No valid clips found. Check your root_dir/list_file and folder layout.")

    def __len__(self) -> int:
        return len(self.index)

    def _load_frame(self, th_path: str, dp_path: str) -> Tuple[np.ndarray, np.ndarray]:
        th = _read_thermal_14bit(
            th_path,
            clip_limit=(self.clahe_clip if self.use_clahe else None),
            p_stretch=(self.p_stretch if self.use_percentile_stretch else None),
        )
        dp = _read_depth_npy(dp_path)
        th, dp = _resize_pair(th, dp, (self.out_h, self.out_w))
        return th, dp

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq_path, start = self.index[idx]
        th_dir = os.path.join(seq_path, "Thermal")
        dp_dir = os.path.join(seq_path, "Depth_T")

        th_list = _sorted_image_list(th_dir)
        dp_list = _sorted_npy_list(dp_dir)
        n = min(len(th_list), len(dp_list))

        # Collect frame indices for this clip
        if self.max_frame_skip > 1:
            step = self.stride * random.randint(1, self.max_frame_skip)
            end = min(start + (self.seq_len - 1) * step, n - 1)
            inds = [max(0, end - (self.seq_len - 1 - k) * step) for k in range(self.seq_len)]
        else:
            inds = [start + k * self.stride for k in range(self.seq_len)]
        assert inds[-1] < n, "Clip index overflow (internal construction should prevent this)."

        thermals = []
        depths = []
        masks = []

        for i in inds:
            th, dp = self._load_frame(th_list[i], dp_list[i])
            thermals.append(th[None, ...])  # (1,H,W)
            depths.append(dp)               # (H,W)
            masks.append(_make_mask(dp))

        thermal_seq = np.stack(thermals, axis=0)  # (T,1,H,W)
        depth_seq = np.stack(depths, axis=0)      # (T,H,W)
        mask_seq = np.stack(masks, axis=0)        # (T,H,W)

        # Temporal-consistent augmentation (flip) applied to every frame
        if self.augment_flip and random.random() < 0.5:
            thermal_seq = thermal_seq[..., ::-1].copy()  # flip width
            depth_seq = depth_seq[..., ::-1].copy()
            mask_seq = mask_seq[..., ::-1].copy()

        if self.augment_photometric:
            thermal_seq = _photometric_aug(thermal_seq, random)

        # To tensors
        thermal_seq_t = torch.from_numpy(thermal_seq.astype(np.float32))  # (T,1,H,W)
        depth_seq_t   = torch.from_numpy(depth_seq.astype(np.float32))    # (T,H,W)
        mask_seq_t    = torch.from_numpy(mask_seq.astype(np.float32))     # (T,H,W)

        if self.return_last_only:
            sample = {
                "thermal_seq": thermal_seq_t,               # (T,1,H,W)
                "depth": depth_seq_t[-1],                   # (H,W)
                "mask": mask_seq_t[-1],                     # (H,W)
            }
        else:
            sample = {
                "thermal_seq": thermal_seq_t,               # (T,1,H,W)
                "depth_seq": depth_seq_t,                   # (T,H,W)
                "mask_seq": mask_seq_t,                     # (T,H,W)
            }

        return sample
