"""Turn depth predictions (.npy, metres) into viewable images.

For every <frame>.npy it writes
  color/<frame>.png   INFERNO colour map on a fixed range (near = dark, far = bright), with a scale bar
  mm16/<frame>.png    16-bit grey PNG in millimetres (lossless, opens in any image tool; 0 = invalid)

Examples:
    python npy_to_img.py ~/t2d_out/depth_demo/room1/depth_pred
    python npy_to_img.py ~/t2d_out/depth_demo/room1/depth_pred/101.npy --max 4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def colorize(depth, dmin, dmax, bar=True):
    valid = np.isfinite(depth) & (depth > 0)
    norm = np.clip((depth - dmin) / (dmax - dmin), 0, 1)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img[~valid] = 0
    if not bar:
        return img
    h, w = img.shape[:2]
    ramp = np.tile(np.linspace(0, 255, w).astype(np.uint8), (12, 1))
    strip = np.zeros((34, w, 3), np.uint8)
    strip[:12] = cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for frac in (0, 0.5, 1):
        val = dmin + frac * (dmax - dmin)
        text = f"{val:.1f} m"
        (tw, _), _ = cv2.getTextSize(text, font, 0.4, 1)
        x = int(np.clip(frac * w - tw / 2, 2, w - tw - 2))
        cv2.putText(strip, text, (x, 29), font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([img, strip])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="a .npy file or a folder of them")
    ap.add_argument("--min", type=float, default=0.5, help="depth shown darkest (m)")
    ap.add_argument("--max", type=float, default=6.0, help="depth shown brightest (m)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: next to the input folder)")
    ap.add_argument("--no_bar", action="store_true", help="no scale bar under the colour image")
    args = ap.parse_args()

    path = args.path.expanduser()
    files = sorted(path.glob("*.npy")) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"no .npy files in {path}")
    base = args.out.expanduser() if args.out else (path if path.is_dir() else path.parent).parent / "depth_img"
    (base / "color").mkdir(parents=True, exist_ok=True)
    (base / "mm16").mkdir(parents=True, exist_ok=True)

    for f in files:
        d = np.load(f).astype(np.float32).squeeze()
        cv2.imwrite(str(base / "color" / f"{f.stem}.png"), colorize(d, args.min, args.max, not args.no_bar))
        mm = np.where(np.isfinite(d) & (d > 0), np.clip(d * 1000, 0, 65535), 0).astype(np.uint16)
        cv2.imwrite(str(base / "mm16" / f"{f.stem}.png"), mm)
    print(f"{len(files)} files -> {base}/color (colour) and {base}/mm16 (16-bit mm)")


if __name__ == "__main__":
    main()
