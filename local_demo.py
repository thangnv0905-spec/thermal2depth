
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
LIQUID_DIR = ROOT / "liquid_network"

sys.path.insert(0, str(LIQUID_DIR))

from model import get_model


# --------------------------------------------------
# Read and preprocess thermal image
# Giữ cách chuẩn hóa theo dataset.py đã xem
# --------------------------------------------------
def read_thermal(path, height=256, width=320):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    image = image.astype(np.float32)

    max_val = 16383.0 if image.max() <= 16383 else 65535.0
    image = np.clip(image / max_val, 0.0, 1.0)

    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA
    )

    return image


# --------------------------------------------------
# Load checkpoint
# --------------------------------------------------
def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

    # Remove DataParallel prefix if present
    cleaned = {}

    for key, value in checkpoint.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    model.load_state_dict(cleaned, strict=True)
    print("Checkpoint loaded successfully!")


# --------------------------------------------------
# Save visualization
# --------------------------------------------------
def save_depth(depth, output_dir, name):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save raw prediction
    np.save(
        output_dir / f"depth_{name}.npy",
        depth.astype(np.float32)
    )

    # Normalize only for visualization
    depth_vis = depth.copy()

    low = np.percentile(depth_vis, 2)
    high = np.percentile(depth_vis, 98)

    depth_vis = np.clip(
        (depth_vis - low) / (high - low + 1e-8),
        0,
        1
    )

    depth_vis = (depth_vis * 255).astype(np.uint8)

    depth_color = cv2.applyColorMap(
        depth_vis,
        cv2.COLORMAP_INFERNO
    )

    cv2.imwrite(
        str(output_dir / f"depth_{name}.png"),
        depth_color
    )


# --------------------------------------------------
# Main inference
# --------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--thermal_dir",
        type=str,
        default=str(ROOT / "demo_images")
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt")
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(ROOT / "demo_out")
    )

    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    thermal_dir = Path(args.thermal_dir)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output)

    if not thermal_dir.exists():
        raise FileNotFoundError(thermal_dir)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    # Supported image extensions
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    image_paths = sorted(
        [
            p for p in thermal_dir.iterdir()
            if p.suffix.lower() in extensions
        ],
        key=lambda p: [int(part) if part.isdigit() else part.lower()
                       for part in re.split(r"(\d+)", p.name)]
    )

    if len(image_paths) < args.seq_len:
        raise RuntimeError(
            f"Need at least {args.seq_len} thermal images, "
            f"but found {len(image_paths)}."
        )

    print("Number of thermal images:", len(image_paths))

    # Build model with the checkpoint configuration
    model = get_model(
        pretrained=False,
        num_channel=1,
        encoder_variant="efficientnet_b0",
        sequence=True,
        temporal_ch=128,
        use_prenorm=True,
        liquid_hidden=64
    )

    model = model.to(device)

    load_checkpoint(model, checkpoint_path, device)

    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)

    # Sliding windows: 5 consecutive images per prediction
    with torch.no_grad():

        for start in range(
            0,
            len(image_paths) - args.seq_len + 1
        ):

            selected_paths = image_paths[
                start:start + args.seq_len
            ]

            frames = []

            for path in selected_paths:
                image = read_thermal(
                    path,
                    args.height,
                    args.width
                )
                frames.append(image)

            # [T,H,W] -> [1,T,1,H,W]
            thermal_seq = np.stack(frames, axis=0)

            thermal_tensor = torch.from_numpy(
                thermal_seq
            ).float()

            thermal_tensor = thermal_tensor.unsqueeze(0)
            thermal_tensor = thermal_tensor.unsqueeze(2)

            thermal_tensor = thermal_tensor.to(device)

            # Forward
            result = model(thermal_tensor, decode_all=False)

            # Eval mode:
            # result[0] = [depth_tensor]
            depth_tensor = result[0][0]

            depth = depth_tensor.squeeze().cpu().numpy()

            index = start + 1
            # The window predicts depth for its LAST frame, so name the output after that frame.
            save_depth(depth, output_dir, selected_paths[-1].stem)

            print(
                f"[{index}] "
                f"Input: {selected_paths[0].name} ... "
                f"{selected_paths[-1].name} | "
                f"Depth shape: {depth.shape} | "
                f"min={depth.min():.4f}, "
                f"max={depth.max():.4f}"
            )

    print("\nInference completed!")
    print("Results saved at:", output_dir)


if __name__ == "__main__":
    main()
