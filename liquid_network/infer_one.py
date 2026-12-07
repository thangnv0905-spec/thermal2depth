from pathlib import Path

import cv2
import numpy as np
import torch

from model import get_model


# Cấu trúc thư mục dự kiến:
# RBs-thermal2depth-main/
# ├── checkpoints/best_model_ema.pt
# ├── demo_images/input.png
# └── liquid_network/infer_one.py

PROJECT_DIR = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_DIR / "demo_images" / "input.png"
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt"
OUTPUT_DIR = PROJECT_DIR / "results_single"

HEIGHT = 256
WIDTH = 320


def read_thermal_image(image_path: Path) -> np.ndarray:
    """Đọc ảnh, đưa về grayscale float32 trong khoảng [0, 1]."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    if raw is None:
        raise FileNotFoundError(f"Không đọc được ảnh đầu vào: {image_path}")

    print(f"Ảnh gốc: shape={raw.shape}, kiểu dữ liệu={raw.dtype}")

    # Mô hình cần một kênh. Ảnh màu 3/4 kênh được đổi sang grayscale.
    if raw.ndim == 3:
        if raw.shape[2] == 4:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
        elif raw.shape[2] == 3:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Không hỗ trợ ảnh có shape {raw.shape}")

    if raw.ndim != 2:
        raise ValueError(f"Ảnh phải có một kênh sau xử lý; shape={raw.shape}")

    # Ảnh màu tải từ web thường là 8-bit.
    if raw.dtype == np.uint8:
        thermal = raw.astype(np.float32) / 255.0
    else:
        # Cách chuẩn hóa này khớp với hàm đọc thermal trong dự án.
        raw = raw.astype(np.float32)
        max_value = 16383.0 if raw.max() <= 16383 else 65535.0
        thermal = np.clip(raw, 0, max_value) / max_value

    thermal = cv2.resize(
        thermal,
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_AREA,
    )

    return thermal.astype(np.float32)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path) -> None:
    """Nạp state_dict; hỗ trợ checkpoint lưu trực tiếp hoặc trong state_dict/model."""
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        # Dành cho phiên bản PyTorch cũ chưa có tham số weights_only.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("state_dict"), dict):
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get("model"), dict):
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    # Bỏ tiền tố module. nếu checkpoint được lưu bằng DataParallel.
    state_dict = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        print("Cảnh báo: các tham số còn thiếu:", missing)
    if unexpected:
        print("Cảnh báo: các tham số không dùng đến:", unexpected)


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ảnh: {IMAGE_PATH}\n"
            "Hãy đặt ảnh vào demo_images và đặt tên là input.png."
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {CHECKPOINT_PATH}\n"
            "Hãy đặt eff_liq_rat_64/best_model_ema.pt vào thư mục checkpoints."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    thermal = read_thermal_image(IMAGE_PATH)

    # Shape cần có: batch=1, channel=1, height=256, width=320.
    input_tensor = torch.from_numpy(thermal)[None, None, :, :]
    print("Shape tensor:", tuple(input_tensor.shape))

    expected_shape = (1, 1, HEIGHT, WIDTH)
    if tuple(input_tensor.shape) != expected_shape:
        raise ValueError(
            f"Tensor sai shape: {tuple(input_tensor.shape)}, "
            f"cần là {expected_shape}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Thiết bị chạy:", device)

    # Cấu hình khớp checkpoint bạn đã dùng thành công trên Kaggle.
    model = get_model(
        pretrained=False,
        num_channel=1,
        encoder_variant="efficientnet_b0",
        sequence=True,
        temporal_ch=128,
        use_prenorm=True,
        liquid_hidden=64,
    )

    load_checkpoint(model, CHECKPOINT_PATH)
    model.to(device)
    model.eval()

    with torch.no_grad():
        prediction, _, _ = model(input_tensor.to(device))

    depth = prediction.squeeze().detach().cpu().numpy().astype(np.float32)

    # Lưu giá trị dự đoán dạng số.
    np.save(OUTPUT_DIR / "depth_pred.npy", depth)

    # Lưu ảnh grayscale đầu vào để kiểm tra sau chuyển đổi.
    thermal_preview = (np.clip(thermal, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(OUTPUT_DIR / "thermal_input_gray.png"), thermal_preview)

    # Tạo ảnh màu để xem kết quả. Màu này chỉ để trực quan hóa.
    depth_8bit = cv2.normalize(
        depth,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)

    depth_color = cv2.applyColorMap(depth_8bit, cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(OUTPUT_DIR / "depth_pred.png"), depth_color)

    print("\nDự đoán hoàn tất.")
    print("Ảnh thermal đã đưa vào:", OUTPUT_DIR / "thermal_input_gray.png")
    print("Ảnh độ sâu dự đoán:", OUTPUT_DIR / "depth_pred.png")
    print("Mảng số dự đoán:", OUTPUT_DIR / "depth_pred.npy")
    print("Kích thước kết quả:", depth.shape)
    print("Giá trị nhỏ nhất/lớn nhất:", float(depth.min()), float(depth.max()))


if __name__ == "__main__":
    main()
