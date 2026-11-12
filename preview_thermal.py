
import cv2
import numpy as np
import glob
import os

files = sorted(glob.glob("demo_images/**/*.png", recursive=True))

out_dir = "demo_out/thermal_preview"
os.makedirs(out_dir, exist_ok=True)

# Dùng chung ngưỡng cho toàn bộ chuỗi ảnh
all_pixels = []

for path in files:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        all_pixels.append(img.astype(np.float32).ravel())

all_pixels = np.concatenate(all_pixels)

low = np.percentile(all_pixels, 1)
high = np.percentile(all_pixels, 99)

print("Preview min:", low)
print("Preview max:", high)

for path in files:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    img = img.astype(np.float32)

    preview = np.clip(
        (img - low) / (high - low + 1e-8) * 255,
        0, 255
    ).astype(np.uint8)

    name = os.path.basename(path)
    save_path = os.path.join(out_dir, name)

    cv2.imwrite(save_path, preview)
    print("Saved:", save_path)

print("\nHoàn thành tạo Thermal Preview!")
