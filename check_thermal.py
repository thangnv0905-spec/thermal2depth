
import cv2
import numpy as np
import glob
import os

files = glob.glob("demo_images/**/*", recursive=True)
files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))]

print("Số ảnh tìm thấy:", len(files))

for path in files[:5]:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        print("Không đọc được:", path)
        continue

    print("\nFile:", os.path.basename(path))
    print("Shape:", img.shape)
    print("Dtype:", img.dtype)
    print("Min:", img.min())
    print("Max:", img.max())
    print("Mean:", img.mean())
