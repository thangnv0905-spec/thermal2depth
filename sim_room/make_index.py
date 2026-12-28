"""Write README.md and overview.jpg of ~/datasets/sim_dataset from the room files and what is recorded.

  python sim_room/make_index.py [root]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import thermal_room as tr  # noqa: E402

root = Path(sys.argv[1] if len(sys.argv) > 1 else "~/datasets/sim_dataset").expanduser()
root.mkdir(parents=True, exist_ok=True)
cam = yaml.safe_load(open(HERE / "camera.yaml"))
rows, tiles, total = [], [], 0
for f in sorted((HERE / "rooms").glob("*.yaml")):
    c = yaml.safe_load(open(f))
    for k, t in c["trajectories"].items():
        name = f"{f.stem}_{k}"
        P = tr.trajectory(t, cam["fps"])
        L = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1).sum()
        n = len(list((root / name / "Thermal").glob("*.png")))
        done = n == len(P) and (root / name / "map.png").is_file()
        total += len(P)
        X, Y, Z = c["room"]["size"]
        rows.append(f"| `{name}` | {c['title']} | {c['condition']} | {X:g} x {Y:g} x {Z:g} | {L:.0f} | {len(P)} | {'xong' if done else 'chưa ghi'} |")
        if done:
            v = cv2.VideoCapture(str(root / name / "video.webm"))
            fr = [x for i in range(len(P)) for ok, x in [v.read()] if ok and i in {int(len(P) * q) for q in (.1, .4, .7)}]
            im = np.hstack([cv2.resize(x[:, :x.shape[1] // 2], (240, 192)) for x in fr])
            cv2.putText(im, name, (4, 16), 0, .5, (0, 255, 255), 1)
            tiles.append(im)
(root / "README.md").write_text(f"""# Bộ dữ liệu mô phỏng: {len(rows)} chuỗi, {total} frame

Ba phòng đầu làm theo ba thí nghiệm của bài báo (Hình 6, 7, 8); phòng 4, 5 có vật cản: đi luồn và đi hình số 8; phòng 6, 7, 8 thêm cho bảng so sánh: đêm tương phản thấp, văn phòng có người, nhà kho lớn. Các phòng khác để dành trong sim_room/rooms_khac/

| Chuỗi | Phòng | Điều kiện | Kích thước (m) | Quãng đường (m) | Frame | Trạng thái |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

Trong mỗi thư mục:

- `video.webm`: trái = ảnh nhiệt, phải = độ sâu chuẩn (mở bằng Chrome)
- `map.png`: phòng nhìn từ trên xuống và đường groundtruth (xanh lá)
- `Thermal/`: ảnh nhiệt 14-bit đưa vào mạng; `Depth_T/`: độ sâu chuẩn (mét)
- `poses_T.txt`: groundtruth vị trí camera; `cam_T.txt`: thông số camera; `scene.json`: căn phòng

Chạy (từ thư mục dự án):

```bash
./run_sim_room.sh 02_toi_vong_tron_a base   # mở RViz2: xanh = groundtruth, đỏ = mạng
./run_sim_room.sh --eval 02_toi_vong_tron_a # chấm điểm và vẽ hình
```

Ánh sáng: camera nhiệt không nhìn thấy ánh sáng. "Sáng/tối" ở đây đổi NHIỆT ĐỘ: đèn bật thì nóng, nắng làm ấm cửa sổ
và sàn, tắt đèn ban đêm thì mọi vật gần cùng nhiệt độ nên ảnh kém tương phản.
""")
if tiles:
    tiles += [np.zeros_like(tiles[0])] * (len(tiles) % 2)
    cv2.imwrite(str(root / "overview.jpg"), np.hstack([np.vstack(tiles[0::2]), np.vstack(tiles[1::2])]))
print("->", root / "README.md")
