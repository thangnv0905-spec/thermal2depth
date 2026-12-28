"""Video of one sequence: thermal image, network depth, exact depth | room in 3D with both paths
(the layout of the RViz simulation, drawn from the same files). The plots are separate images: paper_figure.py.

  python sim_room/make_video.py 01_sang_di_thang_a [...] [--out DIR] [--path FILE --depth FILE]
Writes <out>/video_<name>.webm (opens in Chrome / Firefox) at real speed. Green = ground truth, red = estimate from the
thermal frames (red_path.txt), drawn as it is: no alignment, no smoothing.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "ros2_ws/src/thermal_depth_sim")]
from thermal_depth_sim import core  # noqa: E402

import depth_view  # noqa: E402

GT, EST, BG, INK = (70, 190, 40), (50, 50, 235), (28, 26, 24), (235, 235, 235)       # BGR
W3, H3, WL, HP = 960, 720, 320, 240
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def text(img, items):
    """items: (x, y, string, size, BGR). OpenCV cannot draw Vietnamese."""
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im)
    for x, y, s, z, c in items:
        d.text((x, y), s, font=ImageFont.truetype(FONT, z), fill=tuple(c[::-1]))
    return np.array(im)[:, :, ::-1].copy()


class View:
    """Fixed perspective camera above one corner, chosen so that the whole room fits."""

    def __init__(self, size):
        X, Y, Z = size
        d = np.array([-.42, -.72, .95])
        self.eye = d / np.linalg.norm(d) * 3.2 * max(X, Y)
        f = -self.eye / np.linalg.norm(self.eye)
        r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
        self.R, self.s, self.c = np.array([r, np.cross(f, r), f]), 1., np.zeros(2)
        C = np.array([[x, y, z] for x in (-X / 2, X / 2) for y in (-Y / 2, Y / 2) for z in (0, Z)])
        p = self(C)
        self.s = min((W3 - 60) / np.ptp(p[:, 0]), (H3 - 70) / np.ptp(p[:, 1]))
        p = self(C)
        self.c = np.array([W3 / 2, H3 / 2 + 12]) - (p.min(0) + p.max(0)) / 2

    def __call__(self, P):
        q = (np.atleast_2d(P) - self.eye) @ self.R.T
        return q[:, :2] / q[:, 2:] * self.s + self.c

    def depth(self, P):
        return ((np.atleast_2d(P) - self.eye) @ self.R.T)[:, 2].mean()


def room(scene, view):
    img = np.full((H3, W3, 3), BG, np.uint8)
    X, Y, Z = scene["size"]
    I = lambda P: np.round(view(P) * 8).astype(np.int32)
    base = lambda z: np.array([[-X / 2, -Y / 2, z], [X / 2, -Y / 2, z], [X / 2, Y / 2, z], [-X / 2, Y / 2, z]])
    cv2.fillPoly(img, [I(base(0))], (66, 62, 58), cv2.LINE_AA, 3)
    for g in range(int(-X / 2), int(X / 2) + 1):
        cv2.polylines(img, [I([[g, -Y / 2, 0], [g, Y / 2, 0]])], False, (80, 76, 72), 1, cv2.LINE_AA, 3)
    for g in range(int(-Y / 2), int(Y / 2) + 1):
        cv2.polylines(img, [I([[-X / 2, g, 0], [X / 2, g, 0]])], False, (80, 76, 72), 1, cv2.LINE_AA, 3)
    kinds = {"hot": (40, 140, 245), "person": (110, 120, 215), "plain": (150, 140, 130), "metal": (125, 110, 100), "sheet": (120, 120, 120)}
    quads = []
    for b in scene["boxes"]:
        c, s, R = np.array(b["c"]), np.array(b["size"]) / 2, np.array(b["R"])
        if c[2] + s[2] > Z * .97 and min(s) > .3:
            continue
        for ax in range(3):
            for sg in (-1, 1):
                n = np.zeros(3); n[ax] = sg
                u, v = [np.eye(3)[k] for k in range(3) if k != ax]
                F = c + (np.array([n + u + v, n + u - v, n - u - v, n - u + v]) * s) @ R.T
                nw = R @ n
                if nw @ (view.eye - F.mean(0)) > 0:                 # faces turned to the viewer only
                    quads.append((view.depth(F), F, np.array(kinds.get(b["kind"], (95, 145, 185))) * (.6 + .4 * abs(nw @ [.3, .5, .81]))))
    for _, F, col in sorted(quads, key=lambda q: -q[0]):
        cv2.fillPoly(img, [I(F)], col.tolist(), cv2.LINE_AA, 3)
        cv2.polylines(img, [I(F)], True, (col * .7).tolist(), 1, cv2.LINE_AA, 3)
    wall = [[p, q] for z in (0, Z) for p, q in zip(base(z), np.roll(base(z), -1, 0))] + [[p, q] for p, q in zip(base(0), base(Z))]
    for w in wall:
        cv2.polylines(img, [I(w)], False, (150, 135, 120), 1, cv2.LINE_AA, 3)
    return img


def make(name, a):
    d = Path(a.root).expanduser() / name
    scene = json.loads((d / "scene.json").read_text())
    fps = scene.get("fps", 15.)
    seq = core.ThermalSequence(d, pose_offset=1)
    G = np.array([seq.pose(i)[:3, 3] for i in range(len(seq))])
    E = np.loadtxt(a.path or d / "red_path.txt")[:, 1:4]
    D = np.load(a.depth or d / "pred_depth.npy", mmap_mode="r")
    assert len(G) == len(E) == len(D), (len(G), len(E), len(D))
    err, t = np.linalg.norm(E - G, axis=1), np.arange(len(G)) / fps
    view = View(scene["size"])
    bg3 = text(room(scene, view), [(14, 8, "Phòng mô phỏng, nhìn chéo từ trên", 15, INK), (14, 30, "Đường thật", 15, GT), (120, 30, "Đường ước lượng từ ảnh nhiệt (mạng Eff-B0+RC)", 15, EST)])
    pg, pe = [np.round(view(P) * 8).astype(np.int32) for P in (G, E)]
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tmp, dst = out / f"tmp_{name}.webm", out / f"video_{name}.webm"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"VP80"), fps / a.skip, (WL + W3, 720))
    assert vw.isOpened()
    label = lambda s: text(np.full((22, WL, 3), BG, np.uint8), [(6, 2, s, 13, INK)])
    L = [label(s) for s in ("Ảnh nhiệt (đầu vào)", "Độ sâu mạng đoán (tối: gần, sáng: xa)", "Độ sâu đúng")]
    last = 0
    for i in list(range(0, min(len(G), a.max or len(G)), a.skip)):
        for P, c in ((pg, GT), (pe, EST)):                          # the background keeps the part drawn so far
            cv2.polylines(bg3, [P[last:i + 1]], False, c, 2, cv2.LINE_AA, 3)
        last = i
        v3 = bg3.copy()
        for P, c in ((pg, GT), (pe, EST)):
            cv2.circle(v3, tuple(int(x) for x in P[i]), 7 * 8, c, -1, cv2.LINE_AA, 3)
            cv2.circle(v3, tuple(int(x) for x in P[i]), 7 * 8, (255, 255, 255), 1, cv2.LINE_AA, 3)
        cv2.rectangle(v3, (W3 - 236, 6), (W3 - 8, 56), BG, -1)
        v3 = text(v3, [(W3 - 228, 9, f"{t[i]:5.1f} / {t[-1]:.0f} s", 15, INK), (W3 - 228, 31, f"Lệch hiện tại: {err[i]:.2f} m", 15, INK)])
        th = cv2.cvtColor(core.to_u8_percentile(seq.read_raw(i).astype(np.float32)), cv2.COLOR_GRAY2BGR)
        left = []
        for lb, im, z in zip(L, (th, None, None), (None, D[i], seq.read_gt(i))):
            im = cv2.resize(depth_view.colour(z) if im is None else im, (WL, HP - 22), interpolation=cv2.INTER_AREA)
            left += [lb, im if z is None else depth_view.annotate(im, depth_view.centre(z))]
        vw.write(np.hstack([np.vstack(left), v3]))
        if a.still and i // a.skip == a.still:
            cv2.imwrite(str(out / f"still_{name}.png"), np.hstack([np.vstack(left), v3]))
    vw.release()
    tmp.replace(dst)
    print(f"{name}: mean error {err.mean():.3f} m, {len(G) / fps:.0f} s -> {dst}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--root", default="~/datasets/sim_dataset")
    ap.add_argument("--out", default="~/t2d_out/sim_room/video")
    ap.add_argument("--path"), ap.add_argument("--depth")
    ap.add_argument("--skip", type=int, default=2, help="use every n-th frame; the speed stays real")
    ap.add_argument("--max", type=int, default=0, help="stop after this frame (test)")
    ap.add_argument("--still", type=int, default=0, help="also save this video frame as an image")
    a = ap.parse_args()
    for n in a.names:
        make(n, a)
