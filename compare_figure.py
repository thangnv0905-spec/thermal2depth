"""Figure like Fig. 4 of the paper: thermal image, exact/measured depth and the depth predicted by every model.

  python compare_figure.py                       # -> ~/t2d_out/compare/hinh_so_sanh.png (models without weights are skipped)

The frames are fixed here, before any result: the middle frame of each sequence. One colour scale per row (metres).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compare_models as C

ROWS = [(C.REAL, "no_zoom_dark"), (C.REAL, "zoom_sixdof_bright"), (C.ROOMS, "02_toi_vong_tron_a"), (C.ROOMS, "06_dem_tuong_phan_thap_a")]
ORDER = ["zoe", "dav2", "noRB", "gru_noTRN", "resnet8_gru", "mobilenet_gru", "eff_gru", "eff_rc"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(ORDER))
    ap.add_argument("--out", default=str(C.OUT / "hinh_so_sanh.png"))
    a = ap.parse_args()
    import sys
    sys.path[:0] = [str(C.REPO / "ros2_ws/src/thermal_depth_sim")]
    from thermal_depth_sim import core
    data = []
    for root, s in ROWS:
        if not (root / s / "Thermal").is_dir():
            print("skipped, not recorded:", s)
            continue
        q = core.ThermalSequence(root / s)
        i = len(q) // 2
        while q.read_gt(i) is None:
            i += 1
        g = q.read_gt(i)
        g = g if g.shape == (C.H, C.W) else core.cv2.resize(g, (C.W, C.H), interpolation=core.cv2.INTER_NEAREST)
        data.append((s, q, i, g))
    keys = [k for k in a.models.split(",") if k in C.RGB or k in C.EXTRA or (C.CK / k / "final.pt").is_file()]
    label = {**C.RGB, **{k: v[0] for k, v in C.NETS.items()}, **{k: v[0] for k, v in C.EXTRA.items()}}
    pred = {}
    for k in keys:
        P = C.Predictor(k)
        for s, q, i, _ in data:
            pred[k, s] = P(q.thermal_paths, lambda j, q=q: core.normalize_thermal(q.read_raw(j), C.H, C.W).astype(np.float32), i)
        del P
    n = len(keys) + 2
    fig, ax = plt.subplots(len(data), n, figsize=(1.9 * n, 1.75 * len(data)), squeeze=False)
    for r, (s, q, i, g) in enumerate(data):
        ok = g > 0
        lo, hi = np.percentile(g[ok], [2, 98])
        show = [core.to_u8_percentile(q.read_raw(i).astype(np.float32)), np.where(ok, g, np.nan)] + [pred[k, s] for k in keys]
        for c, im in enumerate(show):
            h = ax[r][c].imshow(im, cmap="gray" if c == 0 else "inferno", **({} if c == 0 else dict(vmin=lo, vmax=hi)))
            ax[r][c].set(xticks=[], yticks=[])
            if r == 0:
                ax[r][c].set_title((["Ảnh nhiệt", "Độ sâu chuẩn"] + [label[k] for k in keys])[c], fontsize=8)
            if c > 1:
                ax[r][c].set_xlabel(f"AbsRel {C.scores(im, g)[0]:.3f}", fontsize=7)
        ax[r][0].set_ylabel(s, fontsize=6)
        fig.colorbar(h, ax=ax[r].tolist(), fraction=.01, pad=.005).set_label("m", fontsize=7)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight")
    print("->", a.out, keys)


if __name__ == "__main__":
    main()
