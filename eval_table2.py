"""Reproduce Table II of the paper on the test split: our Eff-B0+RC vs. RGB-trained ZoeDepth and DepthAnything-V2.

Every model is scored on the same frames, the same 256x320 ground truth (Depth_T, nearest resize) and the same
valid mask with liquid_network/utils.evaluate_metrics. The RGB models get the thermal frame converted to an 8-bit
3-channel image (as the paper does), in two variants: gray (replicated) and inferno colormap.

  python eval_table2.py run   --every 5          # predictions + per-frame metrics -> ~/t2d_out/table2/metrics.npz
  python eval_table2.py table                    # tables (markdown) from metrics.npz
  python eval_table2.py figure                   # Fig. 4-like qualitative panel -> ~/t2d_out/table2/fig_table2.png
"""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "liquid_network"))
from dataset import SequenceThermalDepthDataset, _sorted_image_list  # noqa: E402
from finetune_geo import load_weights  # noqa: E402
from model import get_model  # noqa: E402
from utils import evaluate_metrics  # noqa: E402

ROOT = os.path.expanduser("~/datasets/thermal-to-depth/dataset/train")
OUT = Path(os.path.expanduser("~/t2d_out/table2"))
CKPT = REPO / "checkpoints/eff_liq_rat_64/best_model_ema.pt"
HF = {"zoe": "Intel/zoedepth-nyu", "dav2": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"}
NAMES = {"zoe": "ZoeDepth [29]", "dav2": "DepthAnything-V2 [30]", "ours": "Eff-B0+RC (ours)"}
KEYS = ("abs_rel", "rmse", "a1", "a2", "a3")
H, W = 256, 320
# frames shown in the qualitative figure: (sequence, target frame index); two adjacent frames each
FIG = [("no_zoom_dark2", 300), ("no_zoom_dark2", 303), ("aggresive2", 400), ("aggresive2", 403)]


def thermal_to_rgb(path, mode):
    """Raw 14/16-bit thermal -> 8-bit 3-channel RGB (1-99 percentile stretch per frame)."""
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    lo, hi = np.percentile(im, (1, 99))
    g = (np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if mode == "gray":
        return np.stack([g] * 3, -1)
    return cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def metrics(pred, gt, mask):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
    raw = evaluate_metrics(t(pred), t(gt), t(mask))
    v = (mask > 0) & (gt > 0) & (pred > 0)
    s = np.median(gt[v]) / max(np.median(pred[v]), 1e-6) if v.any() else 1.0
    med = evaluate_metrics(t(pred * s), t(gt), t(mask))
    return [raw[k] for k in KEYS], [med[k] for k in KEYS], s


class HFModel:
    def __init__(self, name, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.proc = AutoImageProcessor.from_pretrained(HF[name])
        self.model = AutoModelForDepthEstimation.from_pretrained(HF[name]).to(device).eval()
        self.device = device
        self.zoe = name == "zoe"
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, rgb):
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        out = self.model(**inp)
        kw = {"source_sizes": [rgb.shape[:2]]} if self.zoe else {}
        d = self.proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]], **kw)[0]["predicted_depth"]
        d = d.float().cpu().numpy()
        return cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)


def load_ours(device):
    m = get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                  temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(device)
    load_weights(m, str(CKPT))
    return m.eval()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def cmd_run(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SequenceThermalDepthDataset(ROOT, os.path.join(ROOT, "test.txt"), seq_len=5, return_last_only=True)
    idx = list(range(0, len(ds), a.every))
    n_eval = len(idx)
    # figure frames are appended after the scored frames and are not counted in the metrics
    pos = {(os.path.basename(p_), st): i for i, (p_, st) in enumerate(ds.index)}
    idx += [pos[(s_, f_ - 4)] for s_, f_ in FIG]
    seqs = [os.path.basename(ds.index[i][0]) for i in idx]
    frames = [ds.index[i][1] + 4 for i in idx]
    print(f"{n_eval} scored frames ({a.every=}) + {len(FIG)} figure frames", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"seq": np.array(seqs[:n_eval]), "frame": np.array(frames[:n_eval])}
    params, ms = {}, {}
    figdata = {}

    def gt_of(k):
        b = ds[idx[k]]
        return b, b["depth"].numpy(), b["mask"].numpy()

    def thermal_path(k):
        return _sorted_image_list(os.path.join(ROOT, seqs[k], "Thermal"))[frames[k]]

    # ours
    m = load_ours(device)
    params["ours"] = sum(p.numel() for p in m.parameters())
    rows, rows_med, scales, times = [], [], [], []
    with torch.no_grad():
        for k in range(len(idx)):
            b, gt, mask = gt_of(k)
            x = b["thermal_seq"][None].to(device)
            sync(device); t0 = time.perf_counter()
            pred = m(x, decode_all=False)[0][0].squeeze().float().cpu().numpy()
            sync(device); times.append(time.perf_counter() - t0)
            if k < n_eval:
                r, rm, s = metrics(pred, gt, mask)
                rows.append(r); rows_med.append(rm); scales.append(s)
            if k >= n_eval:
                tre = m.normalize(x[:, -1]).squeeze().float().cpu().numpy()
                figdata[f"{seqs[k]}_{frames[k]}"] = dict(gt=gt, mask=mask, ours=pred, trefnet=tre,
                                                        thermal=b["thermal_seq"][-1, 0].numpy())
            if k % 300 == 0:
                print(f"  ours {k}/{len(idx)}", flush=True)
    res["ours_raw"], res["ours_med"], res["ours_scale"] = np.array(rows), np.array(rows_med), np.array(scales)
    ms["ours"] = 1000 * np.median(times[5:n_eval])
    del m
    torch.cuda.empty_cache()

    for name in ("dav2", "zoe"):
        hf = HFModel(name, device)
        params[name] = hf.params
        for mode in ("gray", "inferno"):
            rows, rows_med, scales, times = [], [], [], []
            for k in range(len(idx)):
                _, gt, mask = gt_of(k)
                rgb = thermal_to_rgb(thermal_path(k), mode)
                sync(device); t0 = time.perf_counter()
                pred = hf(rgb)
                sync(device); times.append(time.perf_counter() - t0)
                if k < n_eval:
                    r, rm, s = metrics(pred, gt, mask)
                    rows.append(r); rows_med.append(rm); scales.append(s)
                if k >= n_eval:
                    figdata[f"{seqs[k]}_{frames[k]}"][f"{name}_{mode}"] = pred
                if k % 300 == 0:
                    print(f"  {name} {mode} {k}/{len(idx)}  {1000 * np.median(times):.0f} ms", flush=True)
            res[f"{name}_{mode}_raw"] = np.array(rows)
            res[f"{name}_{mode}_med"] = np.array(rows_med)
            res[f"{name}_{mode}_scale"] = np.array(scales)
            ms[f"{name}_{mode}"] = 1000 * np.median(times[5:n_eval])
            np.savez(OUT / "metrics.npz", **res, params=np.array([params]), ms=np.array([ms]))
        del hf
        torch.cuda.empty_cache()
    np.savez(OUT / "metrics.npz", **res, params=np.array([params]), ms=np.array([ms]))
    np.savez_compressed(OUT / "figdata.npz", **{f"{k}__{q}": v for k, d in figdata.items() for q, v in d.items()})
    print("saved", OUT, flush=True)


def fmt_row(name, r, extra=""):
    return f"| {name} | " + " | ".join(f"{x:.3f}" for x in r) + f" |{extra}"


def cmd_table(a):
    z = np.load(OUT / "metrics.npz", allow_pickle=True)
    params, ms = z["params"][0], z["ms"][0]
    seq = z["seq"]
    seqs = list(dict.fromkeys(seq))
    # variant of each RGB model with the lower frame-averaged AbsRel (the most favourable input for it)
    best = {}
    for n in ("zoe", "dav2"):
        best[n] = min(("gray", "inferno"), key=lambda m: z[f"{n}_{m}_raw"][:, 0].mean())
    key = {"zoe": f"zoe_{best['zoe']}", "dav2": f"dav2_{best['dav2']}", "ours": "ours"}
    order = ("zoe", "dav2", "ours")
    hdr = "| Model | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ |"
    sep = "|---|---|---|---|---|---|"

    print(f"### Main table (test split, {len(seq)} frames, frame average)\n")
    print(hdr + " Params | ms/frame |\n" + sep + "---|---|")
    for n in order:
        r = z[f"{key[n]}_raw"].mean(0)
        print(fmt_row(NAMES[n], r, f" {params[n] / 1e6:.1f} M | {ms[key[n]]:.0f} |"))
    print("\nReported in the paper (Table II): Eff-B0+RC 0.076 0.439 0.929 0.965 0.981; "
          "ZoeDepth 0.243 1.110 0.605 0.885 0.954; DepthAnything-V2 0.267 1.043 0.571 0.863 0.931")
    print(f"RGB input used in the main table: {best}")

    print("\n### Both RGB input variants (frame average, raw)\n")
    print(hdr + "\n" + sep)
    for n in ("zoe", "dav2"):
        for m in ("gray", "inferno"):
            print(fmt_row(f"{NAMES[n]} {m}", z[f"{n}_{m}_raw"].mean(0)))

    excl = seq != "zoom_semi_bright"
    print(f"\n### Without zoom_semi_bright (also in train.txt), {excl.sum()} frames\n")
    print(hdr + "\n" + sep)
    for n in order:
        print(fmt_row(NAMES[n], z[f"{key[n]}_raw"][excl].mean(0)))

    print("\n### Median-scaled (pred * median(gt)/median(pred) per frame), all test frames\n")
    print(hdr + " median scale |\n" + sep + "---|")
    for n in order:
        print(fmt_row(NAMES[n], z[f"{key[n]}_med"].mean(0), f" {np.median(z[f'{key[n]}_scale']):.2f} |"))

    print("\n### Per sequence (raw AbsRel / RMSE / a1)\n")
    print("| Sequence | frames | " + " | ".join(NAMES[n] for n in order) + " |")
    print("|---|---|" + "---|" * len(order))
    for s in seqs:
        mk = seq == s
        cells = []
        for n in order:
            r = z[f"{key[n]}_raw"][mk].mean(0)
            cells.append(f"{r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f}")
        print(f"| {s} | {mk.sum()} | " + " | ".join(cells) + " |")


def cmd_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(OUT / "figdata.npz")
    t = np.load(OUT / "metrics.npz", allow_pickle=True)
    best = {n: min(("gray", "inferno"), key=lambda m: t[f"{n}_{m}_raw"][:, 0].mean()) for n in ("zoe", "dav2")}
    cols = [("thermal", "(a) Thermal"), ("trefnet", "(b) T-RefNet"), ("gt", "(c) Ground truth"),
            (f"zoe_{best['zoe']}", "(d) ZoeDepth"), (f"dav2_{best['dav2']}", "(e) DepthAnything-V2"),
            ("ours", "(f) Ours (Eff-B0+RC)")]
    rows = [f"{s}_{f}" for s, f in FIG]
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.15 * len(rows)))
    for i, r in enumerate(rows):
        gt = z[f"{r}__gt"]
        v = gt[gt > 0]
        lo, hi = np.percentile(v, 2), np.percentile(v, 98)
        for j, (c, title) in enumerate(cols):
            im = z[f"{r}__{c}"]
            if c in ("thermal", "trefnet"):
                im = im[4:-4, 4:-4] if c == "trefnet" else im  # T-RefNet has a bright 1-3 px border
                p1, p2 = np.percentile(im, (1, 99))
                ax[i, j].imshow(np.clip((im - p1) / max(p2 - p1, 1e-6), 0, 1), cmap="inferno")
            else:
                im = np.where(im > 0, im, np.nan) if c == "gt" else im
                ax[i, j].imshow(im, cmap="viridis", vmin=lo, vmax=hi)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(title, fontsize=10)
        ax[i, 0].set_ylabel(r.rsplit("_", 1)[0] + f"\n#{r.rsplit('_', 1)[1]}", fontsize=8)
    plt.tight_layout()
    p = OUT / "fig_table2.png"
    plt.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "table", "figure"])
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table, "figure": cmd_figure}[a.cmd](a)
