"""Tables of the thesis: the six networks of the paper + ZoeDepth + DepthAnything-V2, on real and on simulated data.

  python compare_models.py train all            # six networks, same data / steps / loss; resumes after an interruption
  python compare_models.py train all --steps 24000     # goes on from the last step, for every network alike
  python compare_models.py eval all             # depth metrics + path error -> ~/t2d_out/compare/eval_<model>.npz
  python compare_models.py table                # -> ~/t2d_out/compare/tables.md
  python compare_models.py train|eval|table all --paper     # table 1a, protocol of the paper (see below), in its own folders

Fixed before any result was known:
* every network is trained from the same start (ImageNet encoder where one exists; ResNet8 has none) with the same number
  of steps, clips, loss and learning rate, on real clips + simulated clips; the last EMA weights are used (no selection);
* zoom_semi_bright is in both train.txt and test.txt of the authors: it is removed from training here;
* table 1: the 9 sequences of test.txt + valid.txt, none used for training; every sequence has the same weight, because
  zoom_semi_bright alone is 69 % of the frames of test.txt. The frame average over test.txt (paper) is given as well;
* table 2: 8 simulated rooms, none used for training; the list was fixed before any result on rooms 4-8 was known.
  Depth metrics only, like the tables of the paper; eval --paths adds the path error (corners followed on the RAW thermal
  image for every model, so only the depth differs).
* --paper (table 1a, only to compare with the numbers of the paper): every network goes on from its --base weights with
  the full train.txt of the authors, real clips only (3 per step), and is scored on test.txt with the frame average.
  zoom_semi_bright is then in training AND test, as in the paper: these scores are optimistic and are labelled so.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
REAL = Path("~/datasets/thermal-to-depth/dataset/train").expanduser()
SIM = Path("~/datasets/sim_room_train2").expanduser()
ROOMS = Path("~/datasets/sim_dataset").expanduser()
OUT = Path("~/t2d_out/compare").expanduser()
CK = REPO / "checkpoints/compare"
OVERLAP = {"zoom_semi_bright"}
H, W, T = 256, 320, 5
PAPER_CK, PAPER_OUT = REPO / "checkpoints/compare_paper", OUT / "bang_1a"
# table II of the paper (arXiv 2603.14998)
PAPER = {"zoe": (.243, 1.110, .605, .885, .954), "dav2": (.267, 1.043, .571, .863, .931), "resnet8_gru": (.109, .516, .886, .943, .969),
         "mobilenet_gru": (.085, .453, .911, .951, .971), "eff_gru": (.079, .424, .920, .955, .971), "eff_rc": (.076, .439, .929, .965, .981)}
KEYS = ("abs_rel", "rmse", "a1", "a2", "a3")

# name: (label, code folder, encoder, recurrent block, T-RefNet)
NETS = {
    "noRB": ("Eff-B0 noRB", "gru", "efficientnet_b0", None, True),
    "gru_noTRN": ("Eff-B0+GRU noTRN", "gru", "efficientnet_b0", "ConvGRU", False),
    "resnet8_gru": ("ResNet8+GRU", "gru", "dronet", "ConvGRU", True),
    "mobilenet_gru": ("MobileNet+GRU", "gru", "mobilenetv3_small_100", "ConvGRU", True),
    "eff_gru": ("Eff-B0+GRU", "gru", "efficientnet_b0", "ConvGRU", True),
    "eff_rc": ("Eff-B0+RC", "liquid_network", "efficientnet_b0", "RC", True),
}
RGB = {"zoe": "ZoeDepth", "dav2": "DepthAnything-V2"}
# same architecture as eff_rc with other weights; trained longer and partly on zoom_semi_bright -> never in the ranking
EXTRA = {"author": ("Eff-B0+RC, trọng số của tác giả", REPO / "checkpoints/eff_liq_rat_64/best_model_ema.pt"),
         "final": ("Eff-B0+RC, bản cuối của đồ án", REPO / "checkpoints/ft_sim_avg/best.pt")}


def lines(p):
    return [x.strip() for x in open(p) if x.strip() and not x.startswith("#")]


class LastFrame(torch.nn.Module):
    """noRB: the frames of a clip are encoded independently (same batch statistics as the others), the last one is kept."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, decode_all=False):
        B, T_, C, h, w = x.shape
        if not self.training:
            d, n = self.net(x[:, -1])
            return [d], n
        d, n = self.net(x.reshape(B * T_, C, h, w))
        pick = torch.arange(B, device=x.device) * T_ + T_ - 1
        return [a[pick] for a in d], n[pick]


def build(key, pretrained=False):
    """The two code folders use the same module names: import from the right one, then forget the modules."""
    _, folder, enc, rb, trn = NETS["eff_rc" if key in EXTRA else key]
    sys.path.insert(0, str(REPO / folder))
    names = ("model", "DispNet", "encoder_factory", "efficientnet_encoder", "resnet_mobilenet_encoder", "dronet_encoder", "temporal_liquid", "convgru")
    for n in names:
        sys.modules.pop(n, None)
    from model import get_model
    kw = dict(liquid_hidden=64, temporal_ch=128) if folder == "liquid_network" else {}
    m = get_model(pretrained=pretrained, num_channel=1, encoder_variant=enc, sequence=rb is not None, use_prenorm=trn, **kw)
    for n in names:
        sys.modules.pop(n, None)
    sys.path.pop(0)
    return m if rb else LastFrame(m)


def shared():
    sys.path.insert(0, str(REPO / "liquid_network"))
    from dataset import SequenceThermalDepthDataset
    from loss_functions import combined_loss_seq
    return SequenceThermalDepthDataset, combined_loss_seq


# ------------------------------------------------------------------------------------------------ training
def train(key, a):
    DS, loss_fn = shared()
    from torch.utils.data import DataLoader, RandomSampler
    d = (PAPER_CK if a.paper else CK) / key
    d.mkdir(parents=True, exist_ok=True)
    if (d / "final.pt").is_file() and json.loads((d / "info.json").read_text())["steps"] >= a.steps:
        print(f"{key}: already trained", flush=True)
        return
    names = [s for s in lines(REAL / "train.txt") if a.paper or s not in OVERLAP]
    (d / "real.txt").write_text("\n".join(names))
    (d / "sim.txt").write_text("\n".join(lines(SIM / "train.txt")))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(d / "state.pt", map_location="cpu", weights_only=True) if (d / "state.pt").is_file() else None
    step = st["step"] if st else 0
    for f in (random.seed, np.random.seed, torch.manual_seed):
        f(step)                                           # same clips for every network
    m = build(key, pretrained=st is None and not a.scratch and not a.paper).to(dev)
    if a.paper and st is None:
        if json.loads((CK / key / "info.json").read_text())["steps"] < a.base:
            raise SystemExit(f"Error: {key}: the {a.base}-step weights are not ready")
        m.load_state_dict(torch.load(CK / key / "final.pt", map_location="cpu", weights_only=True))
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ema = {k: v.detach().clone() for k, v in m.state_dict().items()}
    if st:
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        ema = {k: v.to(dev) for k, v in st["ema"].items()}
    n = a.steps - step

    def loader(root, lst, k, seed, w):
        ds = DS(str(root), str(lst), seq_len=T, return_last_only=True, augment_flip=True)
        g = torch.Generator().manual_seed(seed + step)
        return iter(DataLoader(ds, batch_size=k, num_workers=w, drop_last=True, generator=g, persistent_workers=True,
                               sampler=RandomSampler(ds, replacement=True, num_samples=n * k, generator=g)))
    real = loader(REAL, d / "real.txt", 3 if a.paper else 2, 11, 3)
    sim = None if a.paper else loader(SIM, d / "sim.txt", 1, 12, 2)
    m.train()
    t0, hist, first, bad = time.time(), [], step, 0
    while step < a.steps:
        q = [next(real)] + ([next(sim)] if sim else [])
        x, gt, mk = [torch.cat([b[k] for b in q]).to(dev, non_blocking=True) for k in ("thermal_seq", "depth", "mask")]
        step += 1
        lr = 1e-6 + .5 * (a.lr - 1e-6) * (1 + math.cos(math.pi * step / a.steps))
        for grp in opt.param_groups:
            grp["lr"] = lr * min(1, step / 200)
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            out = m(x, decode_all=False)
        loss = loss_fn(out[0][0].float().squeeze(1), gt, mk, image=out[1].float(), alpha=.9, beta=.4, gamma=.1, delta=0., theta=.1, temporal_lambda=0.)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            if bad > 20:
                raise SystemExit(f"Error: {key}: loss is not finite")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        dc = min(.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for k, v in m.state_dict().items():
                ema[k].mul_(dc).add_(v, alpha=1 - dc) if v.dtype.is_floating_point else ema[k].copy_(v)
        hist.append(float(loss))
        if step % a.log == 0:
            el = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
            print(f"{key} step {step}/{a.steps} loss {np.mean(hist[-a.log:]):.4f} {el / (step - first):.2f} s/step, "
                  f"eta {el / (step - first) * (a.steps - step) / 60:.0f} min, {mem:.2f} GB", flush=True)
        if step % 500 == 0 or step == a.steps:
            torch.save(dict(step=step, model=m.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), ema=ema), d / "state.tmp")
            os.replace(d / "state.tmp", d / "state.pt")
    torch.save(ema, d / "final.pt")
    (d / "info.json").write_text(json.dumps(dict(steps=a.steps, lr=a.lr, real=names, sim=0 if a.paper else len(lines(SIM / "train.txt")))))
    print(f"[trained] {key}", flush=True)


# ------------------------------------------------------------------------------------------------ evaluation
def scores(pred, gt):
    v = (gt > 0) & np.isfinite(pred)
    g, p = gt[v], np.maximum(pred[v], 1e-3)
    r = np.maximum(g / p, p / g)
    return [np.mean(np.abs(g - p) / g), math.sqrt(np.mean((g - p) ** 2)), np.mean(r < 1.25), np.mean(r < 1.25 ** 2), np.mean(r < 1.25 ** 3)]


class Predictor:
    def __init__(self, key, ck=CK):
        self.key, self.dev = key, torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rb = 0
        if key in RGB:
            sys.path.insert(0, str(REPO))
            sys.path.insert(0, str(REPO / "liquid_network"))
            import eval_table2 as E2
            self.E2, self.hf = E2, E2.HFModel(key, self.dev)
            self.params = self.hf.params
            return
        self.m = build(key).to(self.dev)
        w = torch.load(EXTRA[key][1] if key in EXTRA else ck / key / "final.pt", map_location="cpu", weights_only=True)
        w = w.get("state_dict", w.get("model_state_dict", w)) if isinstance(w, dict) else w
        self.m.load_state_dict({k.removeprefix("module."): v for k, v in w.items()}, strict=True)
        self.m.eval()
        self.params = sum(p.numel() for p in self.m.parameters())
        self.rb = sum(p.numel() for n, p in self.m.named_parameters() if n.split(".")[0] in ("gru", "temporal", "proj_in", "proj_out"))

    @torch.no_grad()
    def __call__(self, paths, frames, i):
        """Depth of frame i: the networks see the frames i-4..i, the RGB models frame i as an inferno image."""
        if self.key in RGB:
            return self.hf(self.E2.thermal_to_rgb(str(paths[i]), "inferno"))
        x = np.stack([frames(max(0, k)) for k in range(i - T + 1, i + 1)])
        return self.m(torch.from_numpy(x)[None, :, None].to(self.dev), decode_all=False)[0][0].float().cpu().numpy().reshape(H, W)


def evaluate(key, a):
    from functools import lru_cache
    sys.path[:0] = [str(REPO), str(REPO / "ros2_ws/src/thermal_depth_sim")]
    from thermal_depth_sim import core, odometry
    from thermal_depth_sim.feature_odometry import FeatureOdometry
    out = PAPER_OUT if a.paper else OUT
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"eval_{key}.npz"
    if f.is_file() and not a.redo:
        print(f"{key}: already evaluated", flush=True)
        return
    P, res, tt = Predictor(key, PAPER_CK if a.paper else CK), {}, []

    def one(seq, i, frames):
        if P.dev.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        d = P(seq.thermal_paths, frames, i)
        tt.append(time.perf_counter() - t)
        return d
    for s in lines(REAL / "test.txt") + ([] if a.paper else lines(REAL / "valid.txt")):
        seq = core.ThermalSequence(REAL / s)
        frames = lru_cache(16)(lambda k, q=seq: core.normalize_thermal(q.read_raw(k), H, W).astype(np.float32))
        idx = range(T - 1, len(seq), a.every)
        M = []
        for i in idx:
            g = seq.read_gt(i)
            if g is None:
                continue
            g = g if g.shape == (H, W) else core.cv2.resize(g, (W, H), interpolation=core.cv2.INTER_NEAREST)
            if (g > 0).any():
                M.append(scores(one(seq, i, frames), g))
        res[f"real/{s}"] = np.array(M)
        print(f"  {key} {s}: AbsRel {np.mean(M, 0)[0]:.3f} ({len(M)} frames)", flush=True)
    for s in [] if a.paper else a.rooms.split(","):
        d = ROOMS / s
        seq = core.ThermalSequence(d, pose_offset=1)
        frames = lru_cache(16)(lambda k, q=seq: core.normalize_thermal(q.read_raw(k), H, W).astype(np.float32))
        if not a.paths:                                   # as in the paper: frames -> network -> depth metrics
            M = [scores(one(seq, i, frames), seq.read_gt(i)) for i in range(T - 1, len(seq), a.every)]
            res[f"sim/{s}"] = np.array(M)
            print(f"  {key} {s}: AbsRel {np.mean(M, 0)[0]:.3f} ({len(M)} frames)", flush=True)
            continue
        G = np.array([seq.pose(i) for i in range(len(seq))])
        odo = FeatureOdometry(core.scale_intrinsics(seq.K, (seq.height, seq.width), (H, W)), H, W)
        odo.reset(G[0])
        M, prev = [], None
        for i in range(len(seq)):
            z, raw = one(seq, i, frames), seq.read_raw(i)
            odo.step(z, raw, duplicate=odometry.is_duplicate(raw, prev))
            prev = raw
            if i % a.every == 0:
                M.append(scores(z, seq.read_gt(i)))
        E = odo.final_trajectory()[:, :3, 3]
        err = float(np.linalg.norm(E - G[:, :3, 3], axis=1).mean())
        res[f"sim/{s}"], res[f"path/{s}"], res[f"traj/{s}"] = np.array(M), err, E
        print(f"  {key} {s}: AbsRel {np.mean(M, 0)[0]:.3f} path error {err:.2f} m", flush=True)
    np.savez(f, **res, params=P.params, rb=P.rb, ms=1000 * np.median(tt[5:]))
    print(f"[evaluated] {key}", flush=True)


# ------------------------------------------------------------------------------------------------ tables
def table(a):
    label = {**RGB, **{k: v[0] for k, v in NETS.items()}, **{k: v[0] for k, v in EXTRA.items()}}
    R = {k: np.load(OUT / f"eval_{k}.npz") for k in label if (OUT / f"eval_{k}.npz").is_file()}
    main, extra = [k for k in R if k not in EXTRA], [k for k in R if k in EXTRA]
    test, valid = lines(REAL / "test.txt"), lines(REAL / "valid.txt")
    macro = lambda k, kind, ss: np.mean([R[k][f"{kind}/{s}"].mean(0) for s in ss], 0)

    def show(head, rows, low):
        """rows: key -> values. Best value of the ranked models in bold; low: the columns where small is good."""
        print("| Mô hình | " + " | ".join(head) + " |\n|---|" + "---|" * len(head))
        best = [(min if low[j] else max)(round(rows[k][j], 3) for k in main if rows[k][j] > 0) for j in range(len(head))]
        for k in main + extra:
            c = [(f"**{v:.3f}**" if k in main and round(v, 3) == b else f"{v:.3f}") for v, b in zip(rows[k], best)]
            print(f"| {label[k]}{' †' if k in extra else ''} | " + " | ".join(c) + " |")
        print()
    H5, L5 = ["AbsRel ↓", "RMSE ↓", "a1 ↑", "a2 ↑", "a3 ↑"], [1, 1, 0, 0, 0]
    dark = [s for s in test + valid if "dark" in s]
    print(f"## Bảng 1. Dataset thật ({len(test + valid)} chuỗi không dùng để huấn luyện, mỗi chuỗi trọng số bằng nhau)\n")
    show(H5 + ["AbsRel phòng tối ↓"], {k: [*macro(k, "real", test + valid), macro(k, "real", dark)[0]] for k in R}, L5 + [1])
    rooms = [x[4:] for x in R[main[0]].files if x.startswith("sim/")]
    print(f"## Bảng 2. Dataset mô phỏng tự tạo ({', '.join(rooms)})\n")
    show(H5, {k: macro(k, "sim", rooms) for k in R}, L5)
    print("### Bảng 2b. AbsRel từng phòng\n")
    show([f"Phòng {int(r[:2])} ↓" for r in rooms], {k: [R[k][f"sim/{r}"].mean(0)[0] for r in rooms] for k in R}, [1] * len(rooms))
    if all(f"path/{r}" in R[k].files for k in R for r in rooms):
        print("### Lệch đường trung bình từng phòng (m)\n")
        show([f"Phòng {int(r[:2])} ↓" for r in rooms], {k: [float(R[k][f"path/{r}"]) for r in rooms] for k in R}, [1] * len(rooms))
    print("## Độ nặng và tốc độ\n")
    show(["Tham số (triệu) ↓", "Riêng khối hồi quy (triệu)", "ms/frame ↓"], {k: [float(R[k]["params"]) / 1e6, float(R[k]["rb"]) / 1e6, float(R[k]["ms"])] for k in R}, [1, 1, 1])
    print("## Phụ: test.txt, trung bình theo frame như bài báo\n")
    show(H5, {k: np.concatenate([R[k][f"real/{s}"] for s in test]).mean(0) for k in R}, L5)
    print("## Cấu tạo từng mô hình\n\n| Mô hình | Encoder | Khối hồi quy | T-RefNet |\n|---|---|---|---|")
    for k, (n, _, e, rb, trn) in NETS.items():
        enc = {"efficientnet_b0": "EfficientNet-B0", "dronet": "ResNet8", "mobilenetv3_small_100": "MobileNetV3-Small"}[e]
        print(f"| {n} | {enc} | {rb or 'KHÔNG'} | {'có' if trn else 'KHÔNG'} |")
    print("\n† Cùng cấu tạo Eff-B0+RC nhưng huấn luyện lâu hơn và đã thấy zoom_semi_bright, nên không xếp hạng cùng các bản trên.")


def table_paper(a):
    """Table 1a: test.txt, frame average, next to the numbers printed in the paper. The RGB models are not trained: same evals."""
    test = lines(REAL / "test.txt")
    label = {**RGB, **{k: v[0] for k, v in NETS.items()}}
    R = {k: np.load((OUT if k in RGB else PAPER_OUT) / f"eval_{k}.npz") for k in label}
    val = {k: np.concatenate([R[k][f"real/{s}"] for s in test]).mean(0) for k in R}
    new = {k: np.concatenate([R[k][f"real/{s}"] for s in test if s not in OVERLAP]).mean(0)[0] for k in R}
    best = [f(round(v[j], 3) for v in val.values()) for j, f in enumerate((min, min, max, max, max))]
    print("## Bảng 1a. Dataset của tác giả, theo cách của bài báo (test.txt, trung bình theo frame)\n")
    print("| Mô hình | AbsRel ↓ | RMSE ↓ | a1 ↑ | a2 ↑ | a3 ↑ | Bài báo: AbsRel / RMSE / a1 / a2 / a3 | AbsRel khi bỏ zoom_semi_bright ↓ |\n|" + "---|" * 8)
    for k, v in val.items():
        c = [f"**{x:.3f}**" if round(x, 3) == b else f"{x:.3f}" for x, b in zip(v, best)]
        print(f"| {label[k]} | " + " | ".join(c) + " | " + (" / ".join(f"{x:.3f}" for x in PAPER[k]) if k in PAPER else "không có") + f" | {new[k]:.3f} |")
    n = {s: len(R["eff_rc"][f"real/{s}"]) for s in test}
    print(f"\nLưu ý: zoom_semi_bright nằm trong cả train.txt và test.txt của tác giả ({100 * n['zoom_semi_bright'] / sum(n.values()):.0f}% số frame test), nên số ở bảng này"
          " đẹp hơn khả năng thật trên cảnh mới. ZoeDepth và DepthAnything-V2 không được huấn luyện trên dữ liệu này.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval", "table"])
    ap.add_argument("models", nargs="?", default="all")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--log", type=int, default=100)
    ap.add_argument("--scratch", action="store_true", help="no ImageNet encoder weights")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--rooms", default="01_sang_di_thang_a,02_toi_vong_tron_a,03_ba_hanh_lang_a,"
                    "04_vat_can_luon_a,05_vat_can_so_tam_a,06_dem_tuong_phan_thap_a,07_van_phong_a,08_nha_kho_a")
    ap.add_argument("--paths", action="store_true", help="eval: also the path error in the simulated rooms (slow)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--paper", action="store_true", help="table 1a: training list, test list and average of the paper")
    ap.add_argument("--base", type=int, default=24000, help="--paper: steps the starting weights must have")
    a = ap.parse_args()
    if a.cmd == "table":
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            (table_paper if a.paper else table)(a)
        (PAPER_OUT / "bang_1a.md" if a.paper else OUT / "tables.md").write_text(buf.getvalue())
        print(buf.getvalue())
    else:
        allk = list(NETS) if a.cmd == "train" or a.paper else list(NETS) + list(EXTRA) + list(RGB)
        for k in allk if a.models == "all" else a.models.split(","):
            (train if a.cmd == "train" else evaluate)(k, a)
