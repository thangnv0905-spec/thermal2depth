"""Depth metrics (AbsRel, RMSE, a1-a3) of several checkpoints on the clips of a split list, per sequence.

  python liquid_network/eval_valid.py --ckpts a.pt,b.pt [--list test.txt] [--stride 2] [--clip_stride 3]

--stride subsamples the evaluated frames; --clip_stride is the frame gap inside each 5-frame clip (test.sh uses 3).
ALL averages over frames (as test.py does); SEQ-MEAN averages the per-sequence means; --exclude drops sequences
from an extra ALL row (zoom_semi_bright is in both train.txt and test.txt).
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import SequenceThermalDepthDataset  # noqa: E402
from finetune_geo import load_weights  # noqa: E402
from model import get_model  # noqa: E402
from utils import evaluate_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--root", default=os.path.expanduser("~/datasets/thermal-to-depth/dataset/train"))
    ap.add_argument("--list", default="valid.txt")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--clip_stride", type=int, default=1)
    ap.add_argument("--exclude", default="zoom_semi_bright")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SequenceThermalDepthDataset(a.root, os.path.join(a.root, a.list), seq_len=5, stride=a.clip_stride,
                                     return_last_only=True)
    idx = list(range(0, len(ds), a.stride))
    seq_of = [os.path.basename(ds.index[i][0]) for i in idx]
    loader = DataLoader(Subset(ds, idx), batch_size=4, shuffle=False, num_workers=4)
    for ck in a.ckpts.split(","):
        model = get_model(pretrained=False, num_channel=1, encoder_variant="efficientnet_b0", sequence=True,
                          temporal_ch=128, use_prenorm=True, liquid_hidden=64).to(device)
        load_weights(model, ck)
        model.eval()
        rows = []
        with torch.no_grad():
            for b in loader:
                pred = model(b["thermal_seq"].to(device), decode_all=False)[0][0].squeeze(1)
                for j in range(pred.shape[0]):
                    m = evaluate_metrics(pred[j:j + 1], b["depth"][j:j + 1].to(device), b["mask"][j:j + 1].to(device))
                    rows.append([float(m[k]) for k in ("abs_rel", "rmse", "a1", "a2", "a3")])
        rows = np.array(rows)
        seqs = list(dict.fromkeys(seq_of))

        def line(name, r):
            print(f"  {name:22s} n={len(r):5d}  AbsRel {r[:, 0].mean():.4f}  RMSE {r[:, 1].mean():.4f}  "
                  f"a1 {r[:, 2].mean():.4f}  a2 {r[:, 3].mean():.4f}  a3 {r[:, 4].mean():.4f}")

        print(f"== {ck}  (list {a.list}, clip_stride {a.clip_stride}, stride {a.stride})")
        means = []
        for s in seqs:
            r = rows[[k for k, q in enumerate(seq_of) if q == s]]
            line(s, r)
            means.append(r.mean(0))
        line("ALL (per frame)", rows)
        line("SEQ-MEAN", np.array(means))
        excl = set(a.exclude.split(",")) if a.exclude else set()
        if excl & set(seqs):
            line("ALL w/o semi_bright", rows[[k for k, q in enumerate(seq_of) if q not in excl]])
        sys.stdout.flush()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
