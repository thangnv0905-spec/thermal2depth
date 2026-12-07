import argparse
import csv
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import local_demo_eval as base


METRICS = ["abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"]
FRAME_FIELDS = ["sequence", "frame_index", "thermal_file", "valid_pixels"] + METRICS
SUMMARY_FIELDS = ["sequence", "split", "frames"] + [
    m + s for m in METRICS for s in ("_macro", "_micro")
]
SPLIT_FILES = {
    "train": "train.txt",
    "test": "test.txt",
    "train_indoor": "train_indoor.txt",
    "test_indoor": "test_indoor.txt",
}


def find_sequences(root: Path):
    sequences = []
    for thermal_dir in sorted(root.rglob("Thermal")):
        seq = thermal_dir.parent
        if (seq / "Depth_T").is_dir():
            sequences.append(seq)
    return sequences


def natural_key(text):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def pair_by_stem(seq: Path):
    thermal = {p.stem: p for p in base.sorted_thermal_files(seq / "Thermal")}
    depth = {p.stem: p for p in (seq / "Depth_T").glob("*.npy")}
    common = sorted(set(thermal) & set(depth), key=natural_key)
    unmatched = (len(thermal) - len(common), len(depth) - len(common))
    return [thermal[s] for s in common], [depth[s] for s in common], unmatched


def read_split_names(split_files):
    names = []
    for split_file in split_files:
        with open(split_file, "r", encoding="utf-8-sig") as f:
            for line in f:
                text = line.strip().replace("\\", "/")
                if text:
                    names.append(text)
    return names


def filter_sequences(sequences, root, names):
    by_name = {s.name: s for s in sequences}
    by_rel = {s.relative_to(root).as_posix(): s for s in sequences}
    selected = []
    missing = []
    for text in names:
        token = text.split()[0].strip("/")
        match = by_rel.get(token)
        if match is None:
            for part in token.split("/"):
                if part in by_name:
                    match = by_name[part]
                    break
        if match is None:
            missing.append(token)
        elif match not in selected:
            selected.append(match)
    return selected, missing


def load_split_labels(root: Path, names):
    members = {}
    for label, file_name in SPLIT_FILES.items():
        path = root / file_name
        if path.exists():
            parts = set()
            for text in read_split_names([path]):
                token = text.split()[0].strip("/")
                parts.update(token.split("/"))
            members[label] = parts
    labels = {}
    for name in names:
        found = [label for label, parts in members.items() if name in parts]
        labels[name] = ",".join(found) if found else "unlisted"
    return labels, members


class WindowDataset(Dataset):
    def __init__(self, sequences, seq_len, height, width, pstretch, clahe, stride):
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.pstretch = pstretch
        self.clahe = clahe
        self.names = []
        self.thermals = []
        self.depths = []
        self.index = []

        for seq in sequences:
            thermal_files, depth_files, unmatched = pair_by_stem(seq)
            if len(thermal_files) == 0:
                print(f"Skip {seq}: no thermal/depth pair with the same file name")
                continue
            if unmatched != (0, 0):
                print(
                    f"Warning {seq.name}: {unmatched[0]} thermal and {unmatched[1]} depth "
                    f"files have no partner and are ignored"
                )
            seq_id = len(self.names)
            self.names.append(seq.name)
            self.thermals.append(thermal_files)
            self.depths.append(depth_files)
            for t in range(0, len(thermal_files), stride):
                self.index.append((seq_id, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        seq_id, t = self.index[i]
        thermal_files = self.thermals[seq_id]

        start = max(0, t - self.seq_len + 1)
        ids = list(range(start, t + 1))
        while len(ids) < self.seq_len:
            ids.insert(0, 0)

        frames = [
            base.read_thermal_14bit(
                thermal_files[j],
                height=self.height,
                width=self.width,
                use_percentile_stretch=self.pstretch,
                use_clahe=self.clahe,
            )
            for j in ids
        ]
        seq = torch.from_numpy(np.stack(frames, axis=0)).float().unsqueeze(1)

        gt = np.load(str(self.depths[seq_id][t])).astype(np.float32)
        gt = cv2.resize(gt, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        return seq, torch.from_numpy(gt), seq_id, t


def summarize(rows):
    valid = [r for r in rows if r["valid_pixels"] > 0 and np.isfinite(r["abs_rel"])]
    out = {"frames": len(valid)}
    if not valid:
        for m in METRICS:
            out[m + "_macro"] = float("nan")
            out[m + "_micro"] = float("nan")
        return out

    weights = np.array([r["valid_pixels"] for r in valid], dtype=np.float64)
    for m in METRICS:
        values = np.array([r[m] for r in valid], dtype=np.float64)
        out[m + "_macro"] = float(values.mean())
        if m == "rmse":
            out[m + "_micro"] = float(np.sqrt((weights * values ** 2).sum() / weights.sum()))
        else:
            out[m + "_micro"] = float((weights * values).sum() / weights.sum())
    return out


def write_dict_rows(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_frame_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            row = {
                "sequence": r["sequence"],
                "frame_index": int(r["frame_index"]),
                "thermal_file": r["thermal_file"],
                "valid_pixels": int(float(r["valid_pixels"])),
            }
            for m in METRICS:
                row[m] = float(r[m])
            rows.append(row)
    return rows


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate every frame of every sequence under --root, saving one result folder per sequence."
    )
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--split_file", type=str, nargs="+", default=None)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(base.ROOT / "checkpoints" / "eff_liq_rat_64" / "best_model_ema.pt"),
    )
    parser.add_argument("--temporal_ch", type=int, default=128)
    parser.add_argument("--liquid_hidden", type=int, default=64)
    parser.add_argument("--output", type=str, default=str(base.ROOT / "eval_all_out"))
    parser.add_argument("--seq_len", type=int, default=5)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max_depth", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pstretch", action="store_true")
    parser.add_argument("--clahe", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output)
    for p in (root, checkpoint_path):
        if not p.exists():
            raise FileNotFoundError(f"Path does not exist: {p}")
    per_seq_dir = output_dir / "per_sequence"
    per_seq_dir.mkdir(parents=True, exist_ok=True)

    sequences = find_sequences(root)
    if args.split_file:
        for sf in args.split_file:
            if not Path(sf).exists():
                raise FileNotFoundError(f"Split file does not exist: {sf}")
        names = read_split_names(args.split_file)
        sequences, missing = filter_sequences(sequences, root, names)
        print(f"Split files {args.split_file}: {len(sequences)} sequences selected")
        if missing:
            print(f"Not found under root ({len(missing)}): {missing}")
    if not sequences:
        raise RuntimeError(f"No folder containing Thermal/ and Depth_T/ found under {root}")

    all_names = [s.name for s in sequences]
    labels, members = load_split_labels(root, all_names)

    settings = {
        "stride": max(1, args.stride),
        "max_depth": args.max_depth,
        "pstretch": args.pstretch,
        "clahe": args.clahe,
        "seq_len": args.seq_len,
        "height": args.height,
        "width": args.width,
        "temporal_ch": args.temporal_ch,
        "liquid_hidden": args.liquid_hidden,
        "checkpoint": str(checkpoint_path),
    }

    rows_by_seq = {}
    to_run = []
    for seq in sequences:
        seq_out = per_seq_dir / seq.name
        frame_csv = seq_out / "metrics_per_frame.csv"
        marker = seq_out / "settings.json"
        if args.resume and frame_csv.exists() and marker.exists():
            if load_json(marker) == settings:
                rows_by_seq[seq.name] = read_frame_csv(frame_csv)
                print(f"Resume: {seq.name} already done ({len(rows_by_seq[seq.name])} frames)")
                continue
            print(f"Resume: {seq.name} was run with different settings, running again")
        to_run.append(seq)

    t0 = time.time()

    if to_run:
        dataset = WindowDataset(
            to_run, args.seq_len, args.height, args.width,
            args.pstretch, args.clahe, max(1, args.stride),
        )
        if len(dataset) == 0:
            raise RuntimeError("No valid frames to evaluate.")

        expected = {name: 0 for name in dataset.names}
        for seq_id, _ in dataset.index:
            expected[dataset.names[seq_id]] += 1
        counts = {name: 0 for name in dataset.names}
        finished = 0

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")
        print(f"Sequences to run: {len(dataset.names)} | frames to evaluate: {len(dataset)}")

        model = base.get_model(
            pretrained=False,
            num_channel=1,
            encoder_variant="efficientnet_b0",
            sequence=True,
            temporal_ch=args.temporal_ch,
            use_prenorm=True,
            liquid_hidden=args.liquid_hidden,
        ).to(device)
        base.load_checkpoint(model, checkpoint_path, device)
        model.eval()

        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
        )

        new_rows = []
        done = 0

        with torch.inference_mode():
            for seq, gt, seq_ids, t_ids in loader:
                seq = seq.to(device, non_blocking=True)
                out = model(seq, decode_all=False)[0]
                if isinstance(out, (list, tuple)):
                    out = out[0]
                pred_batch = out.detach().float().cpu().numpy()
                pred_batch = pred_batch.reshape(-1, pred_batch.shape[-2], pred_batch.shape[-1])
                gt_batch = gt.numpy()

                for k in range(pred_batch.shape[0]):
                    pred = pred_batch[k]
                    if pred.shape != (args.height, args.width):
                        pred = cv2.resize(
                            pred, (args.width, args.height), interpolation=cv2.INTER_LINEAR
                        )
                    g = gt_batch[k]
                    mask = (g > 0) & np.isfinite(g)
                    if args.max_depth > 0:
                        mask &= g <= args.max_depth
                    metrics = base.compute_depth_metrics(g, pred, mask)

                    s = int(seq_ids[k])
                    t = int(t_ids[k])
                    name = dataset.names[s]
                    row = {
                        "sequence": name,
                        "frame_index": t + 1,
                        "thermal_file": dataset.thermals[s][t].name,
                        **metrics,
                    }
                    new_rows.append(row)
                    rows_by_seq.setdefault(name, []).append(row)
                    counts[name] += 1

                    if counts[name] == expected[name]:
                        finished += 1
                        seq_out = per_seq_dir / name
                        seq_out.mkdir(parents=True, exist_ok=True)
                        seq_rows = rows_by_seq[name]
                        summary = {"sequence": name, "split": labels.get(name, "unlisted"), **summarize(seq_rows)}
                        write_dict_rows(seq_out / "metrics_per_frame.csv", FRAME_FIELDS, seq_rows)
                        write_dict_rows(seq_out / "metrics_summary.csv", SUMMARY_FIELDS, [summary])
                        save_json(seq_out / "settings.json", settings)
                        print(
                            f">>> [{finished}/{len(dataset.names)}] {name} ({summary['frames']} frames) | "
                            f"AbsRel={summary['abs_rel_macro']:.4f} "
                            f"RMSE={summary['rmse_macro']:.4f} "
                            f"d1={summary['delta1_macro']:.4f} "
                            f"| saved to {seq_out}"
                        )

                done += pred_batch.shape[0]
                if (done // args.batch_size) % 50 == 0 or done == len(dataset):
                    elapsed = time.time() - t0
                    running = summarize(new_rows)
                    print(
                        f"[{done}/{len(dataset)}] {elapsed:.0f}s | "
                        f"running AbsRel={running['abs_rel_macro']:.4f} "
                        f"RMSE={running['rmse_macro']:.4f} "
                        f"d1={running['delta1_macro']:.4f}"
                    )

    final_names = [n for n in all_names if n in rows_by_seq]
    rows = [r for n in final_names for r in rows_by_seq[n]]
    if not rows:
        raise RuntimeError("No results to report.")

    write_dict_rows(output_dir / "metrics_per_frame.csv", FRAME_FIELDS, rows)

    seq_rows = []
    for name in final_names:
        seq_rows.append({"sequence": name, "split": labels.get(name, "unlisted"), **summarize(rows_by_seq[name])})
    write_dict_rows(output_dir / "metrics_per_sequence.csv", SUMMARY_FIELDS, seq_rows)

    overall = {"sequence": "ALL", "split": "-", **summarize(rows)}
    write_dict_rows(output_dir / "metrics_overall.csv", SUMMARY_FIELDS, [overall])

    split_rows = []
    for label, parts in members.items():
        subset = [r for r in rows if r["sequence"] in parts]
        if subset:
            split_rows.append({"sequence": f"[{label}]", "split": label, **summarize(subset)})
    if split_rows:
        write_dict_rows(output_dir / "metrics_by_split.csv", SUMMARY_FIELDS, split_rows)

    header = (
        f"{'abs_rel':>10}{'rmse':>10}{'delta1':>10}{'delta2':>10}{'delta3':>10}"
    )

    print("\n========== PER SEQUENCE (macro mean over frames) ==========")
    print(f"{'sequence':<28}{'split':<20}{'frames':>7}{header}")
    for e in seq_rows:
        print(
            f"{e['sequence']:<28}{e['split']:<20}{e['frames']:>7}"
            f"{e['abs_rel_macro']:>10.4f}{e['rmse_macro']:>10.4f}{e['delta1_macro']:>10.4f}"
            f"{e['delta2_macro']:>10.4f}{e['delta3_macro']:>10.4f}"
        )

    if split_rows:
        print("\n========== BY SPLIT (macro mean over frames) ==========")
        print(f"{'split':<28}{'':<20}{'frames':>7}{header}")
        for e in split_rows:
            print(
                f"{e['sequence']:<28}{'':<20}{e['frames']:>7}"
                f"{e['abs_rel_macro']:>10.4f}{e['rmse_macro']:>10.4f}{e['delta1_macro']:>10.4f}"
                f"{e['delta2_macro']:>10.4f}{e['delta3_macro']:>10.4f}"
            )

    print(f"\n========== OVERALL ({overall['frames']} frames, {len(final_names)} sequences) ==========")
    print(f"{'metric':>9}{'macro (per-frame mean)':>26}{'micro (pixel-weighted)':>26}")
    for m in METRICS:
        print(f"{m:>9}{overall[m + '_macro']:>26.6f}{overall[m + '_micro']:>26.6f}")

    print(f"\nTime: {time.time() - t0:.0f}s")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
