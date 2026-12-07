import argparse
import csv
from pathlib import Path

import numpy as np


METRICS = ["abs_rel", "rmse", "mae", "delta1", "delta2", "delta3"]


def load_rows(path):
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


def valid_rows(rows):
    return [r for r in rows if r["valid_pixels"] > 0 and np.isfinite(r["abs_rel"])]


def frame_mean(rows):
    valid = valid_rows(rows)
    return {m: float(np.mean([r[m] for r in valid])) for m in METRICS}


def pixel_weighted(rows):
    valid = valid_rows(rows)
    weights = np.array([r["valid_pixels"] for r in valid], dtype=np.float64)
    out = {}
    for m in METRICS:
        values = np.array([r[m] for r in valid], dtype=np.float64)
        if m == "rmse":
            out[m] = float(np.sqrt((weights * values ** 2).sum() / weights.sum()))
        else:
            out[m] = float((weights * values).sum() / weights.sum())
    return out


def sequence_mean(groups):
    per_seq = [frame_mean(rows) for rows in groups.values() if valid_rows(rows)]
    return {m: float(np.mean([s[m] for s in per_seq])) for m in METRICS}


def worst_segments(rows, size, top):
    segments = []
    for start in range(0, len(rows), size):
        chunk = rows[start:start + size]
        vals = [r["abs_rel"] for r in chunk if np.isfinite(r["abs_rel"])]
        if vals:
            segments.append((
                float(np.mean(vals)),
                chunk[0]["frame_index"],
                chunk[-1]["frame_index"],
                chunk[0]["thermal_file"],
                chunk[-1]["thermal_file"],
            ))
    segments.sort(key=lambda s: s[0], reverse=True)
    return segments[:top]


def print_metric_table(title, values, count, unit="frames"):
    print(f"\n{title} ({count} {unit})")
    print("  " + "".join(f"{m:>10}" for m in METRICS))
    print("  " + "".join(f"{values[m]:>10.4f}" for m in METRICS))


def main():
    parser = argparse.ArgumentParser(
        description="Recompute metrics for any subset of sequences from metrics_per_frame.csv and locate weak segments."
    )
    parser.add_argument("--csv", type=str, default="eval_test_out/metrics_per_frame.csv")
    parser.add_argument("--sequences", type=str, nargs="+", default=None)
    parser.add_argument("--bin", type=int, default=100)
    parser.add_argument("--worst", type=int, default=3)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"File does not exist: {csv_path}")

    rows = load_rows(csv_path)
    groups = {}
    for r in rows:
        groups.setdefault(r["sequence"], []).append(r)

    if args.sequences:
        missing = [s for s in args.sequences if s not in groups]
        if missing:
            raise RuntimeError(f"Sequences not in csv: {missing}. Available: {list(groups)}")
        groups = {s: groups[s] for s in args.sequences}

    selected = [r for rows_ in groups.values() for r in rows_]
    n_frames = len(valid_rows(selected))

    print(f"Sequences: {list(groups)}")
    print_metric_table("Frame mean (every frame has equal weight)", frame_mean(selected), n_frames)
    print_metric_table("Pixel-weighted (frames with more valid pixels weigh more)", pixel_weighted(selected), n_frames)
    print_metric_table("Sequence mean (every sequence has equal weight)", sequence_mean(groups), len(groups), "sequences")

    print("\nPer sequence (abs_rel)")
    print(f"{'sequence':<24}{'frames':>8}{'mean':>9}{'median':>9}{'p90':>9}{'>0.3':>8}")
    for name, rows_ in groups.items():
        vals = np.array([r["abs_rel"] for r in valid_rows(rows_)], dtype=np.float64)
        print(
            f"{name:<24}{len(vals):>8}{vals.mean():>9.4f}{np.median(vals):>9.4f}"
            f"{np.percentile(vals, 90):>9.4f}{(vals > 0.3).mean():>8.1%}"
        )

    print(f"\nWorst segments of {args.bin} consecutive frames (abs_rel)")
    for name, rows_ in groups.items():
        print(f"  {name}")
        for mean_val, f0, f1, name0, name1 in worst_segments(rows_, args.bin, args.worst):
            print(f"    abs_rel={mean_val:.4f}  frames {f0}-{f1}  ({name0} ... {name1})")


if __name__ == "__main__":
    main()
