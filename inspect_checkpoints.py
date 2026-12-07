import argparse
from collections import Counter
from pathlib import Path

import torch


MODEL_EXTS = {".pt", ".pth", ".ckpt"}
TEXT_EXTS = {".txt", ".json", ".yaml", ".yml", ".md", ".log", ".csv", ".cfg", ".ini"}
WRAPPER_KEYS = ("state_dict", "model_state_dict", "model")


def load_raw(path):
    return torch.load(str(path), map_location="cpu", weights_only=True)


def extract_state(raw):
    state = raw
    if isinstance(raw, dict):
        for key in WRAPPER_KEYS:
            if key in raw and isinstance(raw[key], dict):
                state = raw[key]
                break
    cleaned = {}
    if isinstance(state, dict):
        for key, value in state.items():
            if hasattr(value, "shape"):
                name = key[len("module."):] if key.startswith("module.") else key
                cleaned[name] = value
    return cleaned


def extra_entries(raw):
    extras = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if key in WRAPPER_KEYS or hasattr(value, "shape"):
                continue
            if isinstance(value, (int, float, str, bool)):
                extras[key] = value
            elif isinstance(value, dict) and len(value) <= 40:
                flat = {k: v for k, v in value.items() if isinstance(v, (int, float, str, bool))}
                extras[key] = flat if flat else f"dict with {len(value)} entries"
            elif isinstance(value, (list, tuple)):
                extras[key] = f"{type(value).__name__} with {len(value)} items"
            else:
                extras[key] = type(value).__name__
    return extras


def find_shape(state, suffix):
    for key, value in state.items():
        if key.endswith(suffix):
            return key, tuple(value.shape)
    return None, None


def describe(state):
    info = {}
    info["tensors"] = len(state)
    info["parameters"] = sum(int(v.numel()) for v in state.values())
    info["groups"] = dict(Counter(k.split(".")[0] for k in state))
    info["has_prenorm"] = any(k.startswith("normalize.") for k in state)
    info["has_liquid"] = any("liquid" in k.lower() for k in state)
    info["has_gru"] = any("gru" in k.lower() for k in state)
    info["proj_in"] = find_shape(state, "proj_in.weight")
    info["sens_w"] = find_shape(state, "sens_w")
    info["conv_stem"] = find_shape(state, "conv_stem.weight")
    return info


def suggested_args(info):
    parts = []
    shape = info["proj_in"][1]
    if shape:
        parts.append(f"--temporal_ch {shape[0]}")
    shape = info["sens_w"][1]
    if shape and len(shape) == 2:
        parts.append(f"--liquid_hidden {shape[1]}")
    return " ".join(parts) if parts else "(could not infer)"


def report_model(out, path, name):
    try:
        raw = load_raw(path)
    except Exception as exc:
        out(f"\n  [{name}] cannot read ({type(exc).__name__}: {str(exc)[:200]})")
        return
    state = extract_state(raw)
    extras = extra_entries(raw)
    info = describe(state)
    out(f"\n  [{name}]")
    out(f"    tensors={info['tensors']}  parameters={info['parameters']:,}")
    out(f"    groups: {info['groups']}")
    out(f"    normalize.* keys: {info['has_prenorm']}   liquid keys: {info['has_liquid']}   gru keys: {info['has_gru']}")
    out(f"    proj_in: {info['proj_in'][1]}   sens_w: {info['sens_w'][1]}   conv_stem: {info['conv_stem'][1]}")
    out(f"    suggested eval args: {suggested_args(info)}")
    if extras:
        out(f"    extra entries in file: {extras}")
    if not info["has_prenorm"]:
        out("    note: no normalize.* keys, eval_full.py uses use_prenorm=True and would fail to load this file")


def report_text(out, path, name, max_lines):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as exc:
        out(f"\n  [{name}] cannot read ({exc})")
        return
    out(f"\n  [{name}] first {min(len(lines), max_lines)} of {len(lines)} lines")
    for line in lines[:max_lines]:
        out(f"    {line[:200]}")


def main():
    parser = argparse.ArgumentParser(
        description="Recursively list everything under checkpoints and describe each model file."
    )
    here = Path(__file__).resolve().parent
    parser.add_argument("--root", type=str, default=str(here / "checkpoints"))
    parser.add_argument("--out", type=str, default=str(here / "checkpoints_report.txt"))
    parser.add_argument("--max_text_lines", type=int, default=40)
    parser.add_argument("--max_text_bytes", type=int, default=20000)
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Path does not exist: {root}")

    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    all_dirs = {root} | {p for p in root.rglob("*") if p.is_dir()}
    out(f"Checkpoint root: {root}")
    out(f"Folders: {len(all_dirs) - 1}   Files: {len(all_files)}   Total size: {sum(p.stat().st_size for p in all_files) / 1e6:.1f} MB")

    for folder in sorted(all_dirs):
        label = "(root)" if folder == root else str(folder.relative_to(root))
        files = sorted(p for p in folder.iterdir() if p.is_file())
        out(f"\n=== {label} ===")
        if not files:
            out("  no files directly in this folder")
        for p in files:
            out(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB")
        for p in files:
            ext = p.suffix.lower()
            name = p.name if folder == root else f"{label}\\{p.name}"
            if ext in MODEL_EXTS:
                report_model(out, p, name)
            elif ext in TEXT_EXTS and p.stat().st_size <= args.max_text_bytes:
                report_text(out, p, name, args.max_text_lines)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport saved to: {args.out}")


if __name__ == "__main__":
    main()
