#!/usr/bin/env bash
# One-command demo of part 1: thermal images -> depth network -> panels + metrics (no ROS needed).
#
#   ./run_depth.sh                          # no_zoom_dark2, every 20th frame
#   ./run_depth.sh zoom_hot_obj_dark_move   # another sequence (folder name under $T2D_DATA)
#   ./run_depth.sh aggresive 5              # save every 5th frame
#   ./run_depth.sh no_zoom_dark2 20 --checkpoint checkpoints/ft_geo_c/ema_step1000.pt   # extra predict_dataset.py args
#   ./run_depth.sh --list                   # all sequences in the dataset
#   ./run_depth.sh --img room1 --max 4      # only redo the colour images of an earlier run
#
# Output: ~/t2d_out/depth_demo/<sequence>/ (panels/, depth_pred/, depth_img/, refined*/, metrics.csv)
#         and ~/t2d_out/depth_demo/overview_<sequence>.jpg
# Environment overrides: T2D_DATA (dataset train folder), T2D_VENV, T2D_OUT.
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${T2D_DATA:-$HOME/datasets/thermal-to-depth/dataset/train}"
VENV="${T2D_VENV:-$HOME/t2d_venv}"
OUT="${T2D_OUT:-$HOME/t2d_out/depth_demo}"

if [[ "${1:-}" == "--list" ]]; then
    for d in "$DATA"/*/; do [[ -d "$d/Thermal" ]] && echo "$(basename "$d")  ($(ls "$d/Thermal" | wc -l) frames)"; done
    exit 0
fi

# ./run_depth.sh --img <sequence> [extra npy_to_img.py args]: only turn existing depth_pred/*.npy into images
if [[ "${1:-}" == "--img" ]]; then
    SEQ="${2:?usage: ./run_depth.sh --img <sequence> [--max 4 ...]}"
    shift 2
    [[ -d "$OUT/$SEQ/depth_pred" ]] || { echo "no predictions in $OUT/$SEQ/depth_pred (run ./run_depth.sh $SEQ first)" >&2; exit 1; }
    "$VENV/bin/python" "$REPO/npy_to_img.py" "$OUT/$SEQ/depth_pred" "$@"
    exit 0
fi

SEQ="${1:-no_zoom_dark2}"
STRIDE="${2:-20}"
shift $(( $# > 2 ? 2 : $# ))

[[ -d "$DATA/$SEQ/Thermal" ]] || { echo "sequence not found: $DATA/$SEQ (try ./run_depth.sh --list)" >&2; exit 1; }
[[ -x "$VENV/bin/python" ]] || { echo "Python venv not found: $VENV" >&2; exit 1; }

cd "$REPO"
"$VENV/bin/python" predict_dataset.py --root "$DATA" --sequences "$SEQ" --stride "$STRIDE" \
    --save_refined --output "$OUT" "$@"
"$VENV/bin/python" npy_to_img.py "$OUT/$SEQ/depth_pred"

echo
echo "Overview    : $OUT/overview_$SEQ.jpg"
echo "Panels      : $OUT/$SEQ/panels/"
echo "Depth image : $OUT/$SEQ/depth_img/color/"
