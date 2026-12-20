#!/usr/bin/env bash
# One-command RViz2 demo of the thermal -> depth simulation with visual odometry.
#
#   ./run_demo.sh                              # no_zoom_dark2, base network, odometry on
#   ./run_demo.sh zoom_walking_far             # another sequence (folder name under $T2D_DATA)
#   ./run_demo.sh zoom_hot_obj_dark_rot ft     # fine-tuned C-1000 checkpoint instead of the base one
#   ./run_demo.sh zoom_walking_far base end:=1500 rate:=8.0   # extra ros2 launch arguments
#   ./run_demo.sh --list                       # sequences that have VICON poses
#
# Environment overrides: T2D_DATA (dataset train folder), ROS_SETUP (ROS 2 setup.bash), T2D_VENV.
set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${T2D_DATA:-$HOME/datasets/thermal-to-depth/dataset/train}"
VENV="${T2D_VENV:-$HOME/t2d_venv}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"

if [[ "${1:-}" == "--list" ]]; then
    for d in "$DATA"/*/; do [[ -f "$d/poses_T.txt" ]] && echo "$(basename "$d")  ($(ls "$d/Thermal" | wc -l) frames)"; done
    exit 0
fi

SEQ="${1:-no_zoom_dark2}"
NET="${2:-base}"
shift $(( $# > 2 ? 2 : $# ))

case "$NET" in
    base) CKPT="checkpoints/eff_liq_rat_64/best_model_ema.pt" ;;
    ft)   CKPT="checkpoints/ft_geo_c/ema_step1000.pt" ;;
    *.pt) CKPT="$NET" ;;
    *)    echo "network must be 'base', 'ft' or a .pt path, got '$NET'" >&2; exit 1 ;;
esac

[[ -d "$DATA/$SEQ/Thermal" ]] || { echo "sequence not found: $DATA/$SEQ (try ./run_demo.sh --list)" >&2; exit 1; }
[[ -f "$REPO/$CKPT" || -f "$CKPT" ]] || { echo "checkpoint not found: $CKPT" >&2; exit 1; }
[[ -f "$ROS_SETUP" ]] || { echo "ROS 2 not found: $ROS_SETUP" >&2; exit 1; }
[[ -f "$VENV/bin/activate" ]] || { echo "Python venv not found: $VENV" >&2; exit 1; }
[[ -f "$REPO/ros2_ws/install/setup.bash" ]] || {
    echo "package not built: cd $REPO/ros2_ws && source $ROS_SETUP && source $VENV/bin/activate && colcon build" >&2; exit 1; }

# Terminals of the snap VS Code leak snap library paths that make RViz2 crash (symbol lookup error).
unset GTK_PATH GTK_EXE_PREFIX GTK_IM_MODULE_FILE GIO_MODULE_DIR GDK_PIXBUF_MODULEDIR GDK_PIXBUF_MODULE_FILE \
      GSETTINGS_SCHEMA_DIR LOCPATH SNAP SNAP_LIBRARY_PATH

# setup scripts read unset variables, so no `set -u`
source "$ROS_SETUP"
source "$VENV/bin/activate"
source "$REPO/ros2_ws/install/setup.bash"
export T2D_REPO="$REPO"

REANCHOR=true
[[ "$SEQ" == "no_zoom_dark2" ]] && REANCHOR=false   # one continuous segment: show pure odometry

echo "sequence $SEQ | checkpoint $CKPT | odometry on (re-anchor $REANCHOR)"
echo "RViz: green = VICON, red = odometry, yellow dots = recording gaps. Ctrl+C to stop."
exec ros2 launch thermal_depth_sim sim.launch.py \
    sequence_dir:="$DATA/$SEQ" checkpoint:="$CKPT" \
    odom:=true odom_reanchor:="$REANCHOR" loop:=false rate:=5.0 "$@"
