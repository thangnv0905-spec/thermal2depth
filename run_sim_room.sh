#!/usr/bin/env bash
# Simulated dark room + virtual thermal camera -> network -> trajectory (green = ground truth, red = network).
#
#   ./run_sim_room.sh circle               # RViz2 demo (records the sequence first if it does not exist yet)
#   ./run_sim_room.sh circle base          # the original network instead of the one fine-tuned on simulated rooms
#   ./run_sim_room.sh circle sim rate:=8.0 # extra ros2 launch arguments
#   ./run_sim_room.sh 02_toi_vong_tron_a base        # a sequence of the ten-room dataset (sim_room/rooms/*.yaml)
#   ./run_sim_room.sh --rooms              # all rooms, camera standing still: File > Open Config, click a room
#   ./run_sim_room.sh --rooms 02_toi_vong_tron --move  # the robot drives along path _a (needs --record 02_toi_vong_tron first)
#   ./run_sim_room.sh --view 02_toi_vong_tron        # only look at the 3D room (no recording, no network)
#   ./run_sim_room.sh --preview 02_toi_vong_tron     # 6 views + map of a room, nothing recorded
#   ./run_sim_room.sh --record 02_toi_vong_tron      # record both trajectories of a room
#   ./run_sim_room.sh --preview circle     # 6 camera views of the room in a few seconds
#   ./run_sim_room.sh --record circle      # record again (after editing sim_room/room.yaml)
#   ./run_sim_room.sh --eval circle line   # numbers + figure, no RViz2
#   ./run_sim_room.sh --list               # trajectories defined in sim_room/room.yaml
set -eo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${SIM_DATA:-$HOME/datasets/sim_room}"
SETD="${SIM_SET:-$HOME/datasets/sim_dataset}"             # the ten rooms of sim_room/rooms/
VENV="${T2D_VENV:-$HOME/t2d_venv}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
PY="$VENV/bin/python"

if [[ "${1:-}" == --preview || "${1:-}" == --record ]] && [[ -f "$REPO/sim_room/rooms/${2:-}.yaml" ]]; then
    "$PY" "$REPO/sim_room/record.py" --room "$2" --root "$SETD" $([[ "$1" == --preview ]] && echo --preview)
    if [[ "$1" == --preview ]]; then for f in "$SETD/preview_$2"_*; do xdg-open "$f" >/dev/null 2>&1 || true; done; fi
    exit 0
fi
case "${1:-}" in
    --list)   ls "$SETD" 2>/dev/null | grep -E '^[0-9]{2}_.*_[a-z]$' || true; "$PY" -c "import yaml;[print(f'{k:10s}', v) for k,v in yaml.safe_load(open('$REPO/sim_room/room.yaml'))['trajectories'].items()]"; exit 0 ;;
    --preview) "$PY" "$REPO/sim_room/record.py" --traj "${2:?trajectory name}" --root "$DATA" --preview
              xdg-open "$DATA/preview_$2.jpg" >/dev/null 2>&1 || true; exit 0 ;;
    --record) "$PY" "$REPO/sim_room/record.py" --traj "${2:?trajectory name or all}" --root "$DATA"; exit 0 ;;
    --eval)   shift; [[ -d "$SETD/${1:-}" ]] && DATA="$SETD"; exec "$PY" "$REPO/sim_room/evaluate.py" "$@" --root "$DATA" ;;
esac

if [[ "${1:-}" == --rooms ]]; then
    unset GTK_PATH GTK_EXE_PREFIX GTK_IM_MODULE_FILE GIO_MODULE_DIR GDK_PIXBUF_MODULEDIR GDK_PIXBUF_MODULE_FILE \
          GSETTINGS_SCHEMA_DIR LOCPATH SNAP SNAP_LIBRARY_PATH
    source "$ROS_SETUP"; source "$VENV/bin/activate"
    export CUDA_VISIBLE_DEVICES= ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-78}"
    python "$REPO/sim_room/rooms_server.py" --make_menu
    trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
    python "$REPO/sim_room/rooms_server.py" ${3:-} &
    first="$REPO/sim_room/rviz_rooms/${2:-01_sang_di_thang}.rviz"
    echo "In RViz2: File > Open Config (Ctrl+O), click a room. If it asks to save changes: Discard."
    rviz2 -d "$first" >/dev/null 2>&1 || true
    exit 0
fi
if [[ "${1:-}" == --view ]]; then
    [[ -f "$REPO/sim_room/rooms/${2:-}.yaml" ]] || { echo "rooms:"; ls "$REPO/sim_room/rooms" | sed 's/.yaml//'; exit 1; }
    unset GTK_PATH GTK_EXE_PREFIX GTK_IM_MODULE_FILE GIO_MODULE_DIR GDK_PIXBUF_MODULEDIR GDK_PIXBUF_MODULE_FILE \
          GSETTINGS_SCHEMA_DIR LOCPATH SNAP SNAP_LIBRARY_PATH
    source "$ROS_SETUP"; source "$VENV/bin/activate"
    export CUDA_VISIBLE_DEVICES=                          # nothing to compute: leave the GPU alone
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"           # do not mix with a running demo
    trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
    python "$REPO/sim_room/room_viewer.py" --room "$2" &
    echo "left mouse: rotate, middle: move, wheel: zoom. Close the window to quit."
    rviz2 -d "$REPO/sim_room/room_only.rviz" >/dev/null 2>&1 || true
    exit 0
fi

SEQ="${1:-circle}"
NET="${2:-sim}"
shift $(( $# > 2 ? 2 : $# ))
case "$NET" in
    sim)  CKPT="$REPO/checkpoints/ft_sim/best.pt" ;;
    base) CKPT="$REPO/checkpoints/eff_liq_rat_64/best_model_ema.pt" ;;
    *.pt) CKPT="$(realpath "$NET")" ;;
    *)    echo "network must be 'sim', 'base' or a .pt path, got '$NET'" >&2; exit 1 ;;
esac
[[ -f "$CKPT" ]] || { echo "checkpoint not found: $CKPT" >&2; exit 1; }
if [[ -f "$SETD/$SEQ/poses_T.txt" ]]; then DATA="$SETD"
elif [[ -f "$REPO/sim_room/rooms/${SEQ%_*}.yaml" ]]; then echo "$SEQ is not recorded yet: ./run_sim_room.sh --record ${SEQ%_*}" >&2; exit 1; fi
[[ -f "$DATA/$SEQ/poses_T.txt" ]] || "$PY" "$REPO/sim_room/record.py" --traj "$SEQ" --root "$DATA"

# snap VS Code terminals leak library paths that crash RViz2
unset GTK_PATH GTK_EXE_PREFIX GTK_IM_MODULE_FILE GIO_MODULE_DIR GDK_PIXBUF_MODULEDIR GDK_PIXBUF_MODULE_FILE \
      GSETTINGS_SCHEMA_DIR LOCPATH SNAP SNAP_LIBRARY_PATH
source "$ROS_SETUP"
source "$VENV/bin/activate"
source "$REPO/ros2_ws/install/setup.bash"
export T2D_REPO="$REPO"

echo "room sequence $SEQ | network $CKPT"
echo "RViz: green = ground truth, red = network. Ctrl+C to stop."
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
python "$REPO/sim_room/room_viewer.py" "$DATA/$SEQ" &
[[ -n "${NO_RVIZ:-}" ]] || rviz2 -d "$REPO/sim_room/sim_room.rviz" &
ros2 launch thermal_depth_sim sim.launch.py sequence_dir:="$DATA/$SEQ" checkpoint:="$CKPT" \
    odom:=true loop:=false rate:=5.0 rviz:=false "$@"
echo "Sequence finished; RViz2 stays open. Ctrl+C to quit."
wait
