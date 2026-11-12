#!/usr/bin/env bash
set -euo pipefail

# ================= Default values (can be overridden by env vars or positional args) =================
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/vivid_dataset/train"
ROOT_DEFAULT=~/thermaldepth_ws/src/dataset/train        # Default dataset root
TEST_LIST_DEFAULT="${ROOT_DEFAULT}/test.txt"           # Default test split file
MODEL_PATH_DEFAULT="./checkpoints/eff_liq_rat_64/best_model_ema.pt"  # Default model checkpoint
ENCODER_DEFAULT="efficientnet_b0"                      # Default encoder backbone
PRENORM_DEFAULT=1          # 1 -> add --prenorm flag, 0 -> disabled
SEQ_LEN_DEFAULT=5          # Temporal sequence length
STRIDE_DEFAULT=3           # Frame stride inside sequence
H_DEFAULT=256              # Image height
W_DEFAULT=320              # Image width
BATCH_DEFAULT=1            # Batch size for evaluation
WORKERS_DEFAULT=4          # Number of DataLoader workers
SAVE_DIR_DEFAULT="./results/rat_liq_64"                # Where to save prediction results
FULL_SEQ_DEFAULT=0         # 1 -> --full_seq (dataset returns full sequences)
DECODE_ALL_DEFAULT=0       # 1 -> --decode_all (only meaningful if FULL_SEQ=1)

# Liquid configuration
LIQUID_HIDDEN_DEFAULT=64   # Hidden neuron count for Liquid layer

# ================= Positional overrides (from CLI args or env vars) =================
ROOT="${1:-${ROOT:-$ROOT_DEFAULT}}"
TEST_LIST="${2:-${TEST_LIST:-$TEST_LIST_DEFAULT}}"
MODEL_PATH="${3:-${MODEL_PATH:-$MODEL_PATH_DEFAULT}}"
ENCODER="${4:-${ENCODER:-$ENCODER_DEFAULT}}"
PRENORM="${5:-${PRENORM:-$PRENORM_DEFAULT}}"

# ================= Environment variable overrides =================
SEQ_LEN="${SEQ_LEN:-$SEQ_LEN_DEFAULT}"
STRIDE="${STRIDE:-$STRIDE_DEFAULT}"
H="${H:-$H_DEFAULT}"
W="${W:-$W_DEFAULT}"
BATCH="${BATCH:-$BATCH_DEFAULT}"
WORKERS="${WORKERS:-$WORKERS_DEFAULT}"
SAVE_DIR="${SAVE_DIR:-$SAVE_DIR_DEFAULT}"
FULL_SEQ="${FULL_SEQ:-$FULL_SEQ_DEFAULT}"
DECODE_ALL="${DECODE_ALL:-$DECODE_ALL_DEFAULT}"
LIQUID_HIDDEN="${LIQUID_HIDDEN:-$LIQUID_HIDDEN_DEFAULT}"

# ================= Print configuration =================
echo "[test.sh] ROOT:       $ROOT"
echo "[test.sh] TEST_LIST:  $TEST_LIST"
echo "[test.sh] MODEL:      $MODEL_PATH"
echo "[test.sh] ENCODER:    $ENCODER"
echo "[test.sh] PRENORM:    $PRENORM"
echo "[test.sh] SEQ_LEN:    $SEQ_LEN (stride=$STRIDE)"
echo "[test.sh] SIZE:       ${H}x${W}"
echo "[test.sh] BATCH:      $BATCH  WORKERS: $WORKERS"
echo "[test.sh] SAVE_DIR:   $SAVE_DIR"
echo "[test.sh] FULL_SEQ:   $FULL_SEQ   DECODE_ALL(req): $DECODE_ALL"
echo "[test.sh] LIQUID_HIDDEN: $LIQUID_HIDDEN"

# ================= Sanity checks =================
[[ -d "$ROOT" ]] || { echo "ERR: ROOT not found: $ROOT"; exit 1; }
[[ -f "$TEST_LIST" ]] || { echo "ERR: TEST_LIST not found: $TEST_LIST"; exit 1; }
[[ -f "$MODEL_PATH" ]] || { echo "ERR: MODEL_PATH not found: $MODEL_PATH"; exit 1; }
mkdir -p "$SAVE_DIR"

# ================= Argument list for test.py =================
ARGS=(
  --root "$ROOT"
  --test_list "$TEST_LIST"
  --model_path "$MODEL_PATH"
  --encoder "$ENCODER"
  --seq_len "$SEQ_LEN"
  --stride "$STRIDE"
  --H "$H"
  --W "$W"
  --batch_size "$BATCH"
  --workers "$WORKERS"
  --save_predictions "$SAVE_DIR"
  --liquid_hidden "$LIQUID_HIDDEN"
)

# Optional flags
(( PRENORM ))  && ARGS+=( --prenorm )
(( FULL_SEQ )) && ARGS+=( --full_seq )

# --decode_all only makes sense when FULL_SEQ=1 (used for visualization, not metrics)
if (( DECODE_ALL )) && (( FULL_SEQ )); then
  ARGS+=( --decode_all )
fi

# ================= Launch test.py =================
python3 test.py "${ARGS[@]}"

