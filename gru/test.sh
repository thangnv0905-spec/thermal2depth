#!/usr/bin/env bash
set -euo pipefail

# ================= Defaults (env veya arg ile override edilebilir) =================
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/vivid_dataset/train"
ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/dataset/train"
TEST_LIST_DEFAULT="${ROOT_DEFAULT}/test.txt"
MODEL_PATH_DEFAULT="./checkpoints/eff_rat_norm/best_model_ema.pt"
ENCODER_DEFAULT="efficientnet_b0"
#ENCODER_DEFAULT="dronet_v3"
#ENCODER_DEFAULT="mobilenetv3_small_100"
PRENORM_DEFAULT=1          # 1 -> --prenorm, 0 -> kapalı
SEQ_LEN_DEFAULT=5
STRIDE_DEFAULT=1
H_DEFAULT=256
W_DEFAULT=320
BATCH_DEFAULT=1
WORKERS_DEFAULT=4
SAVE_DIR_DEFAULT="./results/eff_rat_norm"
FULL_SEQ_DEFAULT=1         # 1 -> --full_seq
DECODE_ALL_DEFAULT=1       # 1 -> --decode_all (anlamlı olması için FULL_SEQ=1)

# ================= Positional overrides =================
ROOT="${1:-${ROOT:-$ROOT_DEFAULT}}"
TEST_LIST="${2:-${TEST_LIST:-$TEST_LIST_DEFAULT}}"
MODEL_PATH="${3:-${MODEL_PATH:-$MODEL_PATH_DEFAULT}}"
ENCODER="${4:-${ENCODER:-$ENCODER_DEFAULT}}"
PRENORM="${5:-${PRENORM:-$PRENORM_DEFAULT}}"

# ================= Env overrides =================
SEQ_LEN="${SEQ_LEN:-$SEQ_LEN_DEFAULT}"
STRIDE="${STRIDE:-$STRIDE_DEFAULT}"
H="${H:-$H_DEFAULT}"
W="${W:-$W_DEFAULT}"
BATCH="${BATCH:-$BATCH_DEFAULT}"
WORKERS="${WORKERS:-$WORKERS_DEFAULT}"
SAVE_DIR="${SAVE_DIR:-$SAVE_DIR_DEFAULT}"
FULL_SEQ="${FULL_SEQ:-$FULL_SEQ_DEFAULT}"
DECODE_ALL="${DECODE_ALL:-$DECODE_ALL_DEFAULT}"

echo "[test.sh] ROOT:       $ROOT"
echo "[test.sh] TEST_LIST:  $TEST_LIST"
echo "[test.sh] MODEL:      $MODEL_PATH"
echo "[test.sh] ENCODER:    $ENCODER"
echo "[test.sh] PRENORM:    $PRENORM"
echo "[test.sh] SEQ_LEN:    $SEQ_LEN (stride=$STRIDE)"
echo "[test.sh] SIZE:       ${H}x${W}"
echo "[test.sh] BATCH:      $BATCH  WORKERS: $WORKERS"
echo "[test.sh] SAVE_DIR:   $SAVE_DIR"
echo "[test.sh] FULL_SEQ:   $FULL_SEQ   DECODE_ALL: $DECODE_ALL"

[[ -d "$ROOT" ]] || { echo "ERR: ROOT not found: $ROOT"; exit 1; }
[[ -f "$TEST_LIST" ]] || { echo "ERR: TEST_LIST not found: $TEST_LIST"; exit 1; }
[[ -f "$MODEL_PATH" ]] || { echo "ERR: MODEL_PATH not found: $MODEL_PATH"; exit 1; }
mkdir -p "$SAVE_DIR"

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
)

# Opsiyonel bayraklar
(( PRENORM ))   && ARGS+=( --prenorm )
(( FULL_SEQ ))  && ARGS+=( --full_seq )
(( DECODE_ALL )) && ARGS+=( --decode_all )

python3 test.py "${ARGS[@]}"

