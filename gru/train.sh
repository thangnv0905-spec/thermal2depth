#!/usr/bin/env bash
set -euo pipefail

# ==========================================================
# Training launcher script for EfficientNet-based models
# - Defines default dataset paths, hyperparameters, and options
# - Can be overridden via positional arguments or environment vars
# - Assembles command-line arguments and calls train.py
# ==========================================================

# -------------------------
# Default dataset locations
# -------------------------
ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/vivid_dataset/train"
# Alternative dataset roots (comment/uncomment as needed)
# ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/dataset/train"
# ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/MS2-MultiSpectralStereoDataset/MS2dataset/train"
TRAIN_LIST_DEFAULT="${ROOT_DEFAULT}/train.txt"
VAL_LIST_DEFAULT="${ROOT_DEFAULT}/valid.txt"

# -------------------------
# Positional argument overrides
# -------------------------
ROOT="${1:-$ROOT_DEFAULT}"          # dataset root
TRAIN_LIST="${2:-$TRAIN_LIST_DEFAULT}"  # training list file
VAL_LIST="${3:-$VAL_LIST_DEFAULT}"      # validation list file
NAME="${4:-eff_vivid}"                  # run/experiment name
ENCODER="${5:-efficientnet_b0}"         # encoder backbone
# Alternative example:
# ENCODER="${5:-mobilenetv3_small_100}"

# -------------------------
# Print resolved configuration
# -------------------------
echo "[eff_train.sh] ROOT:       $ROOT"
echo "[eff_train.sh] TRAIN_LIST: $TRAIN_LIST"
echo "[eff_train.sh] VAL_LIST:   $VAL_LIST"
echo "[eff_train.sh] RUN NAME:   $NAME"
echo "[eff_train.sh] ENCODER:    $ENCODER"

# Sanity checks
[[ -d "$ROOT" ]] || { echo "ERR: ROOT not found: $ROOT"; exit 1; }
[[ -f "$TRAIN_LIST" ]] || { echo "ERR: TRAIN_LIST not found: $TRAIN_LIST"; exit 1; }
[[ -f "$VAL_LIST" ]] || { echo "ERR: VAL_LIST not found: $VAL_LIST"; exit 1; }

# -------------------------
# Training hyperparameters (env-overridable)
# -------------------------
EPOCHS=${EPOCHS:-400}        # total epochs
BATCH=${BATCH:-8}            # batch size
WORKERS=${WORKERS:-24}       # dataloader workers
LR=${LR:-2e-4}               # initial learning rate
LR_MIN=${LR_MIN:-1e-6}       # minimum learning rate for cosine scheduler
WARM_T0=${WARM_T0:-10}       # cosine scheduler first cycle length
WARM_TMULT=${WARM_TMULT:-2}  # cycle length multiplier

# -------------------------
# Sequence & I/O settings
# -------------------------
SEQ_LEN=${SEQ_LEN:-5}        # sequence length
STRIDE=${STRIDE:-1}          # frame stride
H=${H:-256}                  # input height
W=${W:-320}                  # input width
CLAHE=${CLAHE:-0}            # enable CLAHE preprocessing if 1
PSTRETCH=${PSTRETCH:-0}      # enable percentile stretch if 1
FULL_SEQ=${FULL_SEQ:-1}      # return full sequence (for temporal loss)

# -------------------------
# Loss weights & temporal settings
# -------------------------
W_CORE=${W_CORE:-1.0}        # core depth loss (Silog/L1)
W_SSIM=${W_SSIM:-0.25}       # SSIM weight
W_SMOOTH=${W_SMOOTH:-0.15}   # edge-aware smoothness weight
W_BERHU=${W_BERHU:-0}        # BerHu weight
W_ORD=${W_ORD:-0.1}          # ordinal ranking loss weight
NO_SILOG=${NO_SILOG:-1}      # 1 -> replace Silog with L1
T_LAMBDA=${T_LAMBDA:-0.1}    # temporal consistency weight
T_MODE=${T_MODE:-l1}         # temporal loss mode: l1 or si

# -------------------------
# Build argument list
# -------------------------
ARGS=(
  --root "$ROOT"
  --train_list "$TRAIN_LIST"
  --val_list "$VAL_LIST"
  --name "$NAME"
  --epochs $EPOCHS
  --batch_size $BATCH
  --workers $WORKERS
  --encoder "$ENCODER"
  --lr $LR
  --lr_min $LR_MIN
  --warm_t0 $WARM_T0
  --warm_tmult $WARM_TMULT
  --seq_len $SEQ_LEN
  --stride $STRIDE
  --H $H
  --W $W
  --w_core $W_CORE
  --w_ssim $W_SSIM
  --w_smooth $W_SMOOTH
  --w_berhu $W_BERHU
  --w_ordinal $W_ORD
  --temporal_lambda $T_LAMBDA
  --t_mode $T_MODE
)

# Optional flags
[[ "$CLAHE" == "1" ]] && ARGS+=(--clahe)
[[ "$PSTRETCH" == "1" ]] && ARGS+=(--pstretch)
[[ "$NO_SILOG" == "1" ]] && ARGS+=(--no_silog)
[[ "$FULL_SEQ" == "1" ]] && ARGS+=(--full_seq)

# -------------------------
# Final command
# -------------------------
echo "[eff_train.sh] launching:"
echo "python3 train.py ${ARGS[*]}"
python3 train.py "${ARGS[@]}"

