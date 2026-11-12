#!/usr/bin/env bash
set -euo pipefail

# =========================
# Defaults (override with args or env)
# =========================
# Dataset root directory (can be overridden by positional arg 1)
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/vivid_dataset/train"
ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/dataset/train"
#ROOT_DEFAULT="${HOME}/thermaldepth_ws/src/MS2-MultiSpectralStereoDataset/MS2dataset/train"

# File paths for training/validation splits
TRAIN_LIST_DEFAULT="${ROOT_DEFAULT}/train.txt"
VAL_LIST_DEFAULT="${ROOT_DEFAULT}/valid.txt"

# Positional overrides (1–5)
ROOT="${1:-$ROOT_DEFAULT}"       # Dataset root path
TRAIN_LIST="${2:-$TRAIN_LIST_DEFAULT}"   # Path to training file list
VAL_LIST="${3:-$VAL_LIST_DEFAULT}"       # Path to validation file list
NAME="${4:-eff_liq_rat_64}"      # Run/experiment name
ENCODER="${5:-efficientnet_b0}"  # Encoder backbone (EfficientNet, MobileNet, etc.)
#ENCODER="${5:-mobilenetv3_small_100}"

# Hidden dimension size for Liquid NN (default = 64)
LIQUID_HIDDEN=${LIQUID_HIDDEN:-64}

echo "[eff_train.sh] ROOT:       $ROOT"
echo "[eff_train.sh] TRAIN_LIST: $TRAIN_LIST"
echo "[eff_train.sh] VAL_LIST:   $VAL_LIST"
echo "[eff_train.sh] RUN NAME:   $NAME"
echo "[eff_train.sh] ENCODER:    $ENCODER"

# Basic file existence checks
[[ -d "$ROOT" ]] || { echo "ERR: ROOT not found: $ROOT"; exit 1; }
[[ -f "$TRAIN_LIST" ]] || { echo "ERR: TRAIN_LIST not found: $TRAIN_LIST"; exit 1; }
[[ -f "$VAL_LIST" ]] || { echo "ERR: VAL_LIST not found: $VAL_LIST"; exit 1; }

# =========================
# Training hyperparams (env-overridable)
# =========================
EPOCHS=${EPOCHS:-400}        # Total number of training epochs
BATCH=${BATCH:-8}            # Batch size
WORKERS=${WORKERS:-24}       # Number of data loader workers
LR=${LR:-2e-4}               # Initial learning rate
LR_MIN=${LR_MIN:-1e-6}       # Minimum learning rate (for cosine scheduler)
WARM_T0=${WARM_T0:-10}       # Cosine scheduler: first cycle length
WARM_TMULT=${WARM_TMULT:-2}  # Cosine scheduler: cycle length multiplier

# =========================
# Sequence & I/O settings
# =========================
SEQ_LEN=${SEQ_LEN:-5}        # Sequence length (temporal input size)
STRIDE=${STRIDE:-1}          # Frame stride inside sequence
H=${H:-256}                  # Image height (resize/crop)
W=${W:-320}                  # Image width (resize/crop)
CLAHE=${CLAHE:-0}            # Enable CLAHE preprocessing (1 = yes)
PSTRETCH=${PSTRETCH:-0}      # Enable power-law intensity stretch (1 = yes)
FULL_SEQ=${FULL_SEQ:-1}      # Return full sequence for temporal loss (1 = yes)

# =========================
# Loss weights & temporal
# =========================
W_CORE=${W_CORE:-1.0}        # Weight: core L1/SiLog loss
W_SSIM=${W_SSIM:-0.25}       # Weight: SSIM loss
W_SMOOTH=${W_SMOOTH:-0.15}   # Weight: edge-aware smoothness loss
W_BERHU=${W_BERHU:-0.0}      # Weight: BerHu loss (0 = disabled)
W_ORD=${W_ORD:-0.1}          # Weight: ordinal ranking loss
NO_SILOG=${NO_SILOG:-1}      # Disable SiLog loss (1 = use L1 core instead)
T_LAMBDA=${T_LAMBDA:-0.1}    # Temporal loss weight
T_MODE=${T_MODE:-l1}         # Temporal loss type: l1 or si

# =========================
# Build args
# =========================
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
  --liquid_hidden $LIQUID_HIDDEN
)

# Append preprocessing/temporal flags if enabled
[[ "$CLAHE" == "1" ]] && ARGS+=(--clahe)
[[ "$PSTRETCH" == "1" ]] && ARGS+=(--pstretch)
[[ "$NO_SILOG" == "1" ]] && ARGS+=(--no_silog)
[[ "$FULL_SEQ" == "1" ]] && ARGS+=(--full_seq)

# Final command printout
echo "[eff_train.sh] launching:"
echo "python3 train.py ${ARGS[*]}"
python3 train.py "${ARGS[@]}"

