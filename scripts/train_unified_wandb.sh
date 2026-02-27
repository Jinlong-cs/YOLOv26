#!/usr/bin/env bash
set -u
set -o pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

DATASET="data/datasets_ultra/unified_4class/dataset.yaml"
MODEL="yolo26n-seg.pt"
DEVICE="0"
SMOKE_EPOCHS=1
FULL_EPOCHS=20
BATCH=16
RUN_FULL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset)
      DATASET="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --smoke_epochs)
      SMOKE_EPOCHS="$2"
      shift 2
      ;;
    --full_epochs)
      FULL_EPOCHS="$2"
      shift 2
      ;;
    --batch)
      BATCH="$2"
      shift 2
      ;;
    --run_full)
      RUN_FULL=1
      shift
      ;;
    *)
      echo "[ERROR] Unknown argument: $1"
      echo "Usage: bash scripts/train_unified_wandb.sh [--dataset path] [--model yolo26n-seg.pt] [--device 0] [--smoke_epochs 1] [--full_epochs 20] [--batch 16] [--run_full]"
      exit 2
      ;;
  esac
done

if [[ ! -f "$DATASET" ]]; then
  echo "[ERROR] Dataset yaml not found: $DATASET"
  echo "        Run conversion first (tools/dataset_convert/*.py)."
  exit 2
fi

if ! command -v yolo >/dev/null 2>&1; then
  echo "[ERROR] yolo CLI not found. Install ultralytics first: pip install -U ultralytics"
  exit 2
fi

if ! python3 - <<'PY'
import importlib.util
raise SystemExit(0 if importlib.util.find_spec('wandb') else 1)
PY
then
  echo "[ERROR] wandb is not installed. Install with: pip install -U wandb"
  exit 2
fi

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  export WANDB_MODE=offline
  echo "[WARN] WANDB_API_KEY is not set. Running in offline mode (no cloud URL)."
else
  echo "[INFO] WANDB_API_KEY detected. W&B cloud logging should be enabled."
fi

mkdir -p logs
SMOKE_LOG="logs/train_unified_smoke.log"
FULL_LOG="logs/train_unified_full.log"

echo "[INFO] Starting smoke train (${SMOKE_EPOCHS} epoch)"
SMOKE_NAME="yolo26nseg_unified4class_smoke"
if ! yolo task=segment mode=train \
  model="$MODEL" \
  data="$DATASET" \
  imgsz=640 \
  epochs="$SMOKE_EPOCHS" \
  batch="$BATCH" \
  device="$DEVICE" \
  project=wheelchair_stairs_seg \
  name="$SMOKE_NAME" \
  workers=0 \
  exist_ok=True 2>&1 | tee "$SMOKE_LOG"; then
  echo "[ERROR] Smoke training failed. See $SMOKE_LOG"
  exit 1
fi

SMOKE_DIR="runs/segment/wheelchair_stairs_seg/${SMOKE_NAME}"
SMOKE_BEST="${SMOKE_DIR}/weights/best.pt"
SMOKE_LAST="${SMOKE_DIR}/weights/last.pt"

echo "[INFO] Smoke training complete"
echo "[INFO] Smoke run dir: ${SMOKE_DIR}"
if [[ -f "$SMOKE_BEST" ]]; then
  echo "[INFO] Smoke best weights: ${SMOKE_BEST}"
elif [[ -f "$SMOKE_LAST" ]]; then
  echo "[INFO] Smoke last weights: ${SMOKE_LAST}"
fi

SMOKE_WANDB_URL="$(grep -Eo 'https://wandb.ai/[^ ]+' "$SMOKE_LOG" | tail -n 1 || true)"
if [[ -n "$SMOKE_WANDB_URL" ]]; then
  echo "[INFO] Smoke W&B URL: $SMOKE_WANDB_URL"
else
  echo "[INFO] No W&B cloud URL found in smoke log (offline mode or no login)."
fi

if [[ "$RUN_FULL" -eq 1 ]]; then
  echo "[INFO] Starting full train (${FULL_EPOCHS} epochs)"
  FULL_NAME="yolo26nseg_unified4class"
  if ! yolo task=segment mode=train \
    model="$MODEL" \
    data="$DATASET" \
    imgsz=640 \
    epochs="$FULL_EPOCHS" \
    batch="$BATCH" \
    device="$DEVICE" \
    project=wheelchair_stairs_seg \
    name="$FULL_NAME" \
    workers=0 \
    exist_ok=True 2>&1 | tee "$FULL_LOG"; then
    echo "[ERROR] Full training failed. See $FULL_LOG"
    exit 1
  fi

  FULL_DIR="runs/segment/wheelchair_stairs_seg/${FULL_NAME}"
  FULL_BEST="${FULL_DIR}/weights/best.pt"
  FULL_LAST="${FULL_DIR}/weights/last.pt"
  echo "[INFO] Full run dir: ${FULL_DIR}"
  if [[ -f "$FULL_BEST" ]]; then
    echo "[INFO] Full best weights: ${FULL_BEST}"
  elif [[ -f "$FULL_LAST" ]]; then
    echo "[INFO] Full last weights: ${FULL_LAST}"
  fi

  FULL_WANDB_URL="$(grep -Eo 'https://wandb.ai/[^ ]+' "$FULL_LOG" | tail -n 1 || true)"
  if [[ -n "$FULL_WANDB_URL" ]]; then
    echo "[INFO] Full W&B URL: $FULL_WANDB_URL"
  else
    echo "[INFO] No W&B cloud URL found in full log (offline mode or no login)."
  fi
fi

exit 0
