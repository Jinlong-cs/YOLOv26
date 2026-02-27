#!/usr/bin/env bash
set -euo pipefail

DATASET_YAML="${1:-data/datasets_ultra/unified_4class_v2/dataset.yaml}"
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/train_smoke_v2.log"
REPORT_FILE="${LOG_DIR}/train_smoke_v2_report.md"
PROJECT="wheelchair_stairs_seg"
RUN_NAME="smoke_unified4class_v2_$(date +%Y%m%d_%H%M%S)"
MODEL="yolo26n-seg.pt"
IMGSZ=640
EPOCHS=1
DEVICE="${DEVICE:-0}"
BATCH=8

mkdir -p "${LOG_DIR}"

if [[ ! -f "${DATASET_YAML}" ]]; then
  echo "[ERROR] dataset yaml not found: ${DATASET_YAML}"
  exit 2
fi

if ! command -v yolo >/dev/null 2>&1; then
  echo "[ERROR] 'yolo' CLI not found. Run: bash scripts/bootstrap_env.sh"
  exit 2
fi

enable_wandb=0
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  enable_wandb=1
elif [[ -f "${HOME}/.netrc" ]] && grep -q "api.wandb.ai" "${HOME}/.netrc"; then
  enable_wandb=1
fi

if [[ "${enable_wandb}" -eq 1 ]]; then
  export WANDB_MODE=online
  echo "[INFO] W&B configured: online logging enabled"
else
  export WANDB_MODE=disabled
  echo "[INFO] W&B not configured. Running with WANDB_MODE=disabled."
  echo "[INFO] To enable W&B: export WANDB_API_KEY=<key> && wandb login"
fi

TRAIN_IMAGES_DIR="data/datasets_ultra/unified_4class_v2/images/train"
VAL_IMAGES_DIR="data/datasets_ultra/unified_4class_v2/images/val"
VAL_LABELS_DIR="data/datasets_ultra/unified_4class_v2/labels/val"
TRAIN_COUNT=$(find "${TRAIN_IMAGES_DIR}" -maxdepth 1 -type f | wc -l || true)
VAL_COUNT=$(find "${VAL_IMAGES_DIR}" -maxdepth 1 -type f | wc -l || true)

VAL_STAIRS_COUNT=$(python3 - << 'PY'
from pathlib import Path
p = Path("data/datasets_ultra/unified_4class_v2/labels/val")
count = 0
if p.exists():
    for f in p.glob("*.txt"):
        lines = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        has_stairs = any(int(float(line.split()[0])) == 1 for line in lines if line.split())
        if has_stairs:
            count += 1
print(count)
PY
)

run_train() {
  local batch_size="$1"
  echo "[INFO] Running smoke train with batch=${batch_size}" | tee "${LOG_FILE}"
  set +e
  yolo task=segment mode=train \
    model="${MODEL}" \
    data="${DATASET_YAML}" \
    imgsz="${IMGSZ}" \
    epochs="${EPOCHS}" \
    batch="${batch_size}" \
    device="${DEVICE}" \
    project="${PROJECT}" \
    name="${RUN_NAME}" \
    workers=4 \
    verbose=True 2>&1 | tee -a "${LOG_FILE}"
  local rc=${PIPESTATUS[0]}
  set -e
  return "${rc}"
}

if ! run_train "${BATCH}"; then
  echo "[WARN] smoke train failed with batch=${BATCH}, retrying with batch=4" | tee -a "${LOG_FILE}"
  BATCH=4
  if ! run_train "${BATCH}"; then
    echo "[ERROR] smoke train failed after retry. See ${LOG_FILE}" | tee -a "${LOG_FILE}"
    exit 1
  fi
fi

RUN_DIR="runs/segment/${PROJECT}/${RUN_NAME}"
if [[ ! -d "${RUN_DIR}" ]]; then
  # Some ultralytics versions may place run directly under runs/segment/<name>
  ALT_DIR="runs/segment/${RUN_NAME}"
  if [[ -d "${ALT_DIR}" ]]; then
    RUN_DIR="${ALT_DIR}"
  fi
fi

cat > "${REPORT_FILE}" <<EOF
# Smoke Training Report (unified_4class_v2)

- dataset_yaml: \`${DATASET_YAML}\`
- model: \`${MODEL}\`
- command: \`yolo task=segment mode=train model=${MODEL} data=${DATASET_YAML} imgsz=${IMGSZ} epochs=${EPOCHS} batch=${BATCH} device=${DEVICE} project=${PROJECT} name=${RUN_NAME}\`
- train_images: \`${TRAIN_COUNT}\`
- val_images: \`${VAL_COUNT}\`
- val_stairs_images: \`${VAL_STAIRS_COUNT}\`
- wandb_mode: \`${WANDB_MODE}\`
- run_dir: \`${RUN_DIR}\`
- train_log: \`${LOG_FILE}\`
EOF

echo "[INFO] Smoke training completed."
echo "[INFO] Report: ${REPORT_FILE}"
echo "[INFO] Run dir: ${RUN_DIR}"
