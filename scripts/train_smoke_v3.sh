#!/usr/bin/env bash
set -euo pipefail

DATASET_YAML="${1:-data/datasets_ultra/unified_4class_v3/dataset.yaml}"
SPLIT_REPORT="data/datasets_ultra/unified_4class_v3/split_report.md"
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/train_smoke_v3.log"
REPORT_FILE="${LOG_DIR}/train_smoke_v3_report.md"
PROJECT="wheelchair_stairs_seg"
RUN_NAME="smoke_unified4class_v3"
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
  echo "[ERROR] 'yolo' CLI not found. Run bootstrap first."
  exit 2
fi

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
  echo "[WARN] train failed with batch=${BATCH}, retrying with batch=4" | tee -a "${LOG_FILE}"
  BATCH=4
  if ! run_train "${BATCH}"; then
    echo "[ERROR] smoke training failed after retry. See ${LOG_FILE}"
    exit 1
  fi
fi

RUN_DIR="runs/segment/${PROJECT}/${RUN_NAME}"
if [[ ! -d "${RUN_DIR}" ]]; then
  ALT_DIR="runs/segment/${RUN_NAME}"
  if [[ -d "${ALT_DIR}" ]]; then
    RUN_DIR="${ALT_DIR}"
  else
    # Some versions append suffix automatically.
    CANDIDATE=$(ls -dt runs/segment/${PROJECT}/${RUN_NAME}* 2>/dev/null | head -n 1 || true)
    if [[ -n "${CANDIDATE}" ]]; then
      RUN_DIR="${CANDIDATE}"
    fi
  fi
fi

SPLIT_SUMMARY=$(python3 - << 'PY'
from pathlib import Path
import re
p = Path("data/datasets_ultra/unified_4class_v3/split_report.md")
out = {
    "train_images": "NA",
    "val_images": "NA",
    "val_stairs_images_self": "NA",
}
if p.exists():
    t = p.read_text(encoding="utf-8")
    for k in out:
        m = re.search(rf"{k}: `([0-9]+)`", t)
        if m:
            out[k] = m.group(1)
print(out["train_images"], out["val_images"], out["val_stairs_images_self"])
PY
)

read -r TRAIN_IMAGES VAL_IMAGES VAL_STAIRS_SELF <<< "${SPLIT_SUMMARY}"

STAIRS_METRICS=$(python3 - << 'PY'
from pathlib import Path
log = Path("logs/train_smoke_v3.log")
box_r = "NA"
box_map50 = "NA"
mask_r = "NA"
mask_map50 = "NA"
if log.exists():
    lines = log.read_text(encoding="utf-8", errors="ignore").splitlines()
    stairs_lines = [ln for ln in lines if ln.strip().startswith("stairs ")]
    if stairs_lines:
        toks = stairs_lines[-1].split()
        # stairs images instances boxP boxR boxmAP50 boxmAP50-95 maskP maskR maskmAP50 maskmAP50-95
        if len(toks) >= 11:
            box_r = toks[4]
            box_map50 = toks[5]
            mask_r = toks[8]
            mask_map50 = toks[9]
print(box_r, box_map50, mask_r, mask_map50)
PY
)

read -r STAIRS_BOX_R STAIRS_BOX_MAP50 STAIRS_MASK_R STAIRS_MASK_MAP50 <<< "${STAIRS_METRICS}"

cat > "${REPORT_FILE}" <<EOF
# Smoke Training Report (unified_4class_v3)

- dataset_yaml: \`${DATASET_YAML}\`
- model: \`${MODEL}\`
- command: \`yolo task=segment mode=train model=${MODEL} data=${DATASET_YAML} imgsz=${IMGSZ} epochs=${EPOCHS} batch=${BATCH} device=${DEVICE} project=${PROJECT} name=${RUN_NAME}\`
- train_images: \`${TRAIN_IMAGES}\`
- val_images: \`${VAL_IMAGES}\`
- val_stairs_images_self: \`${VAL_STAIRS_SELF}\`
- run_dir: \`${RUN_DIR}\`
- train_log: \`${LOG_FILE}\`
- stairs_box_recall: \`${STAIRS_BOX_R}\`
- stairs_box_map50: \`${STAIRS_BOX_MAP50}\`
- stairs_mask_recall: \`${STAIRS_MASK_R}\`
- stairs_mask_map50: \`${STAIRS_MASK_MAP50}\`
EOF

echo "[INFO] Smoke training completed."
echo "[INFO] Report: ${REPORT_FILE}"
echo "[INFO] Run dir: ${RUN_DIR}"
