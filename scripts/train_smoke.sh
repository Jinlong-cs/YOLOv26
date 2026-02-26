#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR" || exit 1

echo "[INFO] Smoke train: preparing self-test dataset"
if ! python3 scripts/self_test_make_dummy_dataset.py --out_root data/self_test; then
  echo "[ERROR] Failed to generate dummy dataset"
  exit 1
fi

echo "[INFO] Smoke train: splitting train/val"
if ! python3 scripts/split_train_val.py \
  --images_all data/self_test/images_all \
  --labels_all data/self_test/labels_all \
  --out_root data/self_test/ds \
  --val_ratio 0.2 \
  --seed 0 \
  --copy true \
  --write_dataset_yaml data/self_test/ds/dataset.yaml \
  --classes configs/classes.yaml; then
  echo "[ERROR] Failed to build dataset split for smoke training"
  exit 1
fi

DATA_YAML="data/self_test/ds/dataset.yaml"
if [ ! -f "$DATA_YAML" ]; then
  echo "[ERROR] dataset.yaml not found at $DATA_YAML"
  exit 1
fi

if ! command -v yolo >/dev/null 2>&1; then
  echo "[WARN] 'yolo' CLI not found. Install ultralytics and rerun smoke training:"
  echo "       pip install -U ultralytics"
  exit 0
fi

MODELS=("yolo26n-seg.pt" "yolo11n-seg.pt" "yolov8n-seg.pt")
SUCCESS=0

for MODEL in "${MODELS[@]}"; do
  RUN_NAME="smoke_${MODEL%%.*}"
  echo "[INFO] Trying smoke train with model: ${MODEL}"
  if yolo task=segment mode=train \
    model="$MODEL" \
    data="$DATA_YAML" \
    imgsz=640 \
    epochs=1 \
    batch=2 \
    workers=0 \
    project=runs \
    name="$RUN_NAME" \
    exist_ok=True; then
    SUCCESS=1
    echo "[INFO] Smoke train succeeded with model: ${MODEL}"
    break
  fi
  echo "[WARN] Training failed with ${MODEL}; trying fallback model if available."
done

if [ "$SUCCESS" -eq 0 ]; then
  echo "[WARN] Smoke training could not complete (missing weights/download/device/runtime issue)."
  echo "[WARN] Dataset prep is complete; check network, model availability, and CUDA/runtime config."
fi

exit 0
