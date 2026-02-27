#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

BUILD_DIR="${BUILD_DIR:-rdkx5/deploy_c/build}"
OUT_DIR="${OUT_DIR:-artifacts/deploy_test/c}"
MODEL_PATH="${MODEL_PATH:-}"
INPUT_PATH="${INPUT_PATH:-}"
OUT_PATH="${OUT_PATH:-${OUT_DIR}/result.jpg}"

mkdir -p "$BUILD_DIR" "$OUT_DIR"

if [[ -z "${INPUT_PATH}" ]]; then
  INPUT_PATH="$(find data/datasets_ultra/unified_4class/images/val -maxdepth 1 -type f | head -n 1 || true)"
fi

if [[ -z "${MODEL_PATH}" ]]; then
  MODEL_PATH="$(find artifacts/ptq/compiled -maxdepth 1 -type f \( -name '*.bin' -o -name '*.hbm' \) | head -n 1 || true)"
fi

echo "[INFO] Configuring CMake..."
cmake -S rdkx5/deploy_c -B "$BUILD_DIR"

echo "[INFO] Building..."
cmake --build "$BUILD_DIR" -j"$(nproc)"

BIN="${BUILD_DIR}/rdkx5_seg_infer"
if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] binary missing: $BIN"
  exit 1
fi

echo "[INFO] Build success: $BIN"

if [[ -z "$INPUT_PATH" ]]; then
  echo "[WARN] No input image found; skipping run. Set INPUT_PATH=/path/to/image to run demo."
  exit 0
fi

echo "[INFO] Running demo..."
set +e
if [[ -n "$MODEL_PATH" ]]; then
  "$BIN" --model "$MODEL_PATH" --input "$INPUT_PATH" --out "$OUT_PATH" --img_w 640 --img_h 352
  RET=$?
else
  "$BIN" --input "$INPUT_PATH" --out "$OUT_PATH" --img_w 640 --img_h 352
  RET=$?
fi
set -e

if [[ $RET -ne 0 ]]; then
  echo "[WARN] Demo run failed with code $RET. Build is still successful."
  exit 0
fi

echo "[INFO] Demo output: $OUT_PATH"
