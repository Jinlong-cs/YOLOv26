#!/usr/bin/env bash
set -euo pipefail

CHECK_ONLY=false
if [[ "${1:-}" == "--check" ]]; then
  CHECK_ONLY=true
fi

PIP_BIN="${PIP_BIN:-python3 -m pip}"

PACKAGES=(
  ultralytics
  opencv-python-headless
  numpy
  pyyaml
  tqdm
  onnx
  onnxruntime
  wandb
  rosbags
)

check_module() {
  local module="$1"
  python3 - <<PY >/dev/null 2>&1
import importlib
importlib.import_module("${module}")
PY
}

check_sam3() {
  python3 - <<'PY' >/dev/null 2>&1
from ultralytics.models.sam import SAM3SemanticPredictor  # noqa: F401
PY
}

print_status() {
  echo "[bootstrap_env] mode: $([[ "$CHECK_ONLY" == true ]] && echo check || echo install)"
  echo "[bootstrap_env] python: $(python3 --version 2>/dev/null || true)"
}

print_status

missing=()
for mod in ultralytics cv2 numpy yaml tqdm onnx onnxruntime wandb rosbags; do
  if ! check_module "$mod"; then
    missing+=("$mod")
  fi
done

if [[ "$CHECK_ONLY" == true ]]; then
  if [[ ${#missing[@]} -eq 0 ]]; then
    echo "[bootstrap_env] python deps: OK"
  else
    echo "[bootstrap_env] missing python modules: ${missing[*]}"
    echo "[bootstrap_env] run: bash scripts/bootstrap_env.sh"
  fi

  if check_sam3; then
    echo "[bootstrap_env] SAM3SemanticPredictor import: OK"
  else
    echo "[bootstrap_env] SAM3SemanticPredictor import: FAIL"
    echo "[bootstrap_env] tip: pip uninstall -y clip && pip install -U git+https://github.com/ultralytics/CLIP.git"
  fi
  exit 0
fi

echo "[bootstrap_env] upgrading pip"
eval "$PIP_BIN install -U pip"
echo "[bootstrap_env] installing python deps"
eval "$PIP_BIN install -U ${PACKAGES[*]}"

if check_sam3; then
  echo "[bootstrap_env] SAM3SemanticPredictor import: OK"
else
  echo "[bootstrap_env] SAM3SemanticPredictor import failed, trying CLIP conflict fix"
  eval "$PIP_BIN uninstall -y clip || true"
  eval "$PIP_BIN install -U git+https://github.com/ultralytics/CLIP.git"
  if check_sam3; then
    echo "[bootstrap_env] SAM3SemanticPredictor import: OK after CLIP fix"
  else
    echo "[bootstrap_env] SAM3SemanticPredictor import still failing; check ultralytics/torch versions"
  fi
fi

echo "[bootstrap_env] done"
