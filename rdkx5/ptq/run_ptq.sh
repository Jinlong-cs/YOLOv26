#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

ONNX_PATH="${ONNX_PATH:-artifacts/export/best_op11_640x352.onnx}"
CALIB_ROOT="${CALIB_ROOT:-artifacts/ptq/calibration}"
CALIB_LIST="${CALIB_LIST:-${CALIB_ROOT}/calib_list.txt}"
CALIB_BIN_DIR="${CALIB_BIN_DIR:-${CALIB_ROOT}/calibration_data}"
PTQ_ROOT="${PTQ_ROOT:-artifacts/ptq}"
WORK_DIR="${WORK_DIR:-${PTQ_ROOT}/workspace}"
COMPILED_DIR="${COMPILED_DIR:-${PTQ_ROOT}/compiled}"
QUANTIZED_DIR="${QUANTIZED_DIR:-${PTQ_ROOT}/quantized_onnx}"
LOG_PATH="${LOG_PATH:-${PTQ_ROOT}/ptq_compile.log}"
MODEL_INFO_PATH="${MODEL_INFO_PATH:-${PTQ_ROOT}/model_info.txt}"
CONFIG_GEN="${CONFIG_GEN:-${PTQ_ROOT}/config.generated.yaml}"
JOBS="${JOBS:-8}"
OPTIMIZE_LEVEL="${OPTIMIZE_LEVEL:-O3}"
MARCH="${MARCH:-bayes-e}"

mkdir -p "$PTQ_ROOT" "$WORK_DIR" "$COMPILED_DIR" "$QUANTIZED_DIR"

{
  echo "[INFO] ROOT_DIR=${ROOT_DIR}"
  echo "[INFO] ONNX_PATH=${ONNX_PATH}"
  echo "[INFO] CALIB_LIST=${CALIB_LIST}"
  echo "[INFO] CALIB_BIN_DIR=${CALIB_BIN_DIR}"
} | tee "$LOG_PATH"

if [[ ! -f "$ONNX_PATH" ]]; then
  echo "[ERROR] ONNX not found: ${ONNX_PATH}" | tee -a "$LOG_PATH"
  exit 2
fi

if [[ ! -f "$CALIB_LIST" ]]; then
  echo "[ERROR] Calibration list not found: ${CALIB_LIST}" | tee -a "$LOG_PATH"
  echo "[HINT] Run: python3 rdkx5/calib/make_calib_list.py --images_dir data/datasets_ultra/unified_4class/images/train --n 50 --out_dir artifacts/ptq/calibration" | tee -a "$LOG_PATH"
  exit 2
fi

python3 rdkx5/calib/preprocess_calib.py \
  --list_file "$CALIB_LIST" \
  --out_dir "$CALIB_BIN_DIR" \
  --img_w 640 \
  --img_h 352 | tee -a "$LOG_PATH"

read -r INPUT_NAME MODEL_H MODEL_W <<<"$(python3 - <<PY
from pathlib import Path
import onnxruntime as ort
sess = ort.InferenceSession(str(Path("${ONNX_PATH}").resolve()), providers=["CPUExecutionProvider"])
i = sess.get_inputs()[0]
shape = list(i.shape)
print(i.name, int(shape[2]), int(shape[3]))
PY
)"

MODEL_BASE="$(basename "$ONNX_PATH" .onnx)"
MARCH_SUFFIX="${MARCH//-/}"
OUTPUT_PREFIX="${MODEL_BASE}_${MARCH_SUFFIX}_${MODEL_W}x${MODEL_H}_nv12"
BPU_WORK_DIR="${WORK_DIR}/bpu_model_output"

cat > "$CONFIG_GEN" <<EOF
model_parameters:
  onnx_model: "$(python3 - <<PY
from pathlib import Path
print(Path("${ONNX_PATH}").resolve())
PY
)"
  march: "${MARCH}"
  layer_out_dump: false
  working_dir: "$(python3 - <<PY
from pathlib import Path
print(Path("${BPU_WORK_DIR}").resolve())
PY
)"
  output_model_file_prefix: "${OUTPUT_PREFIX}"

input_parameters:
  input_name: "${INPUT_NAME}"
  input_type_rt: "nv12"
  input_type_train: "rgb"
  input_layout_train: "NCHW"
  norm_type: "data_scale"
  scale_value: 0.003921568627451

calibration_parameters:
  cal_data_dir: "$(python3 - <<PY
from pathlib import Path
print(Path("${CALIB_BIN_DIR}").resolve())
PY
)"
  cal_data_type: "float32"
  calibration_type: "default"
  optimization: "set_Softmax_input_int8,set_Softmax_output_int8"

compiler_parameters:
  jobs: ${JOBS}
  compile_mode: "latency"
  debug: true
  optimize_level: "${OPTIMIZE_LEVEL}"
EOF

{
  echo "[INFO] Generated config: ${CONFIG_GEN}"
  echo "[INFO] ONNX input name/shape: ${INPUT_NAME} / 1x3x${MODEL_H}x${MODEL_W}"
} | tee -a "$LOG_PATH"

if ! command -v hb_mapper >/dev/null 2>&1; then
  {
    echo "[WARN] hb_mapper not found. PTQ compile skipped."
    echo "[HINT] Install OpenExplore: pip install rdkx5-yolo-mapper"
    echo "[HINT] Or use official docker: openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8"
  } | tee -a "$LOG_PATH"
  printf "PTQ skipped: hb_mapper unavailable.\n" > "${COMPILED_DIR}/SKIPPED.txt"
  {
    echo "model_info unavailable: hb_model_info not installed"
    echo "expected_input_shape: 1x3x${MODEL_H}x${MODEL_W}"
    echo "config: ${CONFIG_GEN}"
  } > "$MODEL_INFO_PATH"
  exit 0
fi

echo "[INFO] Running hb_mapper makertbin..." | tee -a "$LOG_PATH"
if ! hb_mapper makertbin --config "$CONFIG_GEN" --model-type onnx 2>&1 | tee -a "$LOG_PATH"; then
  echo "[ERROR] hb_mapper failed. See ${LOG_PATH}" | tee -a "$LOG_PATH"
  exit 1
fi

find "$WORK_DIR" -type f \( -name "*.bin" -o -name "*.hbm" \) -exec cp -f {} "$COMPILED_DIR/" \;
find "$WORK_DIR" -type f -name "*.onnx" -exec cp -f {} "$QUANTIZED_DIR/" \;

ARTIFACT_PATH="$(find "$COMPILED_DIR" -maxdepth 1 -type f \( -name "*.bin" -o -name "*.hbm" \) | head -n 1 || true)"
if [[ -z "$ARTIFACT_PATH" ]]; then
  echo "[ERROR] No compiled artifact found in ${COMPILED_DIR}" | tee -a "$LOG_PATH"
  exit 1
fi
echo "[INFO] Compiled artifact: ${ARTIFACT_PATH}" | tee -a "$LOG_PATH"

if command -v hb_model_info >/dev/null 2>&1; then
  hb_model_info "$ARTIFACT_PATH" | tee "$MODEL_INFO_PATH"
elif command -v hrt_model_exec >/dev/null 2>&1; then
  {
    echo "hb_model_info unavailable; hrt_model_exec detected."
    echo "expected_input_shape: 1x3x${MODEL_H}x${MODEL_W}"
  } > "$MODEL_INFO_PATH"
else
  {
    echo "model_info unavailable: hb_model_info/hrt_model_exec not installed"
    echo "expected_input_shape: 1x3x${MODEL_H}x${MODEL_W}"
  } > "$MODEL_INFO_PATH"
fi

echo "[INFO] PTQ compile step finished." | tee -a "$LOG_PATH"
