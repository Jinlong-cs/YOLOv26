# RDK X5 Deployment Notes

## Preprocessing Contract (Must Stay Consistent)

- Input size is fixed at `640x352` (W x H), static shape only.
- No letterbox for deployment validation path.
- Color order is `BGR -> RGB`.
- Normalization is `float32 / 255.0`.
- Tensor layout is `NCHW` for ONNX/export/calibration blobs.

This contract is implemented centrally in [tools/preprocess.py](/workspace/YOLOv26/tools/preprocess.py).

## ONNX Export Constraint

- ONNX opset must be `11` for RDK X5 toolchain compatibility.
- Input shape must be static: `(1, 3, 352, 640)`.
- Export script: [scripts/export_onnx_rdkx5.py](/workspace/YOLOv26/scripts/export_onnx_rdkx5.py)
- Sanity-check script: [scripts/onnx_sanity_check.py](/workspace/YOLOv26/scripts/onnx_sanity_check.py)

## PTQ Calibration Creation

- Calibration images are sampled deterministically from dataset images.
- Image list generation:
  - [rdkx5/calib/make_calib_list.py](/workspace/YOLOv26/rdkx5/calib/make_calib_list.py)
- Blob generation (`.rgbchw`) using shared preprocessing:
  - [rdkx5/calib/preprocess_calib.py](/workspace/YOLOv26/rdkx5/calib/preprocess_calib.py)

## PTQ Compile Flow

- PTQ entrypoint:
  - [rdkx5/ptq/run_ptq.sh](/workspace/YOLOv26/rdkx5/ptq/run_ptq.sh)
- Template config (derived from official sample):
  - [rdkx5/ptq/config.yaml](/workspace/YOLOv26/rdkx5/ptq/config.yaml)
- Generated runtime config:
  - `artifacts/ptq/config.generated.yaml`

If `hb_mapper` is missing, compile is skipped with explicit instructions and diagnostics.

## Known Mismatch Risks and Debug Steps

1. Wrong resize mode:
   - Symptom: mask/box geometry shifts between PT and deployment.
   - Check: ensure `letterbox=False` everywhere in our scripts.
2. Color mismatch (BGR vs RGB):
   - Symptom: confidence drops across all classes.
   - Check: verify conversion before `/255`.
3. Runtime input layout mismatch:
   - Symptom: `hb_mapper` or runtime rejects input.
   - Check: `input_layout_train: NCHW` and generated calibration blob format.
4. Missing toolchain/runtime in container:
   - Symptom: no `.bin/.hbm` compile output.
   - Check: install OpenExplore tools (`hb_mapper`, `hb_model_info`) or run in official docker.

## End-to-End Compare Script

- Script:
  - [scripts/e2e_verify.py](/workspace/YOLOv26/scripts/e2e_verify.py)
- Outputs:
  - `artifacts/deploy_test/e2e_report.json`
  - `artifacts/deploy_test/e2e_report.md`
  - `artifacts/deploy_test/e2e_overlays/*`
