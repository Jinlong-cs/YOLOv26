# RDK Sample Notes (ultralytics_yolo26)

- Sample root used:
  - `thirdparty/rdk_model_zoo/samples/vision/ultralytics_yolo26`
- Key conversion entrypoints:
  - `conversion/mapper.py`: ONNX -> BPU `.bin` conversion wrapper.
  - `conversion/onnx_export/export_yolo26_seg_bpu.py`: YOLO26-seg ONNX export helper (opset=11, dynamic=False, imgsz default 640).
- Key runtime entrypoints:
  - `runtime/python/main.py`: task dispatcher (`detect|seg|pose|cls|obb`).
  - `runtime/python/yolo26_seg.py`: segmentation preprocess/forward/postprocess implementation.

## Conversion Toolchain Expectations

From `conversion/mapper.py` and `conversion/README.md`:

- Required command: `hb_mapper` (OpenExplore toolchain).
- Typical mapping command:
  - `hb_mapper makertbin --config config.yaml --model-type onnx`
- YAML fields generated/used by sample:
  - `model_parameters.onnx_model`
  - `model_parameters.march` (`bayes-e` for RDK X5)
  - `model_parameters.output_model_file_prefix`
  - `input_parameters.input_type_rt` (`nv12` in sample)
  - `input_parameters.input_type_train` (`rgb` in sample)
  - `input_parameters.input_layout_train` (`NCHW`)
  - `input_parameters.norm_type` (`data_scale`)
  - `input_parameters.scale_value` (`0.003921568627451`)
  - `calibration_parameters.cal_data_dir`
  - `calibration_parameters.cal_data_type` (`float32`)
  - `compiler_parameters.jobs`
  - `compiler_parameters.compile_mode`
  - `compiler_parameters.optimize_level`

## Runtime Pre/Postprocess Notes

- Runtime sample expects `.bin` model artifact.
- Runtime sample preprocess path converts BGR to NV12 and (by default in sample) letterboxes to 640x640.
- For this project, deployment contract is **fixed 640x352 without hidden letterbox**.
- Therefore, our integration will:
  - standardize preprocess in `tools/preprocess.py`;
  - force export and calibration to `(1,3,352,640)` static input;
  - keep class order fixed:
    - 0 drivable_area
    - 1 stairs
    - 2 guardrail
    - 3 other_obstacle

## Environment Check Snapshot

- Detected run with latest 100-epoch weight:
  - `runs/segment/wheelchair_stairs_seg/unified4class_e100/weights/best.pt`
- Current container missing by default:
  - `onnx`, `onnxruntime`, `hb_mapper`, `hb_model_info`, `hrt_model_exec`, `hbm_runtime`
- Integration scripts will include tool checks and actionable warnings when unavailable.
