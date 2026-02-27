# YOLOv26 End-to-End Segmentation Pipeline

This repo provides a complete pipeline for:

1. ROS2 bag -> RGB frame extraction (no resizing).
2. SAM3 multi-prompt auto-labeling (single prompt call per image).
3. Ultralytics YOLO segmentation polygon label export.
4. Train/val split + `dataset.yaml` generation.
5. Label visualization sanity checks.
6. YOLO segmentation smoke training entry.

## Fixed Class Contract (Do Not Reorder)

Class IDs and order are fixed:

- `0`: `drivable_area`
- `1`: `stairs`
- `2`: `guardrail`
- `3`: `other_obstacle`

Overlap priority (high -> low): `stairs > other_obstacle > guardrail > drivable_area`

Priority list: `[1,3,2,0]`

Important: never reorder existing classes. Only append new classes in the future.

## Vast.ai / Environment Notes

- Recommended base image: Ubuntu 22.04 + PyTorch CUDA.
- ROS2 extraction requires ROS2 Humble installed inside the container.
- Expected frame resolution is `640x352` (WxH). Do not resize during extraction/labeling.

## Install

```bash
pip install -U ultralytics opencv-python numpy pyyaml tqdm
```

If SAM3 complains about CLIP:

```bash
pip uninstall -y clip
pip install -U git+https://github.com/ultralytics/CLIP.git
```

## Configs

- Classes + overlap priority: `configs/classes.yaml`
- Text prompts: `configs/prompts.yaml`
- Parking logic placeholders: `configs/parking_logic.yaml`

Prompts are fully editable in `configs/prompts.yaml` without code changes.

## Dataset Discovery (ADE20K + KITTI Semantic)

Run automatic structure/format discovery before conversion:

```bash
python3 tools/dataset_convert/discover_ade20k.py
python3 tools/dataset_convert/discover_kitti_semantic.py
```

Outputs:

- `logs/dataset_discovery_report.md`
- `logs/ade20k_samples.txt`
- `logs/kitti_samples.txt`
- `logs/ade20k_class_list.csv` (for mapping YAML edits)

## Convert ADE20K/KITTI to Unified 4-Class YOLO-Seg

Run conversion on a quick subset first:

```bash
python3 tools/dataset_convert/convert_ade20k_to_yolo_seg.py \
  --map configs/dataset_maps/ade20k_map.yaml \
  --max_samples 200 \
  --clean

python3 tools/dataset_convert/convert_kitti_semantic_to_yolo_seg.py \
  --map configs/dataset_maps/kitti_semantic_map.yaml \
  --max_samples 200 \
  --clean

python3 tools/dataset_convert/merge_datasets.py \
  --ade_root data/datasets_ultra/ade20k_4class \
  --kitti_root data/datasets_ultra/kitti_4class \
  --out_root data/datasets_ultra/unified_4class \
  --val_ratio 0.1 \
  --seed 0 \
  --copy true \
  --clean

python3 tools/dataset_convert/sanity_check_dataset.py \
  --images_dir data/datasets_ultra/unified_4class/images_all \
  --labels_dir data/datasets_ultra/unified_4class/labels_all \
  --viz_dir data/datasets_ultra/unified_4class/viz_samples \
  --num_viz 20 \
  --report logs/dataset_convert_report.md
```

For full conversion, omit `--max_samples`.

## Export ONNX (opset11, static 640x352)

RDK X5 export constraints:

- Opset must be `11`.
- Static input only: `NCHW = (1, 3, 352, 640)`.
- No dynamic axes.
- Fixed resize target is `640x352` (WxH).

Auto-detect latest `best.pt` and export:

```bash
BEST_PT=$(find runs/segment -type f -path '*/weights/best.pt' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
python3 scripts/export_onnx_rdkx5.py \
  --pt "$BEST_PT" \
  --out artifacts/export/best_op11_640x352.onnx \
  --opset 11 \
  --img_w 640 \
  --img_h 352 \
  --device cuda:0
```

Artifacts:

- `artifacts/export/best.pt`
- `artifacts/export/best_op11_640x352.onnx`
- `artifacts/export/onnx_io.txt`

## ONNX Sanity Check

Run PyTorch + ONNXRuntime on the same 3 validation images:

```bash
BEST_PT=$(find runs/segment -type f -path '*/weights/best.pt' -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-)
python3 scripts/onnx_sanity_check.py \
  --pt "$BEST_PT" \
  --onnx artifacts/export/best_op11_640x352.onnx \
  --images data/datasets_ultra/unified_4class/images/val \
  --max_n 3 \
  --out artifacts/export/onnx_check.json \
  --device cuda:0
```

The JSON report includes per-image output stats for PT/ONNX, finite checks, output count, and shape stability.

## Preprocess Contract (MUST match deployment/PTQ)

Authoritative implementation is in `tools/preprocess.py` and is reused by sanity checks.

Contract details:

- Input: OpenCV-loaded `BGR uint8`
- Resize: direct `cv2.INTER_LINEAR` to `640x352` (WxH), no letterbox
- Color: `BGR -> RGB`
- Normalize: `float32 / 255.0` to `[0, 1]`
- Layout: `NCHW`, with batch shape `(1, 3, 352, 640)`

Run contract check:

```bash
python3 scripts/check_preprocess_contract.py \
  --image data/datasets_ultra/unified_4class/images/val/ade20k_ADE_train_00000005.jpg \
  --out artifacts/preprocess/preprocess_contract.json
```

Outputs:

- `artifacts/preprocess/preprocess_contract.json`
- `artifacts/preprocess/preprocess_example.png`

## Calibration Pack (for RDK X5 PTQ later)

This step does not require Horizon toolchain. It prepares deterministic calibration data
from existing training images with the same fixed resize target `640x352`.

```bash
python3 rdkx5/calib/make_calib_pack.py \
  --images_dir data/datasets_ultra/unified_4class/images/train \
  --n 200 \
  --out_dir artifacts/calibration \
  --seed 0 \
  --format jpg \
  --resize 640 352 \
  --write_nv12 false
```

Outputs:

- `artifacts/calibration/images/`
- `artifacts/calibration/calib_list.txt`
- `artifacts/calibration/calib_manifest.csv`

Optional NV12 generation:

```bash
python3 rdkx5/calib/make_calib_pack.py \
  --images_dir data/datasets_ultra/unified_4class/images/train \
  --n 200 \
  --out_dir artifacts/calibration \
  --seed 0 \
  --format jpg \
  --resize 640 352 \
  --write_nv12 true
```

This additionally writes:

- `artifacts/calibration/nv12/`
- `artifacts/calibration/calib_list_nv12.txt`

## ONNX inference demo (no toolchain)

Run ONNX inference + auto schema parsing + mask reconstruction + visualization:

```bash
python3 scripts/onnx_infer_and_vis.py \
  --onnx artifacts/export/best_op11_640x352.onnx \
  --input data/datasets_ultra/unified_4class/images/val \
  --max_n 20 \
  --out_dir artifacts/onnx_demo \
  --conf 0.25 \
  --dump_schema
```

Outputs:

- Overlay images: `artifacts/onnx_demo/overlays/`
- Per-image JSON: `artifacts/onnx_demo/json/`
- Optional stairs risk JSON: `artifacts/onnx_demo/risk/`
- Run summary: `artifacts/onnx_demo/summary.json`

Notes:

- The script auto-detects `output0` schema using plausibility heuristics.
- Use `--dump_schema` to print selected layout and candidate evidence.
- If schema confidence is low, it falls back to L1 (`xyxy, conf, cls_id, coeffs`) and prints raw row samples.
- Yellow box is `ROI(lower_center)`, not a stairs detection box.
- `stairs` detection boxes are only drawn when `stairs_det > 0`.

Read fixed summary schema:

```bash
python - << 'PY'
import json
d=json.load(open("artifacts/onnx_demo/summary.json"))
print(d["num_images"], d["avg_dets_per_image"], d["class_counts"], d["risk_over_threshold"])
PY
```

Inspect risk JSON for one image (`roi_xyxy` + `stairs_det`):

```bash
python - << 'PY'
import json, glob
p=sorted(glob.glob("artifacts/onnx_demo/risk/*.json"))[0]
d=json.load(open(p))
print(p, d["roi_xyxy"], d["stairs_det"], d["stairs_mask_area_ratio"])
PY
```

## W&B Setup

```bash
pip install -U wandb
export WANDB_API_KEY=<your_api_key>
wandb login
```

If `WANDB_API_KEY` is not set, training scripts run in offline mode and no cloud URL is produced.

## Train Unified Dataset (W&B)

Smoke-only run (1 epoch):

```bash
bash scripts/train_unified_wandb.sh \
  --dataset data/datasets_ultra/unified_4class/dataset.yaml \
  --model yolo26n-seg.pt \
  --smoke_epochs 1 \
  --batch 16 \
  --device 0
```

Smoke + full run (20 epochs):

```bash
bash scripts/train_unified_wandb.sh \
  --dataset data/datasets_ultra/unified_4class/dataset.yaml \
  --model yolo26n-seg.pt \
  --smoke_epochs 1 \
  --full_epochs 20 \
  --batch 16 \
  --device 0 \
  --run_full
```

Log prediction overlays to W&B (at least 20 images):

```bash
python3 scripts/wandb_log_predictions.py \
  --model runs/segment/wheelchair_stairs_seg/yolo26nseg_unified4class_smoke/weights/best.pt \
  --data data/datasets_ultra/unified_4class/dataset.yaml \
  --project wheelchair_stairs_seg \
  --name yolo26nseg_unified4class_predviz \
  --max_images 20 \
  --out_dir runs/segment/wheelchair_stairs_seg/yolo26nseg_unified4class_smoke/prediction_overlays
```

Expected outputs:

- Local train artifacts: `runs/segment/wheelchair_stairs_seg/<run_name>/`
- Ultralytics logs/checkpoints: `weights/best.pt`, `weights/last.pt`, metrics plots
- Overlay images: `runs/segment/wheelchair_stairs_seg/<run_name>/prediction_overlays/`
- W&B run page URL (when online login is active)
- Offline fallback sync: `wandb sync wandb/offline-run-*`

## Quick Pipeline Check (No ROS Bag Required)

```bash
python3 scripts/env_check.py
python3 scripts/self_test_make_dummy_dataset.py --out_root data/self_test
python3 scripts/auto_annotate_sam3.py --self_test --max_images 5 --log_json data/self_test/m3_log.json
python3 scripts/split_train_val.py \
  --images_all data/self_test/images_all \
  --labels_all data/self_test/labels_all \
  --out_root data/self_test/ds \
  --write_dataset_yaml data/self_test/ds/dataset.yaml
python3 scripts/visualize_labels.py \
  --images_dir data/self_test/images_all \
  --labels_dir data/self_test/labels_all \
  --out_dir data/self_test/viz \
  --max_n 5
```

## Real ROS2 Bag Workflow

1. Put bag directory under `data/raw_bags/` (must contain `metadata.yaml`).
2. Extract frames from your RGB topic:

```bash
python3 scripts/extract_rosbag_frames.py \
  --bag data/raw_bags/<bag_dir> \
  --topic /camera/image_rect_color \
  --out_dir data/frames/run01 \
  --stride 5 \
  --max_frames 0 \
  --encoding bgr8 \
  --start_index 0 \
  --write_index_csv
```

3. Auto-label extracted frames with SAM3 (single multi-prompt call/image):

```bash
python3 scripts/auto_annotate_sam3.py \
  --images data/frames/run01 \
  --labels data/labels/run01 \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model sam3.pt \
  --conf 0.25 \
  --min_area 300 \
  --epsilon_ratio 0.002 \
  --preview_dir data/previews/run01
```

4. Split dataset and write Ultralytics YAML:

```bash
python3 scripts/split_train_val.py \
  --images_all data/frames/run01 \
  --labels_all data/labels/run01 \
  --out_root data/dataset \
  --val_ratio 0.1 \
  --seed 0 \
  --copy true \
  --write_dataset_yaml data/dataset/dataset.yaml \
  --classes configs/classes.yaml
```

5. Visual sanity check:

```bash
python3 scripts/visualize_labels.py \
  --images_dir data/dataset/images/val \
  --labels_dir data/dataset/labels/val \
  --out_dir data/dataset/viz \
  --max_n 50
```

## Smoke Test Training

Run end-to-end smoke training (1 epoch, best effort):

```bash
bash scripts/train_smoke.sh
```

The script tries `yolo26n-seg.pt` first, then falls back to `yolo11n-seg.pt` and `yolov8n-seg.pt` if needed.

## Full Training Example

```bash
yolo task=segment mode=train \
  model=yolo26n-seg.pt \
  data=data/dataset/dataset.yaml \
  imgsz=640 \
  epochs=100 \
  batch=16
```

## Updating Prompts and Regenerating Labels

1. Edit `configs/prompts.yaml`.
2. Re-run `scripts/auto_annotate_sam3.py` on your image directory.
3. Re-run `scripts/split_train_val.py` to refresh train/val and `dataset.yaml`.
