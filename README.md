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
- `3`: `wall_or_solid_obstacle`

Overlap priority (high -> low): `stairs > wall_or_solid_obstacle > guardrail > drivable_area`

Priority list: `[1,3,2,0]`

Important: never reorder existing classes. Only append new classes in the future.

Schema note for current training strategy:

- We do not train a broad `other` bucket in this stage.
- Unlabeled regions are treated as background/unknown.
- `class 3` is specifically `wall_or_solid_obstacle` and is generated with strong geometric constraints.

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

## Environment Bootstrap (New Container)

Run dependency check first:

```bash
bash scripts/bootstrap_env.sh --check
```

Install or repair Python stack (idempotent):

```bash
bash scripts/bootstrap_env.sh
```

If ROS2 bag reading deps are missing (`rosbag2_py` / `cv_bridge`), install ROS2 Humble on Ubuntu 22.04:

```bash
bash scripts/install_ros2_humble.sh
source /opt/ros/humble/setup.bash
```

Verify environment:

```bash
python3 scripts/env_check.py
```

Optional W&B online logging:

```bash
export WANDB_API_KEY=<your_api_key>
wandb login
```

## Configs

- Classes + overlap priority: `configs/classes.yaml`
- Text prompts: `configs/prompts.yaml`
- Parking logic placeholders: `configs/parking_logic.yaml`

Prompts are fully editable in `configs/prompts.yaml` without code changes.

Current prompt contract:

- `other_obstacle` prompt group is intentionally removed/disabled.
- `wall_or_solid_obstacle` is the only class-3 target prompt group.

## Interactive SAM3 Labeling (manual/semi-auto)

Use this path when pure auto-label quality is unstable and you need fast human-in-the-loop correction.

### Start

Install deps:

```bash
pip install -U gradio opencv-python-headless numpy pyyaml tqdm
```

Run web app:

```bash
python3 tools/interactive_labeler/app.py --host 0.0.0.0 --port 7860
```

Optional queue-based review + suggestion model:

```bash
python3 tools/interactive_labeler/app.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/manual_labels/labels_all \
  --queue_file reports/label_quality_v4_fullpack/high_risk.txt \
  --weights weights/sam3.pt \
  --suggest_pt artifacts/export/best.pt \
  --suggest_conf 0.25 \
  --suggest_iou 0.45 \
  --suggest_max_det 10
```

### Local / Container Access

- local browser: `http://127.0.0.1:7860`
- container: map host port `7860` to container `7860`, then open `http://<host-ip>:7860`
- SSH port forwarding:

```bash
ssh -L 7860:127.0.0.1:7860 <user>@<remote-host>
```

### Labeling Workflow

- Prompt modes: positive points, negative points, box (two clicks)
- Iterate: add prompts -> `Run SAM3` -> refine -> `Accept Mask -> Save Instance`
- Labels are saved as YOLO polygons to `data/self_data/manual_labels/labels_all/<stem>.txt`
- Existing label lines can be deleted directly from the UI
- Queue workflow supports `Next` / `Prev` and `Mark Done` / `Mark Skip` (`done.csv`)
- Speed-up #1: `Copy Prev Labels (overwrite|append)` for adjacent frames
- Speed-up #2: `Suggest Points` -> `Apply Suggestions to Prompts` for quick prompt draft
- Suggestion backend priority:
  1) `--suggest_pt` YOLO-seg model
  2) SAM3 semantic prompt fallback (`configs/prompts.yaml`)

Recommended class order for speed and conflict reduction:

1. `stairs` (`1`)
2. `drivable_area` (`0`)
3. `guardrail` (`2`) and `wall_or_solid_obstacle` (`3`)

### Quick Self-Test

```bash
python3 tools/interactive_labeler/app.py --self_test
```

```bash
python3 tools/interactive_labeler/app.py --self_test --suggest_pt artifacts/export/best.pt
```

Self-test includes:

1. first image: SAM3 box prompt -> save polygon label
2. second image: copy previous label with overwrite
3. optional: suggest_pt path -> print suggested pos/neg point counts

### Export Manual Dataset

```bash
python3 scripts/export_manual_dataset.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/manual_labels/labels_all \
  --out_root data/self_data/manual_dataset_v1 \
  --mode symlink
```

Outputs:

- `data/self_data/manual_dataset_v1/images/train|val`
- `data/self_data/manual_dataset_v1/labels/train|val`
- `data/self_data/manual_dataset_v1/dataset.yaml`
- `data/self_data/manual_dataset_v1/split_report.md`
- `data/self_data/manual_dataset_v1/viz_val/` (validation overlays)

### Interactive FAQ

- `suggest_pt not found`: check model path inside container.
- no GPU: app can run CPU; set `--device cpu` if needed.
- suggestion slow: reduce `suggest_max_det` or use a smaller `suggest_pt`.
- no suggestion mask: keep manual prompts workflow; suggestions are optional.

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

## RDK X5 Export ONNX (opset11, 640x352)

Deployment/export preprocessing contract is fixed:

- Direct resize to `640x352` (no letterbox).
- Input color converted `BGR -> RGB`.
- Normalization is `float32 / 255.0`.
- Static ONNX input shape `NCHW = (1, 3, 352, 640)`.

Export ONNX from trained `best.pt`:

```bash
python3 scripts/export_onnx_rdkx5.py \
  --pt runs/segment/wheelchair_stairs_seg/unified4class_e100/weights/best.pt \
  --out artifacts/export/best_op11_640x352.onnx \
  --opset 11 \
  --img_w 640 \
  --img_h 352 \
  --device cpu
```

Run PyTorch vs ONNXRuntime sanity check on 3 validation images:

```bash
python3 scripts/onnx_sanity_check.py \
  --pt runs/segment/wheelchair_stairs_seg/unified4class_e100/weights/best.pt \
  --onnx artifacts/export/best_op11_640x352.onnx \
  --images data/datasets_ultra/unified_4class/images/val \
  --max_n 3 \
  --out artifacts/export/onnx_check.json \
  --device cpu
```

## Preprocess Contract Check

Authoritative preprocess implementation is in `tools/preprocess.py` and is reused by
export/sanity/calibration/deploy scripts:

- resize: direct `640x352` with `cv2.INTER_LINEAR` (no letterbox)
- color: `BGR -> RGB`
- normalize: `float32 / 255.0`
- layout: `NCHW` with batch shape `(1, 3, 352, 640)`

Run contract check and tensor fingerprint:

```bash
python3 scripts/check_preprocess_contract.py \
  --image data/datasets_ultra/unified_4class/images/val/ade20k_ADE_train_00000005.jpg \
  --out artifacts/preprocess/preprocess_contract.json
```

Outputs:

- `artifacts/preprocess/preprocess_contract.json`
- `artifacts/preprocess/preprocess_example.png`

## Calibration Pack (No Toolchain Required)

Prepare deterministic calibration pack from training images:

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

## RDK X5 PTQ Compile

Generate a deterministic calibration subset (50 images):

```bash
python3 rdkx5/calib/make_calib_list.py \
  --images_dir data/datasets_ultra/unified_4class/images/train \
  --n 50 \
  --out_dir artifacts/ptq/calibration
```

Preprocess calibration blobs and run PTQ compile:

```bash
bash rdkx5/ptq/run_ptq.sh
```

Outputs:

- Calibration images/list: `artifacts/ptq/calibration/`
- Calibration blobs (`.rgbchw`): `artifacts/ptq/calibration/calibration_data/`
- Generated mapper config: `artifacts/ptq/config.generated.yaml`
- PTQ/compile log: `artifacts/ptq/ptq_compile.log`
- Compiled model artifacts (`.bin`/`.hbm` when toolchain is installed): `artifacts/ptq/compiled/`
- Model info (`hb_model_info` output if available): `artifacts/ptq/model_info.txt`

If `hb_mapper` is not installed, the script exits gracefully with install hints and writes
`artifacts/ptq/compiled/SKIPPED.txt`.

## RDK X5 Python Deploy Test

Run inference on one image or a directory using compiled artifact (`.bin/.hbm`) when
RDK runtime libs are available. In this container, the script can fall back to ONNX for
pipeline validation while keeping the same classes/output structure.

```bash
python3 rdkx5/deploy_py/infer.py \
  --model artifacts/ptq/compiled/<artifact>.bin \
  --input data/datasets_ultra/unified_4class/images/val \
  --max_n 5 \
  --out_dir artifacts/deploy_test/py \
  --classes configs/classes.yaml \
  --fallback_model artifacts/export/best_op11_640x352.onnx
```

Outputs:

- Overlay images: `artifacts/deploy_test/py/overlays/`
- Per-image JSON: `artifacts/deploy_test/py/results/`
- Run summary (backend/FPS/timing): `artifacts/deploy_test/py/summary.json`

## RDK X5 C Deploy Build/Run

Build C++ demo (and run one-image mock/real inference if an input image is found):

```bash
bash rdkx5/deploy_c/build.sh
```

Optional environment overrides:

```bash
MODEL_PATH=artifacts/ptq/compiled/<artifact>.bin \
INPUT_PATH=data/datasets_ultra/unified_4class/images/val/<img>.jpg \
OUT_PATH=artifacts/deploy_test/c/result.jpg \
bash rdkx5/deploy_c/build.sh
```

Notes:

- If RDK `hb_dnn` headers/libs are available, the binary will attempt to load compiled model artifacts.
- If runtime libs are missing (common in generic x86 containers), it builds and runs in mock mode so
  preprocessing/build paths can still be validated.

## End-to-End Verification (PT -> ONNX -> Compiled/Fallback)

Run full compare report on 3 images:

```bash
python3 scripts/e2e_verify.py \
  --pt artifacts/export/best.pt \
  --onnx artifacts/export/best_op11_640x352.onnx \
  --images_dir data/datasets_ultra/unified_4class/images/val \
  --max_n 3 \
  --out_dir artifacts/deploy_test \
  --classes configs/classes.yaml \
  --device cpu
```

Outputs:

- JSON report: `artifacts/deploy_test/e2e_report.json`
- Markdown summary: `artifacts/deploy_test/e2e_report.md`
- Side-by-side overlays (`PT | ONNX | COMPILED`): `artifacts/deploy_test/e2e_overlays/`

Reference notes:

- [docs/deployment_notes.md](/workspace/YOLOv26/docs/deployment_notes.md)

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
- Risk JSON: `artifacts/onnx_demo/risk/`
- Run summary: `artifacts/onnx_demo/summary.json`

Notes:

- Yellow box is `ROI(lower_center)`, not a stairs detection box.
- `stairs` detection boxes are drawn only when `stairs_det > 0`.
- Use `--dump_schema` to print selected output layout and candidate evidence.

Read fixed summary schema:

```bash
python3 - << 'PY'
import json
d=json.load(open("artifacts/onnx_demo/summary.json"))
print(d["num_images"], d["avg_dets_per_image"], d["class_counts"], d["risk_over_threshold"])
PY
```

Inspect risk JSON for one image (`roi_xyxy` + `stairs_det`):

```bash
python3 - << 'PY'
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
2. Extract self-data frames to `data/self_data/frames/images_all`:

```bash
python3 scripts/extract_selfdata_frames.py \
  --bag_dir data/raw_bags/<BAG_DIR> \
  --out_images data/self_data/frames/images_all \
  --index_csv data/self_data/frames/index.csv \
  --stride 5 \
  --max_frames 5000
```

Topic selection behavior:

- If `--topic` is omitted, script auto-selects `sensor_msgs/msg/Image` topic.
- Priority is `image_rect` / `rect` topics, then other image topics.
- Backend prefers `rosbag2_py + cv_bridge`; if missing, falls back to `rosbags` parser.

3. (Alternative) Extract frames from explicit ROS2 topic with legacy extractor:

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

4. Auto-label extracted frames with SAM3 (single multi-prompt call/image).
   Run a 200-image acceptance pass first:

```bash
python3 scripts/auto_annotate_sam3.py \
  --images data/self_data/frames/images_all \
  --labels data/self_data/frames/labels_all \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model weights/sam3.pt \
  --conf 0.25 \
  --preview_dir data/self_data/frames/previews_all \
  --max_images 200 \
  --log_json data/self_data/frames/m3_self_log.json
```

If stairs detections are too sparse in the acceptance pass, retry with lower confidence:

```bash
python3 scripts/auto_annotate_sam3.py \
  --images data/self_data/frames/images_all \
  --labels data/self_data/frames/labels_all \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model weights/sam3.pt \
  --conf 0.15 \
  --preview_dir data/self_data/frames/previews_all \
  --max_images 200 \
  --log_json data/self_data/frames/m3_self_log_conf015.json
```

Then run full labeling (no `--max_images`):

```bash
python3 scripts/auto_annotate_sam3.py \
  --images data/self_data/frames/images_all \
  --labels data/self_data/frames/labels_all \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model weights/sam3.pt \
  --conf 0.25 \
  --preview_dir data/self_data/frames/previews_all \
  --log_json data/self_data/frames/m3_full_log.json
```

5. Label quality checks (class-id legality, per-class counts, stairs-image count):

```bash
python3 scripts/selfdata_label_stats.py \
  --labels_dir data/self_data/frames/labels_all \
  --out_md logs/selfdata_label_stats.md \
  --out_json logs/selfdata_label_stats.json

python3 scripts/visualize_labels.py \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_all \
  --out_dir data/self_data/frames/viz_check \
  --max_n 50 \
  --classes configs/classes.yaml
```

6. Merge self-data with public unified dataset into `unified_4class_v2`:

```bash
python3 tools/dataset_convert/merge_selfdata_into_unified.py \
  --unified_images data/datasets_ultra/unified_4class/images_all \
  --unified_labels data/datasets_ultra/unified_4class/labels_all \
  --self_images data/self_data/frames/images_all \
  --self_labels data/self_data/frames/labels_all \
  --out_root data/datasets_ultra/unified_4class_v2
```

7. Stairs-aware stratified split (target at least 50 stairs images in val when possible):

```bash
python3 tools/dataset_convert/stratified_split_by_stairs.py \
  --images_all data/datasets_ultra/unified_4class_v2/images_all \
  --labels_all data/datasets_ultra/unified_4class_v2/labels_all \
  --out_root data/datasets_ultra/unified_4class_v2 \
  --classes configs/classes.yaml \
  --write_dataset_yaml data/datasets_ultra/unified_4class_v2/dataset.yaml \
  --split_report data/datasets_ultra/unified_4class_v2/split_report.md \
  --val_ratio 0.1 \
  --seed 0 \
  --min_val_stairs 50 \
  --copy true
```

8. Visual sanity check:

```bash
python3 scripts/visualize_labels.py \
  --images_dir data/datasets_ultra/unified_4class_v2/images/val \
  --labels_dir data/datasets_ultra/unified_4class_v2/labels/val \
  --out_dir data/datasets_ultra/unified_4class_v2/viz_val \
  --max_n 50
```

9. Smoke train on `unified_4class_v2` (W&B optional):

```bash
# Optional: enable online W&B logging
export WANDB_API_KEY=<your_api_key>
wandb login

bash scripts/train_smoke_v2.sh
```

## Self-Data Enhancement Pipeline (M14-M18)

Run these in order on a new container:

```bash
# M14 bootstrap
bash scripts/bootstrap_env.sh --check
bash scripts/bootstrap_env.sh
python3 scripts/env_check.py

# M15 bag -> frames
python3 scripts/extract_selfdata_frames.py \
  --bag_dir data/raw_bags/<BAG_DIR> \
  --out_images data/self_data/frames/images_all \
  --index_csv data/self_data/frames/index.csv \
  --stride 5 \
  --max_frames 5000

# M16 SAM3 labels
python3 scripts/auto_annotate_sam3.py \
  --images data/self_data/frames/images_all \
  --labels data/self_data/frames/labels_all \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model weights/sam3.pt \
  --conf 0.25 \
  --preview_dir data/self_data/frames/previews_all \
  --max_images 200 \
  --log_json data/self_data/frames/m3_self_log.json

python3 scripts/auto_annotate_sam3.py \
  --images data/self_data/frames/images_all \
  --labels data/self_data/frames/labels_all \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --model weights/sam3.pt \
  --conf 0.25 \
  --preview_dir data/self_data/frames/previews_all \
  --log_json data/self_data/frames/m3_full_log.json

python3 scripts/selfdata_label_stats.py \
  --labels_dir data/self_data/frames/labels_all \
  --out_md logs/selfdata_label_stats.md \
  --out_json logs/selfdata_label_stats.json

# M17 merge + stairs-aware split
python3 tools/dataset_convert/merge_selfdata_into_unified.py \
  --unified_images data/datasets_ultra/unified_4class/images_all \
  --unified_labels data/datasets_ultra/unified_4class/labels_all \
  --self_images data/self_data/frames/images_all \
  --self_labels data/self_data/frames/labels_all \
  --out_root data/datasets_ultra/unified_4class_v2

python3 tools/dataset_convert/stratified_split_by_stairs.py \
  --images_all data/datasets_ultra/unified_4class_v2/images_all \
  --labels_all data/datasets_ultra/unified_4class_v2/labels_all \
  --out_root data/datasets_ultra/unified_4class_v2 \
  --classes configs/classes.yaml \
  --write_dataset_yaml data/datasets_ultra/unified_4class_v2/dataset.yaml \
  --split_report data/datasets_ultra/unified_4class_v2/split_report.md \
  --val_ratio 0.1 \
  --seed 0 \
  --min_val_stairs 50

# M18 smoke train
bash scripts/train_smoke_v2.sh
```

## Build unified_4class_v3 (SELF + KITTI only)

`unified_4class_v3` is designed for deployment domain relevance:

- Uses only self-collected bag+SAM3 data and KITTI-4class converted data.
- Explicitly excludes ADE20K from both train and val.
- Keeps fixed class order `0..3` unchanged.

Build + split + visualize:

```bash
python3 tools/dataset_convert/build_unified_v3_self_kitti.py \
  --out_root data/datasets_ultra/unified_4class_v3

python3 tools/dataset_convert/stratified_split_v3.py \
  --images_all data/datasets_ultra/unified_4class_v3/images_all \
  --labels_all data/datasets_ultra/unified_4class_v3/labels_all \
  --manifest_csv data/datasets_ultra/unified_4class_v3/manifest.csv \
  --out_root data/datasets_ultra/unified_4class_v3 \
  --classes configs/classes.yaml \
  --val_ratio 0.1 \
  --seed 0 \
  --copy true

python3 scripts/visualize_labels.py \
  --images_dir data/datasets_ultra/unified_4class_v3/images/val \
  --labels_dir data/datasets_ultra/unified_4class_v3/labels/val \
  --out_dir data/datasets_ultra/unified_4class_v3/viz_val \
  --max_n 80 \
  --classes configs/classes.yaml
```

Generated files:

- `data/datasets_ultra/unified_4class_v3/manifest.csv`
- `data/datasets_ultra/unified_4class_v3/dataset_stats.md`
- `data/datasets_ultra/unified_4class_v3/split_report.md`
- `data/datasets_ultra/unified_4class_v3/dataset.yaml`

Smoke train v3:

```bash
bash scripts/train_smoke_v3.sh
```

## Label quality filtering (SAM3 noise cleanup)

Use this to mine suspicious auto-labels (e.g. ceiling mislabeled as drivable, missing other_obstacle) before retraining:

```bash
python3 scripts/label_quality_filter.py \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_all \
  --out_dir reports/label_quality \
  --top_k 200 \
  --mid_k 200
```

Main rules and why they help:

- `drivable_top_area_ratio` catches drivable masks leaking into top-half regions (common ceiling/upper-wall false positives).
- Ramp exemption for R1: if the largest drivable connected-component touches near-bottom and reaches top-half with enough area, it is treated as ramp/uphill-like drivable and exempted from R1 high-risk penalty.
- `drivable_ratio` catches unrealistically huge drivable coverage across the whole image.
- `other_ratio` + `edge_density` catches missed `other_obstacle` labels when image texture/edges are rich but obstacle mask is near zero.

R1 ramp-exemption tuning (all available in CLI):

- `--ramp_cc_min_ratio` (default `0.05`): minimum largest drivable CC area ratio to consider ramp-like.
- `--ramp_bottom_y_ratio` (default `0.95`): CC must touch near-bottom rows.
- `--ramp_top_y_ratio` (default `0.50`): CC must reach top-half rows.

Outputs:

- `reports/label_quality/label_quality.csv` (full metrics table)
- `reports/label_quality/high_risk.txt` (top suspicious list)
- `reports/label_quality/mid_risk.txt` (random audit set)
- `reports/label_quality/clean.txt` (remaining samples)
- `reports/label_quality/summary.json` (rule trigger counts and threshold summary)
- `reports/label_quality/suspects/high|mid/*.jpg` (overlay review images)
- `reports/label_quality/suspects/ramp_exempted/*.jpg` (top ramp-exempted samples for manual verification)

Suggested manual review workflow:

1. Open `suspects/high` and mark each sample as `keep` / `drop` / `needs_relabel`.
2. Spot-check `suspects/mid` to estimate false-negative rate.
3. If quality is acceptable, export clean subset with `--export_clean --clean_out_dir ...` and use that folder for downstream merge/split/train.

Prompt note:

- `configs/prompts.yaml` now includes `ramp/slope/inclined floor/inclined ground/walkway` in `drivable_area` to improve SAM3 ramp coverage and reduce slope scenes being mislabeled as obstacles.

## Review Pack And Final Export

Build a full review pack (high/mid/clean all retained and traceable):

```bash
python3 scripts/build_review_pack.py \
  --filter_dir reports/label_quality_rampfix \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_all \
  --out_dir data/self_data/review_pack_rampfix
```

Render review overlays (every image if `--max_n 0`):

```bash
python3 scripts/render_review_overlays.py \
  --images_dir data/self_data/review_pack_rampfix/images_all \
  --labels_dir data/self_data/review_pack_rampfix/labels_all \
  --table_csv data/self_data/review_pack_rampfix/tables/review_table.csv \
  --out_dir data/self_data/review_pack_rampfix/overlays_all \
  --max_n 0
```

Manual review steps:

1. Browse `data/self_data/review_pack_rampfix/overlays_all`.
2. Edit `data/self_data/review_pack_rampfix/tables/review_table.csv`.
3. Fill `review_action` as `keep`, `drop`, or `relabel` (`needs_relabel` also supported).
4. Add optional comments in `review_note`.

Export final selected dataset:

```bash
python3 scripts/export_final_selected.py \
  --review_csv data/self_data/review_pack_rampfix/tables/review_table.csv \
  --review_root data/self_data/review_pack_rampfix \
  --out_keep data/self_data/final_selected \
  --out_relabel data/self_data/needs_relabel \
  --mode symlink
```

Default fallback when `review_action` is empty:

- `clean -> keep`
- `mid/high -> drop`

Notes:

- Review pack defaults to symlink mode to save disk; use `--copy` in `build_review_pack.py` for physical copies.
- Do not reorder class IDs (`0 drivable_area, 1 stairs, 2 guardrail, 3 wall_or_solid_obstacle`).

## V4 Pipeline (M25-M29)

Fixed class schema (no `other` training bucket):

- `0 drivable_area`
- `1 stairs`
- `2 guardrail`
- `3 wall_or_solid_obstacle`
- Background/unknown = unlabeled pixels.

M25 schema check:

```bash
python3 - << 'PY'
import yaml, json
c = yaml.safe_load(open('configs/classes.yaml', 'r', encoding='utf-8'))
p = yaml.safe_load(open('configs/prompts.yaml', 'r', encoding='utf-8'))
out = {
  'names': c['names'],
  'priority': c['priority'],
  'other_obstacle_present': 'other_obstacle' in p,
  'wall_prompt_count': len(p.get('wall_or_solid_obstacle', []))
}
open('logs/m25_schema_check.md', 'w', encoding='utf-8').write(
    '# M25 Schema Check\\n\\n' + '\\n'.join([f'- {k}: `{v}`' for k,v in out.items()]) + '\\n'
)
print(json.dumps(out, indent=2))
PY
```

M26 append wall labels (strong constraints):

```bash
# smoke 200
python3 scripts/append_wall_labels_from_sam3.py \
  --images_dir data/self_data/frames/images_all \
  --labels_sparse_dir data/self_data/frames/labels_sparse012 \
  --out_labels_dir data/self_data/frames/labels_v4 \
  --model weights/sam3.pt \
  --device 0 \
  --max_n 200 \
  --suspect_out reports/wall_append_suspects_200 \
  --stats_md logs/m26_wall_stats_200.md

# full
python3 scripts/append_wall_labels_from_sam3.py \
  --images_dir data/self_data/frames/images_all \
  --labels_sparse_dir data/self_data/frames/labels_sparse012 \
  --out_labels_dir data/self_data/frames/labels_v4 \
  --model weights/sam3.pt \
  --device 0 \
  --max_n 0 \
  --suspect_out reports/wall_append_suspects \
  --stats_md logs/m26_wall_stats.md

# visualize random 80
python3 scripts/visualize_labels.py \
  --classes configs/classes.yaml \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_v4 \
  --out_dir data/self_data/viz_v4_check \
  --max_n 80
```

M27 build unified v4 (SELF(v4)+KITTI only, ADE excluded):

```bash
python3 tools/dataset_convert/build_unified_v4_self_kitti.py \
  --classes configs/classes.yaml \
  --out_root data/datasets_ultra/unified_4class_v4 \
  --val_ratio 0.1 \
  --min_val_stairs 50 \
  --seed 0 \
  --copy true

python3 scripts/visualize_labels.py \
  --classes configs/classes.yaml \
  --images_dir data/datasets_ultra/unified_4class_v4/images/val \
  --labels_dir data/datasets_ultra/unified_4class_v4/labels/val \
  --out_dir data/datasets_ultra/unified_4class_v4/viz_val80 \
  --max_n 80
```

M28 smoke train v4:

```bash
bash scripts/train_smoke_v4.sh
```

M29 fullpack export + quality filter + GPU overlays:

```bash
python3 scripts/label_quality_filter.py \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_v4 \
  --out_dir reports/label_quality_v4_fullpack \
  --top_k 50 \
  --mid_k 50

python3 scripts/build_fullpack_v4.py \
  --images_dir data/self_data/frames/images_all \
  --labels_dir data/self_data/frames/labels_v4 \
  --filter_dir reports/label_quality_v4_fullpack \
  --out_dir data/self_data/dataset_v4_fullpack \
  --mode symlink

# GPU path validation
python3 scripts/render_fullpack_overlays_gpu.py \
  --fullpack_dir data/self_data/dataset_v4_fullpack \
  --max_n 200

# full overlays
python3 scripts/render_fullpack_overlays_gpu.py \
  --fullpack_dir data/self_data/dataset_v4_fullpack \
  --max_n 0
```

## Auto-label cleanup rules

When SAM3 text prompts produce sticky stairs, missing guardrail, or drivable top leakage, run
rule-based cleanup to generate a cleaned label set and before/after compare overlays.

Default auto-detected input (if `--images_dir/--labels_dir` are omitted):

- `data/self_data/dataset_v4_fullpack/images_all`
- `data/self_data/dataset_v4_fullpack/labels_all`

Output (default `--out_dir data/self_data/dataset_v4_fullpack_cleaned`):

- `images_all/` (symlink to source images)
- `labels_all/` (cleaned labels)
- `overlays_compare/` (left=before, right=after)
- `reports/cleanup_stats.json`
- `reports/cleanup_examples.md`

Quick acceptance on 50 images:

```bash
python3 scripts/clean_autolabels.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/dataset_v4_fullpack/labels_all \
  --out_dir data/self_data/dataset_v4_fullpack_cleaned \
  --max_n 50 \
  --render_compare
```

Full run:

```bash
python3 scripts/clean_autolabels.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/dataset_v4_fullpack/labels_all \
  --out_dir data/self_data/dataset_v4_fullpack_cleaned \
  --max_n 0 \
  --render_compare
```

Main rules:

- `R-A` stairs de-sticking: removes oversized/bottom-heavy stairs blobs.
- `R-B` guardrail slender recovery: reclaims slender structures from stairs to guardrail.
- `R-C` drivable top leak removal: removes non-ramp drivable leakage on upper region.
- Ramp exemption enabled via largest drivable connected-component checks.

Tuning suggestions:

- If stairs is still too sticky: decrease `--stairs_max_area_ratio` and `--stairs_bottom_touch_ratio`.
- If guardrail is still missing: decrease `--guardrail_min_aspect` slightly (e.g. `2.6`), or increase `--guardrail_max_area_ratio`.
- If drivable top leak remains: decrease `--drivable_top_area_thr`.
- If valid ramps are over-cleaned: increase `--ramp_cc_min_ratio` or relax `--ramp_top_y_ratio`.

Formal training on `unified_4class_v3`:

```bash
# 80 epochs
yolo task=segment mode=train \
  model=yolo26n-seg.pt \
  data=data/datasets_ultra/unified_4class_v3/dataset.yaml \
  imgsz=640 \
  epochs=80 \
  batch=16 \
  device=0 \
  project=wheelchair_stairs_seg \
  name=unified4class_v3_e80

# 100 epochs
yolo task=segment mode=train \
  model=yolo26n-seg.pt \
  data=data/datasets_ultra/unified_4class_v3/dataset.yaml \
  imgsz=640 \
  epochs=100 \
  batch=16 \
  device=0 \
  project=wheelchair_stairs_seg \
  name=unified4class_v3_e100
```

Optional W&B logging:

```bash
export WANDB_API_KEY=<your_api_key>
wandb login
```

With `wandb` installed and login complete, Ultralytics will log runs automatically.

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
