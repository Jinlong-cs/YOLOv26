# YOLOv26 Milestone 0

Scaffold for a 4-class segmentation pipeline with ROS2 bag frame extraction, SAM3 auto-annotation, dataset split, and YOLO training.

## Class Contract (Must Stay Stable)

Ultralytics `names` order:

- `0`: `drivable_area`
- `1`: `stairs`
- `2`: `guardrail` (includes fence/railing/handrail)
- `3`: `other_obstacle` (bucket class for non-drivable obstacles)

Overlap priority for pixel-level conflicts: `stairs > other_obstacle > guardrail > drivable_area`  
Priority list: `[1,3,2,0]`

Warning: **NEVER reorder class names. Only append new classes later.**

## Prompt Source of Truth

All prompt edits happen in `configs/prompts.yaml`. No code changes are needed for prompt updates.

## Environment

Suggested Vast.ai container:

- Ubuntu 22.04 base
- PyTorch CUDA runtime image
- Install ROS2 Humble in-container

Install Python dependencies:

```bash
pip install -U ultralytics opencv-python numpy pyyaml tqdm
```

If SAM3 import fails due to `clip` conflicts:

```bash
pip uninstall -y clip
pip install -U git+https://github.com/ultralytics/CLIP.git
```

## End-to-End Steps

1. Environment check

```bash
python3 scripts/env_check.py
```

2. Extract RGB JPG frames from ROS2 bag (keep native `640x352`, no resize)

```bash
python3 scripts/extract_rosbag_frames.py \
  --bag data/raw_bags/<bag_dir> \
  --topic /camera/image_rect_color \
  --output-dir data/frames
```

3. Auto-annotate with SAM3 multi-prompts (B approach)

```bash
python3 scripts/auto_annotate_sam3.py \
  --frames-dir data/frames \
  --classes configs/classes.yaml \
  --prompts configs/prompts.yaml \
  --output-dir data/labels
```

4. Split train/val and create `dataset.yaml`

```bash
python3 scripts/split_train_val.py \
  --frames-dir data/frames \
  --labels-dir data/labels \
  --output-dir data/dataset \
  --classes configs/classes.yaml
```

5. Train YOLOv26 segmentation

```bash
yolo segment train \
  data=data/dataset/dataset.yaml \
  model=yolo11n-seg.pt \
  imgsz=640 \
  epochs=100
```

6. Visualize labels

```bash
python3 scripts/visualize_labels.py \
  --images-dir data/dataset/images/val \
  --labels-dir data/dataset/labels/val \
  --output-dir data/viz \
  --classes configs/classes.yaml
```

## Repository Layout

```text
configs/
  classes.yaml
  prompts.yaml
  parking_logic.yaml
scripts/
  env_check.py
  extract_rosbag_frames.py
  auto_annotate_sam3.py
  split_train_val.py
  visualize_labels.py
data/
  raw_bags/.gitkeep
  frames/.gitkeep
README.md
requirements.txt
```
