# YOLOv26 Segmentation Pipeline (ROS2 -> SAM3 -> YOLO)

This repository provides an end-to-end segmentation data pipeline:

1. Extract RGB frames from ROS2 bag files.
2. Auto-label masks with Ultralytics SAM3 using multi-text prompts in one call per image.
3. Export Ultralytics YOLO segmentation polygon labels.
4. Split train/val and generate `dataset.yaml`.
5. Visualize labels for sanity checks.
6. Run YOLO segmentation smoke training.

## Fixed Class Contract (Do Not Reorder)

Class order is fixed and must stay append-only:

- `0`: `drivable_area`
- `1`: `stairs`
- `2`: `guardrail` (fence/railing/handrail included)
- `3`: `other_obstacle` (bucket class for all other obstacles)

Pixel overlap priority (high -> low):

- `stairs > other_obstacle > guardrail > drivable_area`
- `priority: [1,3,2,0]`

Important: never reorder existing class names. Only append new classes in the future.

## Vast.ai Notes

- Recommended base: Ubuntu 22.04 container.
- Install ROS2 Humble in-container for rosbag extraction.
- Keep extraction/labeling at native RGB resolution (expected `640x352`) with no resizing.

## Install

```bash
pip install -U ultralytics opencv-python numpy pyyaml tqdm
```

If SAM3 raises CLIP conflicts:

```bash
pip uninstall -y clip
pip install -U git+https://github.com/ultralytics/CLIP.git
```

## Configs

- Class and priority: `configs/classes.yaml`
- Prompt groups: `configs/prompts.yaml`
- Parking logic knobs: `configs/parking_logic.yaml`

Prompts are editable in `configs/prompts.yaml` without code changes.

## End-to-End Commands (M0 Placeholders)

```bash
python scripts/env_check.py
python scripts/self_test_make_dummy_dataset.py
python scripts/extract_rosbag_frames.py --help
python scripts/auto_annotate_sam3.py --help
python scripts/split_train_val.py --help
python scripts/visualize_labels.py --help
```

These are scaffold commands in M0 and are finalized in later milestones.
