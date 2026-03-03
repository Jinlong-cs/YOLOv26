# Interactive SAM3 Labeler

`tools/interactive_labeler/app.py` provides a local/container web UI for manual/semi-auto annotation with SAM3 prompts.

## Features

- Prompt types:
  - positive points (multiple)
  - negative points (multiple)
  - box prompt (two clicks: top-left and bottom-right)
- Class selection (fixed IDs):
  - `0 drivable_area`
  - `1 stairs`
  - `2 guardrail`
  - `3 wall_or_solid_obstacle`
- Iterative refinement:
  - add prompts -> run SAM3 -> inspect candidate -> accept as polygon
- Label editing:
  - load existing `labels_all/<stem>.txt`
  - undo last line
  - delete selected line by label-line index
- Queue workflow:
  - optional queue file (one filename/stem per line)
  - Next / Prev navigation
  - Mark Done / Skip writes `done.csv`
- Quality aids:
  - candidate mask pixel ratio
  - per-class overlay ratio
  - optional top-half line

## Install

```bash
pip install -U gradio opencv-python-headless numpy pyyaml tqdm
```

## Launch

```bash
python3 tools/interactive_labeler/app.py --host 0.0.0.0 --port 7860
```

Optional arguments:

```bash
python3 tools/interactive_labeler/app.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/manual_labels/labels_all \
  --queue_file reports/label_quality_v4_fullpack/high_risk.txt \
  --weights weights/sam3.pt
```

Open browser:

- local: `http://127.0.0.1:7860`
- container: expose `7860` and visit `http://<host-ip>:7860`

## Self-test

Runs one-shot verification:

1. auto-load first image
2. run SAM3 with default box
3. save one polygon label
4. call `scripts/visualize_labels.py` to render overlay

```bash
python3 tools/interactive_labeler/app.py --self_test
```

Outputs go to `data/self_data/manual_labels/self_test_tmp/`.

## Recommended annotation order

1. `stairs` (class 1) first, because it is highest-priority class.
2. `drivable_area` (class 0) second.
3. `guardrail` (class 2) and `wall_or_solid_obstacle` (class 3) after major geometry is stable.

## Export manual dataset

```bash
python3 scripts/export_manual_dataset.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/manual_labels/labels_all \
  --out_root data/self_data/manual_dataset_v1 \
  --mode symlink
```

- Writes split dataset and `dataset.yaml`.
- Validation split enforces stairs coverage (`min_val_stairs`, default 50 when possible).
- Writes `split_report.md` and `viz_val/` overlays.

## Render overlays for manual labels

```bash
python3 scripts/render_manual_overlays.py \
  --images_dir data/self_data/dataset_v4_fullpack/images_all \
  --labels_dir data/self_data/manual_labels/labels_all \
  --out_dir data/self_data/manual_labels/overlays_all
```
