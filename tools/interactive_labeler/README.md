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
  - no queue file: auto natural-sort by filename
  - Next / Prev navigation
  - Mark Done / Skip writes `done.csv`
- Speed-up #1: copy previous frame labels:
  - `Copy Prev Labels (overwrite)`
  - `Copy Prev Labels (append)`
  - overwrite has force safety switch
- Speed-up #2: auto suggest points:
  - `Suggest Points`
  - `Apply Suggestions to Prompts`
  - `Clear Suggestions`
  - suggestion points are only prompts, never directly saved as labels

## Install

```bash
pip install -U gradio opencv-python-headless numpy pyyaml tqdm
```

## Launch

```bash
python3 tools/interactive_labeler/app.py --host 0.0.0.0 --port 7860
```

Optional with queue and suggestion model:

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

## Browser Access (container / remote)

- local browser: `http://127.0.0.1:7860`
- container host IP: `http://<host-ip>:7860`
- SSH port forwarding:

```bash
ssh -L 7860:127.0.0.1:7860 <user>@<remote-host>
```

Then open `http://127.0.0.1:7860` in local browser.

## New speed-up workflow

### Copy Prev Labels

1. Move to next frame in queue.
2. Click `Copy Prev Labels (overwrite)` for near-duplicate adjacent frame.
3. If current label exists, enable force checkbox, then click overwrite again.
4. Micro-adjust with points/box and re-run SAM3 as needed.

### Auto Suggest Points

1. Select target class.
2. Click `Suggest Points`.
3. Check suggested green/red points on image and counts in info panel.
4. Click `Apply Suggestions to Prompts`.
5. Click `Run SAM3` and then `Accept Mask -> Save Instance`.

Suggestion backend priority:

1. `--suggest_pt` YOLO-seg model (if provided)
2. fallback SAM3 semantic prompt mask (`configs/prompts.yaml`) for selected class

## Self-test

Runs one-shot verification:

1. first image: default box -> SAM3 -> save polygon label
2. move to second image -> copy-prev overwrite -> verify second label exists
3. if `--suggest_pt` provided, run suggestion path and print pos/neg counts

```bash
python3 tools/interactive_labeler/app.py --host 0.0.0.0 --port 7860 --self_test
python3 tools/interactive_labeler/app.py --self_test --suggest_pt artifacts/export/best.pt
```

Outputs go to `data/self_data/manual_labels/self_test_tmp/`.

## Common issues

- `suggest_pt not found`: check path and mount volume inside container.
- no GPU: tool still runs; set `--device cpu` explicitly if needed.
- suggest inference slow: reduce image load, lower `suggest_max_det`, or use a smaller model.
- no suggestion mask: message `No suggestion from model`; add manual points/box and continue.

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
