# unified_4class_v3 training entry notes

## Recommended baseline

- model: `yolo26n-seg.pt`
- dataset: `data/datasets_ultra/unified_4class_v3/dataset.yaml`
- imgsz: `640`
- epochs: `80` or `100`
- batch: start with `16` on 24GB GPU, fallback to `8` if OOM
- device: `0`
- project/name:
  - `wheelchair_stairs_seg/unified4class_v3_e80`
  - `wheelchair_stairs_seg/unified4class_v3_e100`

## Practical knobs

- `patience=40` for early stopping on longer runs.
- keep deterministic defaults enabled for reproducibility.
- if stairs recall stays low after ~20 epochs, prioritize more self stairs data and prompt refinements before pushing epochs higher.

## Quick validation command (2 epochs)

```bash
yolo task=segment mode=train \
  model=yolo26n-seg.pt \
  data=data/datasets_ultra/unified_4class_v3/dataset.yaml \
  imgsz=640 \
  epochs=2 \
  batch=8 \
  device=0 \
  project=wheelchair_stairs_seg \
  name=unified4class_v3_e2_verify
```

## W&B (optional)

```bash
export WANDB_API_KEY=<your_api_key>
wandb login
```

Then rerun train command; Ultralytics will stream metrics and artifacts to W&B.

## Validation status

- 2-epoch entry check completed successfully:
  - run_dir: `runs/segment/wheelchair_stairs_seg/unified4class_v3_e2_verify`
  - confirms v3 training entry is runnable in current container.
