# Calibration Pack Prep (No Horizon Toolchain Required)

This folder prepares calibration inputs for later PTQ/compile on RDK X5 environments.

## Contract

- Fixed resize: `640x352` (W x H), direct resize (no letterbox)
- Source image read: OpenCV BGR
- Pack outputs:
  - resized images under `artifacts/calibration/images/`
  - `calib_list.txt` (one relative image path per line)
  - `calib_manifest.csv` mapping new name to original path

Optional:

- `--write_nv12 true` creates NV12 binaries under `artifacts/calibration/nv12/`
  and `calib_list_nv12.txt`.

## Command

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
