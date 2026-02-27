#!/usr/bin/env python3
"""Preprocess calibration images into float32 rgbchw blobs for hb_mapper."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.preprocess import preprocess_bgr_to_tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess calibration list for RDK X5 PTQ")
    parser.add_argument("--list_file", required=True, help="Text file with one image path per line")
    parser.add_argument("--out_dir", required=True, help="Output directory for .rgbchw blobs")
    parser.add_argument("--img_w", type=int, default=640, help="Target width")
    parser.add_argument("--img_h", type=int, default=352, help="Target height")
    parser.add_argument("--letterbox", action="store_true", help="Debug only")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    list_file = Path(args.list_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not list_file.exists():
        print(f"[ERROR] list_file not found: {list_file}")
        return 2

    paths = [Path(x.strip()) for x in list_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not paths:
        print(f"[ERROR] Empty list file: {list_file}")
        return 2

    generated = []
    for idx, img_path in enumerate(paths):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Failed to read: {img_path}")
            continue

        tensor, _ = preprocess_bgr_to_tensor(
            img,
            w=args.img_w,
            h=args.img_h,
            letterbox=args.letterbox,
            bgr_to_rgb=True,
        )
        out_blob = out_dir / f"{idx:06d}_{img_path.stem}.rgbchw"
        tensor.tofile(out_blob)
        generated.append(str(out_blob.resolve()))

    if not generated:
        print("[ERROR] No calibration blobs generated")
        return 1

    list_out = out_dir / "calibration_data_list.txt"
    list_out.write_text("\n".join(generated) + "\n", encoding="utf-8")

    print(f"[INFO] Generated blobs: {len(generated)}")
    print(f"[INFO] Blob directory: {out_dir}")
    print(f"[INFO] Blob list: {list_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
