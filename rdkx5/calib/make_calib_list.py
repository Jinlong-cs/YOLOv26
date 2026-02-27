#!/usr/bin/env python3
"""Create deterministic calibration image subset and list file."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create calibration image list for RDK X5 PTQ")
    parser.add_argument("--images_dir", required=True, help="Source images directory")
    parser.add_argument("--n", type=int, default=50, help="Number of images to sample")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--copy_images", default="true", choices=["true", "false"], help="Copy sampled images")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def main() -> int:
    args = parse_args()
    src_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_images_dir = out_dir / "images"
    copy_images = args.copy_images.lower() == "true"

    if not src_dir.exists():
        print(f"[ERROR] images_dir not found: {src_dir}")
        return 2

    images = list_images(src_dir)
    if not images:
        print(f"[ERROR] No images found in: {src_dir}")
        return 2

    rng = random.Random(args.seed)
    n = len(images) if args.n <= 0 else min(args.n, len(images))
    selected = list(images) if n == len(images) else rng.sample(images, n)
    selected = sorted(selected)

    out_dir.mkdir(parents=True, exist_ok=True)
    if copy_images:
        out_images_dir.mkdir(parents=True, exist_ok=True)

    list_path = out_dir / "calib_list.txt"
    manifest_path = out_dir / "calib_manifest.csv"

    with list_path.open("w", encoding="utf-8") as f_list, manifest_path.open(
        "w", encoding="utf-8", newline=""
    ) as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["index", "src_path", "copied_path"])
        for idx, src in enumerate(selected):
            copied_path = ""
            if copy_images:
                dst_name = f"{idx:06d}_{src.name}"
                dst = out_images_dir / dst_name
                shutil.copy2(src, dst)
                copied_path = str(dst.resolve())
                f_list.write(f"{copied_path}\n")
            else:
                f_list.write(f"{str(src.resolve())}\n")
            writer.writerow([idx, str(src.resolve()), copied_path])

    print(f"[INFO] Source images: {len(images)}")
    print(f"[INFO] Selected images: {len(selected)}")
    print(f"[INFO] Calibration list: {list_path}")
    print(f"[INFO] Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
