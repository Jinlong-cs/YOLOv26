#!/usr/bin/env python3
"""Merge existing unified dataset and self-data labels into unified_4class_v2 images_all/labels_all."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge unified_4class and self-data into unified_4class_v2 images_all/labels_all."
    )
    parser.add_argument(
        "--unified_images",
        default="data/datasets_ultra/unified_4class/images_all",
        help="Existing unified images_all directory",
    )
    parser.add_argument(
        "--unified_labels",
        default="data/datasets_ultra/unified_4class/labels_all",
        help="Existing unified labels_all directory",
    )
    parser.add_argument(
        "--self_images",
        default="data/self_data/frames/images_all",
        help="Self-data images_all directory",
    )
    parser.add_argument(
        "--self_labels",
        default="data/self_data/frames/labels_all",
        help="Self-data labels_all directory",
    )
    parser.add_argument(
        "--out_root",
        default="data/datasets_ultra/unified_4class_v2",
        help="Output dataset root for merged images_all/labels_all",
    )
    parser.add_argument(
        "--manifest_csv",
        default="",
        help="Optional manifest path (default: <out_root>/manifest.csv)",
    )
    parser.add_argument(
        "--self_prefix",
        default="self_",
        help="Prefix to avoid filename collisions for self-data files",
    )
    return parser.parse_args()


def collect_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        pairs.append((img_path, lbl_path))
    return pairs


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_")


def copy_pair(img_src: Path, lbl_src: Path, img_dst: Path, lbl_dst: Path) -> None:
    shutil.copy2(img_src, img_dst)
    shutil.copy2(lbl_src, lbl_dst)


def main() -> int:
    args = parse_args()
    unified_images = Path(args.unified_images)
    unified_labels = Path(args.unified_labels)
    self_images = Path(args.self_images)
    self_labels = Path(args.self_labels)
    out_root = Path(args.out_root)
    out_images = out_root / "images_all"
    out_labels = out_root / "labels_all"
    manifest_path = Path(args.manifest_csv) if args.manifest_csv else (out_root / "manifest.csv")

    for p in [unified_images, unified_labels, self_images, self_labels]:
        if not p.exists():
            print(f"[ERROR] required path not found: {p}")
            return 2

    unified_pairs = collect_pairs(unified_images, unified_labels)
    self_pairs = collect_pairs(self_images, self_labels)
    if not unified_pairs:
        print(f"[ERROR] no pairs found in unified source: {unified_images}")
        return 2
    if not self_pairs:
        print(f"[ERROR] no pairs found in self source: {self_images}")
        return 2

    ensure_empty_dir(out_images)
    ensure_empty_dir(out_labels)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    taken_stems: set[str] = set()
    copied_unified = 0
    copied_self = 0

    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["new_name", "source", "original_path"])

        for img_src, lbl_src in unified_pairs:
            stem = safe_name(img_src.stem)
            if stem in taken_stems:
                suffix = 1
                while f"{stem}_{suffix}" in taken_stems:
                    suffix += 1
                stem = f"{stem}_{suffix}"
            taken_stems.add(stem)
            new_img_name = f"{stem}{img_src.suffix.lower()}"
            copy_pair(img_src, lbl_src, out_images / new_img_name, out_labels / f"{stem}.txt")
            writer.writerow([new_img_name, "unified", str(img_src)])
            copied_unified += 1

        for img_src, lbl_src in self_pairs:
            base_stem = safe_name(img_src.stem)
            stem = f"{args.self_prefix}{base_stem}"
            if stem in taken_stems:
                suffix = 1
                while f"{stem}_{suffix}" in taken_stems:
                    suffix += 1
                stem = f"{stem}_{suffix}"
            taken_stems.add(stem)
            new_img_name = f"{stem}{img_src.suffix.lower()}"
            copy_pair(img_src, lbl_src, out_images / new_img_name, out_labels / f"{stem}.txt")
            writer.writerow([new_img_name, "self", str(img_src)])
            copied_self += 1

    print(f"[INFO] unified pairs copied: {copied_unified}")
    print(f"[INFO] self-data pairs copied: {copied_self}")
    print(f"[INFO] merged total: {copied_unified + copied_self}")
    print(f"[INFO] out_images: {out_images}")
    print(f"[INFO] out_labels: {out_labels}")
    print(f"[INFO] manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
