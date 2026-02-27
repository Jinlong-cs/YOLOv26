#!/usr/bin/env python3
"""Merge converted ADE20K/KITTI datasets into unified 4-class dataset."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from common import IMAGE_EXTS, ensure_clean_dir, list_files, str2bool, write_label_file


DATASETS = {
    "ade20k": "data/datasets_ultra/ade20k_4class",
    "kitti": "data/datasets_ultra/kitti_4class",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge converted datasets into unified Ultralytics YOLO-seg layout.")
    parser.add_argument("--ade_root", default=DATASETS["ade20k"], help="Converted ADE20K root")
    parser.add_argument("--kitti_root", default=DATASETS["kitti"], help="Converted KITTI root")
    parser.add_argument("--out_root", default="data/datasets_ultra/unified_4class", help="Unified output root")
    parser.add_argument("--manifest_csv", default="", help="Merged manifest CSV path (default: <out_root>/merged_manifest.csv)")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation ratio")
    parser.add_argument("--seed", type=int, default=0, help="Split seed")
    parser.add_argument("--copy", default="true", help="copy=true/false for split script")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config for dataset.yaml")
    parser.add_argument("--clean", action="store_true", help="Clean existing merged images/labels before merge")
    return parser.parse_args()


def gather_pairs(root: Path) -> list[tuple[Path, Path]]:
    imgs = list_files(root / "images_all", IMAGE_EXTS)
    pairs: list[tuple[Path, Path]] = []
    for img in imgs:
        lbl = root / "labels_all" / f"{img.stem}.txt"
        pairs.append((img, lbl))
    return pairs


def unique_name(existing: set[str], candidate: str) -> str:
    if candidate not in existing:
        existing.add(candidate)
        return candidate
    stem, suffix = candidate.rsplit(".", 1)
    i = 1
    while True:
        n = f"{stem}_{i}.{suffix}"
        if n not in existing:
            existing.add(n)
            return n
        i += 1


def main() -> int:
    args = parse_args()
    out_root = Path(args.out_root)
    images_out = out_root / "images_all"
    labels_out = out_root / "labels_all"

    ensure_clean_dir(images_out, IMAGE_EXTS if args.clean else None)
    ensure_clean_dir(labels_out, {".txt"} if args.clean else None)

    manifest_path = Path(args.manifest_csv) if args.manifest_csv else (out_root / "merged_manifest.csv")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    source_roots = {
        "ade20k": Path(args.ade_root),
        "kitti": Path(args.kitti_root),
    }

    total_written = 0
    existing_names: set[str] = set()

    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["origin", "src_image", "src_label", "new_image", "new_label"])

        for source_name, source_root in source_roots.items():
            pairs = gather_pairs(source_root)
            for src_img, src_lbl in pairs:
                new_image_name = unique_name(existing_names, f"{source_name}_{src_img.name}")
                new_label_name = f"{Path(new_image_name).stem}.txt"

                dst_img = images_out / new_image_name
                dst_lbl = labels_out / new_label_name

                dst_img.write_bytes(src_img.read_bytes())
                if src_lbl.exists():
                    dst_lbl.write_bytes(src_lbl.read_bytes())
                else:
                    # Keep pair completeness; create empty label file if source is missing.
                    write_label_file(dst_lbl, [])

                writer.writerow([source_name, str(src_img), str(src_lbl), dst_img.name, dst_lbl.name])
                total_written += 1

    print(f"[INFO] merged samples: {total_written}")
    print(f"[INFO] merged images dir: {images_out}")
    print(f"[INFO] merged labels dir: {labels_out}")
    print(f"[INFO] manifest: {manifest_path}")

    split_cmd = [
        sys.executable,
        "scripts/split_train_val.py",
        "--images_all",
        str(images_out),
        "--labels_all",
        str(labels_out),
        "--out_root",
        str(out_root),
        "--val_ratio",
        str(args.val_ratio),
        "--seed",
        str(args.seed),
        "--copy",
        "true" if str2bool(args.copy) else "false",
        "--write_dataset_yaml",
        str(out_root / "dataset.yaml"),
        "--classes",
        str(args.classes),
    ]
    print("[INFO] running split script:")
    print("       " + " ".join(split_cmd))
    rc = subprocess.run(split_cmd, check=False).returncode
    if rc != 0:
        print(f"[ERROR] split_train_val.py failed with code {rc}")
        return rc

    print(f"[INFO] unified dataset yaml: {out_root / 'dataset.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
