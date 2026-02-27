#!/usr/bin/env python3
"""Discover ADE20K folder structure and annotation characteristics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from common import (
    IMAGE_EXTS,
    append_markdown_section,
    detect_ade20k_root,
    list_files,
    probe_image_size_stats,
    sample_paths,
    write_lines,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover ADE20K dataset structure and formats.")
    parser.add_argument("--raw_root", default="", help="Path to ADE20K root. Auto-detected if omitted.")
    parser.add_argument("--search_roots", nargs="*", default=["/workspace", "/mnt"], help="Search roots")
    parser.add_argument("--report", default="logs/dataset_discovery_report.md", help="Markdown report path")
    parser.add_argument("--samples_txt", default="logs/ade20k_samples.txt", help="Samples list output")
    parser.add_argument(
        "--class_csv",
        default="logs/ade20k_class_list.csv",
        help="Output CSV for ADE20K class list (id,name)",
    )
    parser.add_argument("--max_size_samples", type=int, default=500, help="Max images for size stats")
    return parser.parse_args()


def find_root(args: argparse.Namespace) -> Path | None:
    if args.raw_root:
        p = Path(args.raw_root)
        return p if p.exists() else None
    return detect_ade20k_root([Path(x) for x in args.search_roots])


def parse_objectinfo(path: Path) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    if not path.exists():
        return rows
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines[1:]:
        cols = line.strip().split("\t")
        if len(cols) < 5:
            continue
        try:
            idx = int(cols[0])
        except ValueError:
            continue
        name = cols[4].strip()
        rows.append((idx, name))
    return rows


def detect_mask_format(ann_files: list[Path]) -> tuple[str, str]:
    if not ann_files:
        return "unknown", "No annotation files found"
    sample = ann_files[0]
    mask = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return "unknown", f"Failed to read {sample}"
    if mask.ndim == 2:
        uniq = np.unique(mask)
        desc = f"single-channel index PNG (dtype={mask.dtype}, unique_count={len(uniq)}, max={int(uniq.max())})"
        return "index_png", desc
    if mask.ndim == 3 and mask.shape[2] == 3:
        return "color_png", f"3-channel PNG (dtype={mask.dtype})"
    return "unknown", f"Unexpected mask shape {mask.shape} dtype={mask.dtype}"


def main() -> int:
    args = parse_args()
    root = find_root(args)
    if root is None:
        print("[ERROR] ADE20K root not found. Use --raw_root.")
        return 2

    images_train = list_files(root / "images" / "training", IMAGE_EXTS)
    images_val = list_files(root / "images" / "validation", IMAGE_EXTS)
    anns_train = list_files(root / "annotations" / "training", {".png"})
    anns_val = list_files(root / "annotations" / "validation", {".png"})

    size_stats_train = probe_image_size_stats(images_train, max_samples=args.max_size_samples)
    size_stats_val = probe_image_size_stats(images_val, max_samples=args.max_size_samples)

    mask_type, mask_desc = detect_mask_format(anns_train)

    object_info = root / "objectInfo150.txt"
    class_rows = parse_objectinfo(object_info)
    if class_rows:
        with Path(args.class_csv).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "name"])
            writer.writerows(class_rows)

    sample_imgs = sample_paths(images_train, n=5, seed=0)
    sample_lines = [str(p) for p in sample_imgs]
    write_lines(Path(args.samples_txt), sample_lines)

    lines = [
        f"- Raw root: `{root}`",
        f"- Train images: {len(images_train)}",
        f"- Val images: {len(images_val)}",
        f"- Train annotations: {len(anns_train)}",
        f"- Val annotations: {len(anns_val)}",
        f"- Annotation format: `{mask_type}` ({mask_desc})",
        f"- Class-name file exists: `{object_info.exists()}` ({object_info})",
        f"- Class rows parsed: {len(class_rows)}",
        f"- Size stats (train): {size_stats_train}",
        f"- Size stats (val): {size_stats_val}",
        "- Example train image paths:",
    ] + [f"  - `{p}`" for p in sample_imgs]

    append_markdown_section(Path(args.report), "ADE20K Discovery", lines)

    print("[ADE20K] Discovery summary")
    for ln in lines:
        print(ln)
    if not object_info.exists():
        print("[WARN] objectInfo150.txt not found; mapping by class names may require manual lookup.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
