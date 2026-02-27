#!/usr/bin/env python3
"""Discover KITTI Semantic folder structure and label characteristics."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from common import (
    IMAGE_EXTS,
    append_markdown_section,
    detect_kitti_semantic_root,
    list_files,
    probe_image_size_stats,
    sample_paths,
    write_lines,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Discover KITTI Semantic dataset structure and formats.")
    parser.add_argument("--raw_root", default="", help="Path to KITTI Semantic root. Auto-detected if omitted.")
    parser.add_argument("--search_roots", nargs="*", default=["/workspace", "/mnt"], help="Search roots")
    parser.add_argument("--report", default="logs/dataset_discovery_report.md", help="Markdown report path")
    parser.add_argument("--samples_txt", default="logs/kitti_samples.txt", help="Samples list output")
    parser.add_argument("--max_size_samples", type=int, default=500, help="Max images for size stats")
    return parser.parse_args()


def find_root(args: argparse.Namespace) -> Path | None:
    if args.raw_root:
        p = Path(args.raw_root)
        return p if p.exists() else None
    return detect_kitti_semantic_root([Path(x) for x in args.search_roots])


def detect_semantic_format(files: list[Path]) -> tuple[str, str]:
    if not files:
        return "unknown", "No semantic label files found"
    mask = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
    if mask is None:
        return "unknown", f"Failed reading {files[0]}"
    if mask.ndim == 2:
        uniq = np.unique(mask)
        return (
            "index_png",
            f"single-channel class-id PNG (dtype={mask.dtype}, unique_count={len(uniq)}, max={int(uniq.max())})",
        )
    if mask.ndim == 3:
        return "color_png", f"3-channel PNG (dtype={mask.dtype})"
    return "unknown", f"Unexpected shape={mask.shape}, dtype={mask.dtype}"


def parse_label_names(labels_py: Path) -> list[tuple[int, str]]:
    if not labels_py.exists():
        return []
    rows: list[tuple[int, str]] = []
    pattern = re.compile(r"Label\(\s*'([^']+)'\s*,\s*(-?\d+)\s*,")
    for line in labels_py.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pattern.search(line)
        if not m:
            continue
        name = m.group(1).strip()
        raw_id = int(m.group(2))
        rows.append((raw_id, name))
    return rows


def main() -> int:
    args = parse_args()
    root = find_root(args)
    if root is None:
        print("[ERROR] KITTI Semantic root not found. Use --raw_root.")
        return 2

    image_train = list_files(root / "data_semantics" / "training" / "image_2", IMAGE_EXTS)
    image_test = list_files(root / "data_semantics" / "testing" / "image_2", IMAGE_EXTS)
    semantic_train = list_files(root / "data_semantics" / "training" / "semantic", {".png"})
    semantic_rgb_train = list_files(root / "data_semantics" / "training" / "semantic_rgb", {".png"})
    instance_train = list_files(root / "data_semantics" / "training" / "instance", {".png"})

    size_stats_train = probe_image_size_stats(image_train, max_samples=args.max_size_samples)
    sem_type, sem_desc = detect_semantic_format(semantic_train)

    labels_py = root / "devkit_semantics" / "devkit" / "helpers" / "labels.py"
    labels_rows = parse_label_names(labels_py)

    sample_imgs = sample_paths(image_train, n=5, seed=0)
    write_lines(Path(args.samples_txt), [str(p) for p in sample_imgs])

    lines = [
        f"- Raw root: `{root}`",
        f"- Train images: {len(image_train)}",
        f"- Test images: {len(image_test)}",
        f"- Train semantic labels: {len(semantic_train)}",
        f"- Train semantic_rgb labels: {len(semantic_rgb_train)}",
        f"- Train instance labels: {len(instance_train)}",
        f"- Semantic label format: `{sem_type}` ({sem_desc})",
        f"- Label definition file exists: `{labels_py.exists()}` ({labels_py})",
        f"- Parsed label rows from labels.py: {len(labels_rows)}",
        f"- Size stats (train images): {size_stats_train}",
        "- Example train image paths:",
    ] + [f"  - `{p}`" for p in sample_imgs]

    append_markdown_section(Path(args.report), "KITTI Semantic Discovery", lines)

    print("[KITTI Semantic] Discovery summary")
    for ln in lines:
        print(ln)
    if not labels_py.exists():
        print("[WARN] labels.py missing; class-id interpretation may need manual mapping.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
