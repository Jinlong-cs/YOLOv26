#!/usr/bin/env python3
"""Sanity checks for YOLO segmentation datasets with preview rendering."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from common import IMAGE_EXTS, append_markdown_section, list_files


PALETTE = [
    (60, 180, 75),
    (75, 25, 230),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check YOLO-seg labels and render sample overlays.")
    parser.add_argument("--images_dir", required=True, help="Images directory")
    parser.add_argument("--labels_dir", required=True, help="Labels directory")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config path")
    parser.add_argument("--viz_dir", default="data/datasets_ultra/unified_4class/viz_samples", help="Visualization output")
    parser.add_argument("--num_viz", type=int, default=20, help="Number of random overlays to render")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--report", default="logs/dataset_convert_report.md", help="Markdown report path")
    parser.add_argument("--strict", action="store_true", help="Return non-zero if issues are found")
    return parser.parse_args()


def load_names(path: Path) -> dict[int, str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("names", {})
    names = {int(k): str(v) for k, v in raw.items()}
    return dict(sorted(names.items()))


def polygon_area_norm(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def parse_label_line(line: str) -> tuple[int, np.ndarray] | None:
    parts = line.strip().split()
    if not parts:
        return None
    if len(parts) < 7:
        return None
    if (len(parts) - 1) % 2 != 0:
        return None
    try:
        cid = int(float(parts[0]))
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
    except ValueError:
        return None
    pts = coords.reshape(-1, 2)
    if pts.shape[0] < 3:
        return None
    return cid, pts


def render_preview(image_path: Path, label_path: Path, names: dict[int, str], out_path: Path) -> bool:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return False
    overlay = image.copy()
    h, w = image.shape[:2]

    lines = label_path.read_text(encoding="utf-8").splitlines() if label_path.exists() else []
    for line in lines:
        parsed = parse_label_line(line)
        if parsed is None:
            continue
        cid, pts_norm = parsed
        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        color = PALETTE[cid % len(PALETTE)]
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(image, [pts], True, color, 2)
        name = names.get(cid, str(cid))
        x, y = pts[0, 0]
        cv2.putText(image, name, (int(x), max(14, int(y))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, 0.25, image, 0.75, 0.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_path), out))


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    viz_dir = Path(args.viz_dir)
    names = load_names(Path(args.classes))

    images = list_files(images_dir, IMAGE_EXTS)
    if not images:
        print(f"[ERROR] no images found in {images_dir}")
        return 2

    missing_labels = 0
    invalid_lines = 0
    out_of_bounds = 0
    bad_class = 0
    total_instances = 0

    class_counts = {int(k): 0 for k in names.keys()}
    class_area_norm = {int(k): 0.0 for k in names.keys()}
    issues: list[str] = []

    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        if not lbl.exists():
            missing_labels += 1
            issues.append(f"missing label: {lbl}")
            continue

        for idx, line in enumerate(lbl.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            parsed = parse_label_line(line)
            if parsed is None:
                invalid_lines += 1
                issues.append(f"invalid format: {lbl}:{idx}")
                continue

            cid, pts = parsed
            if cid not in class_counts:
                bad_class += 1
                issues.append(f"unknown class id {cid}: {lbl}:{idx}")
                continue

            if np.any(pts < 0.0) or np.any(pts > 1.0):
                out_of_bounds += 1
                issues.append(f"coords out of [0,1]: {lbl}:{idx}")
                continue

            total_instances += 1
            class_counts[cid] += 1
            class_area_norm[cid] += polygon_area_norm(pts)

    rng = random.Random(args.seed)
    viz_candidates = images[:]
    rng.shuffle(viz_candidates)
    viz_selected = viz_candidates[: min(args.num_viz, len(viz_candidates))]
    rendered = 0
    for img in viz_selected:
        lbl = labels_dir / f"{img.stem}.txt"
        out = viz_dir / img.name
        if render_preview(img, lbl, names, out):
            rendered += 1

    lines = [
        f"- Images scanned: {len(images)}",
        f"- Missing labels: {missing_labels}",
        f"- Invalid label lines: {invalid_lines}",
        f"- Out-of-bounds polygons: {out_of_bounds}",
        f"- Unknown class IDs: {bad_class}",
        f"- Total valid instances: {total_instances}",
        f"- Preview renders written: {rendered}",
        f"- Preview dir: `{viz_dir}`",
        "- Per-class instance counts:",
    ] + [f"  - {cid} ({names[cid]}): {class_counts[cid]}" for cid in sorted(class_counts)]
    lines += ["- Per-class normalized polygon area sum:"]
    lines += [f"  - {cid} ({names[cid]}): {class_area_norm[cid]:.4f}" for cid in sorted(class_area_norm)]

    if issues:
        lines.append("- Sample issues:")
        for issue in issues[:20]:
            lines.append(f"  - {issue}")

    append_markdown_section(Path(args.report), "Dataset Conversion Sanity", lines)

    print("[Sanity check] summary")
    for ln in lines:
        print(ln)

    has_issue = bool(missing_labels or invalid_lines or out_of_bounds or bad_class)
    if args.strict and has_issue:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
