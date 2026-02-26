#!/usr/bin/env python3
"""Overlay YOLO segmentation labels on images for quick inspection."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
COLORS = [
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 255, 255),
    (255, 255, 0),
    (255, 0, 255),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize YOLO segmentation labels.")
    parser.add_argument("--images-dir", default="data/frames", help="Input image directory")
    parser.add_argument("--labels-dir", default="data/labels", help="Input label directory")
    parser.add_argument("--output-dir", default="data/viz", help="Rendered output directory")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config path")
    parser.add_argument("--max-images", type=int, default=200, help="Max images to render")
    return parser.parse_args()


def load_names(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw_names = data.get("names", {})
    names = {int(k): str(v) for k, v in raw_names.items()}
    return dict(sorted(names.items()))


def parse_label_file(path: Path) -> list[tuple[int, np.ndarray]]:
    instances: list[tuple[int, np.ndarray]] = []
    if not path.exists():
        return instances
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        cls_id = int(float(parts[0]))
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        if coords.size % 2 != 0:
            continue
        points = coords.reshape(-1, 2)
        instances.append((cls_id, points))
    return instances


def draw_instances(image: np.ndarray, instances: list[tuple[int, np.ndarray]], names: dict[int, str]) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    for cls_id, points_norm in instances:
        color = COLORS[cls_id % len(COLORS)]
        pts = np.stack([points_norm[:, 0] * w, points_norm[:, 1] * h], axis=1).astype(np.int32)
        pts = pts.reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
            cls_name = names.get(cls_id, str(cls_id))
            anchor = tuple(pts[0, 0].tolist())
            cv2.putText(out, cls_name, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return out


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    names = load_names(Path(args.classes))
    images = sorted(
        [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )[: args.max_images]

    if not images:
        print(f"No images found in {images_dir}")
        return 1

    written = 0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        instances = parse_label_file(label_path)
        rendered = draw_instances(image, instances, names)
        out_path = output_dir / image_path.name
        cv2.imwrite(str(out_path), rendered)
        written += 1

    print(f"Rendered {written} image(s) to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
