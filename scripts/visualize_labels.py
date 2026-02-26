#!/usr/bin/env python3
"""Visualize Ultralytics YOLO-seg polygon labels on images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PALETTE = [
    (60, 180, 75),
    (75, 25, 230),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize YOLO segmentation polygons.")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config YAML")

    # Single-file mode.
    parser.add_argument("--image", default="", help="Single image path")
    parser.add_argument("--label", default="", help="Single label path")
    parser.add_argument("--out", default="", help="Single output image path")

    # Batch mode.
    parser.add_argument("--images_dir", default="", help="Batch input images directory")
    parser.add_argument("--labels_dir", default="", help="Batch input labels directory")
    parser.add_argument("--out_dir", default="", help="Batch output directory")
    parser.add_argument("--max_n", type=int, default=0, help="Max batch images to render (0 = all)")
    return parser.parse_args()


def load_names(path: Path) -> dict[int, str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("names", {})
    names = {int(k): str(v) for k, v in raw.items()}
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
        try:
            class_id = int(float(parts[0]))
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        except ValueError:
            continue

        if coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        if len(pts) < 3:
            continue
        instances.append((class_id, pts))

    return instances


def draw_instances(
    image: np.ndarray,
    instances: list[tuple[int, np.ndarray]],
    names: dict[int, str],
) -> np.ndarray:
    out = image.copy()
    overlay = image.copy()
    h, w = image.shape[:2]

    for class_id, pts_norm in instances:
        color = PALETTE[class_id % len(PALETTE)]
        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            continue

        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)

        label = names.get(class_id, str(class_id))
        x, y = pts[0, 0]
        y = max(14, y)
        cv2.putText(out, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.25, out, 0.75, 0.0)
    if not instances:
        cv2.putText(
            blended,
            "no labels",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )
    return blended


def render_one(image_path: Path, label_path: Path, out_path: Path, names: dict[int, str]) -> bool:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"[WARN] Failed to read image: {image_path}")
        return False

    instances = parse_label_file(label_path)
    rendered = draw_instances(image, instances, names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), rendered)
    if not ok:
        print(f"[WARN] Failed to write output: {out_path}")
        return False
    return True


def run_single(args: argparse.Namespace, names: dict[int, str]) -> int:
    image_path = Path(args.image)
    label_path = Path(args.label)
    out_path = Path(args.out)
    if not image_path.exists():
        print(f"[ERROR] image not found: {image_path}")
        return 2
    ok = render_one(image_path, label_path, out_path, names)
    if ok:
        print(f"[INFO] wrote: {out_path}")
        return 0
    return 2


def run_batch(args: argparse.Namespace, names: dict[int, str]) -> int:
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out_dir)

    if not images_dir.exists():
        print(f"[ERROR] images_dir not found: {images_dir}")
        return 2
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2

    images = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if args.max_n > 0:
        images = images[: args.max_n]

    if not images:
        print(f"[ERROR] no images found in {images_dir}")
        return 2

    written = 0
    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        out_path = out_dir / image_path.name
        if render_one(image_path, label_path, out_path, names):
            written += 1

    print(f"[INFO] rendered: {written}/{len(images)} -> {out_dir}")
    return 0


def main() -> int:
    args = parse_args()
    names = load_names(Path(args.classes))

    single_mode = any([args.image, args.label, args.out])
    batch_mode = any([args.images_dir, args.labels_dir, args.out_dir])

    if single_mode and batch_mode:
        print("[ERROR] Choose either single mode or batch mode, not both.")
        return 2

    if single_mode:
        if not (args.image and args.label and args.out):
            print("[ERROR] Single mode requires --image --label --out")
            return 2
        return run_single(args, names)

    if batch_mode:
        if not (args.images_dir and args.labels_dir and args.out_dir):
            print("[ERROR] Batch mode requires --images_dir --labels_dir --out_dir")
            return 2
        return run_batch(args, names)

    print("[ERROR] Provide either single mode (--image --label --out) or batch mode (--images_dir --labels_dir --out_dir)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
