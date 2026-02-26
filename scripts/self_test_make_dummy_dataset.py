#!/usr/bin/env python3
"""Generate a deterministic dummy YOLO-seg dataset for pipeline self-tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


W = 640
H = 352


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a small 4-class YOLO-seg dummy dataset.")
    parser.add_argument("--out_root", default="data/self_test", help="Output root directory")
    parser.add_argument("--num_images", type=int, default=5, help="Number of images to generate")
    return parser.parse_args()


def norm_points(points: np.ndarray, w: int, h: int) -> list[float]:
    pts = points.astype(np.float32).copy()
    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
    return pts.reshape(-1).tolist()


def yolo_line(class_id: int, points: np.ndarray, w: int, h: int) -> str:
    coords = norm_points(points, w, h)
    coord_s = " ".join(f"{v:.6f}" for v in coords)
    return f"{class_id} {coord_s}".strip()


def clear_dir_of_ext(path: Path, exts: tuple[str, ...]) -> None:
    if not path.exists():
        return
    for p in path.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            p.unlink()


def draw_scene(idx: int) -> tuple[np.ndarray, list[tuple[int, np.ndarray]]]:
    img = np.full((H, W, 3), (35, 35, 35), dtype=np.uint8)

    shift = idx * 6

    drivable = np.array([[0, 228], [W - 1, 228], [W - 1, H - 1], [0, H - 1]], dtype=np.int32)

    stairs = np.array(
        [
            [260 + shift, 236],
            [410 + shift, 236],
            [410 + shift, 338],
            [260 + shift, 338],
        ],
        dtype=np.int32,
    )

    guardrail = np.array(
        [
            [52 + shift, 98],
            [72 + shift, 98],
            [72 + shift, 330],
            [52 + shift, 330],
        ],
        dtype=np.int32,
    )

    other = np.array(
        [
            [470 - shift, 154],
            [560 - shift, 154],
            [560 - shift, 252],
            [470 - shift, 252],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(img, [drivable], (90, 90, 90))
    cv2.fillPoly(img, [guardrail], (40, 180, 255))
    cv2.fillPoly(img, [other], (40, 40, 200))
    cv2.fillPoly(img, [stairs], (220, 220, 220))

    # Visual texture for stairs to look like steps.
    for y in range(244, 338, 12):
        cv2.line(img, (260 + shift, y), (410 + shift, y), (180, 180, 180), 2)

    cv2.putText(img, f"dummy_{idx}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)

    instances = [
        (0, drivable.astype(np.float32)),
        (1, stairs.astype(np.float32)),
        (2, guardrail.astype(np.float32)),
        (3, other.astype(np.float32)),
    ]
    return img, instances


def main() -> int:
    args = parse_args()
    out_root = Path(args.out_root)
    images_dir = out_root / "images_all"
    labels_dir = out_root / "labels_all"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    clear_dir_of_ext(images_dir, (".jpg", ".jpeg", ".png"))
    clear_dir_of_ext(labels_dir, (".txt",))

    n = max(1, int(args.num_images))
    for i in range(n):
        stem = f"{i:08d}"
        image_path = images_dir / f"{stem}.jpg"
        label_path = labels_dir / f"{stem}.txt"

        img, instances = draw_scene(i)
        if img.shape[1] != W or img.shape[0] != H:
            raise RuntimeError(f"Unexpected shape {img.shape}; expected {H}x{W}")

        ok = cv2.imwrite(str(image_path), img)
        if not ok:
            raise RuntimeError(f"Failed to write {image_path}")

        lines = [yolo_line(cls_id, pts, W, H) for cls_id, pts in instances]
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Generated {n} images: {images_dir}")
    print(f"Generated {n} labels: {labels_dir}")
    print(f"Image resolution: {W}x{H}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
