#!/usr/bin/env python3
"""Split frame/label pairs into train/val and create dataset.yaml."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split extracted frames into train/val and write Ultralytics dataset.yaml."
    )
    parser.add_argument("--frames-dir", default="data/frames", help="Input image directory")
    parser.add_argument("--labels-dir", default="data/labels", help="Input label directory")
    parser.add_argument("--output-dir", default="data/dataset", help="Dataset output root")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config path")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def load_names(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    raw_names = data.get("names", {})
    names = {int(k): str(v) for k, v in raw_names.items()}
    return dict(sorted(names.items()))


def image_paths(frames_dir: Path) -> list[Path]:
    return sorted([p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def split_items(items: list[Path], val_ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    shuffled = items[:]
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) <= 1:
        return shuffled, []
    val_count = int(round(len(shuffled) * val_ratio))
    val_count = min(max(val_count, 1), len(shuffled) - 1)
    val = shuffled[:val_count]
    train = shuffled[val_count:]
    return train, val


def copy_split(items: list[Path], split: str, labels_dir: Path, output_dir: Path) -> int:
    img_out = output_dir / "images" / split
    lbl_out = output_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    missing_labels = 0
    for img in items:
        shutil.copy2(img, img_out / img.name)
        label_src = labels_dir / f"{img.stem}.txt"
        if label_src.exists():
            shutil.copy2(label_src, lbl_out / label_src.name)
        else:
            missing_labels += 1
    return missing_labels


def write_dataset_yaml(output_dir: Path, names: dict[int, str]) -> Path:
    dataset_yaml = output_dir / "dataset.yaml"
    payload = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    with dataset_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return dataset_yaml


def main() -> int:
    args = parse_args()
    frames_dir = Path(args.frames_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)

    if not frames_dir.exists():
        print(f"Frames directory not found: {frames_dir}")
        return 1

    names = load_names(Path(args.classes))
    items = image_paths(frames_dir)
    if not items:
        print(f"No images found in {frames_dir}")
        return 1

    train, val = split_items(items, args.val_ratio, args.seed)
    missing_train = copy_split(train, "train", labels_dir, output_dir)
    missing_val = copy_split(val, "val", labels_dir, output_dir)
    dataset_yaml = write_dataset_yaml(output_dir, names)

    print(f"Total images: {len(items)}")
    print(f"Train images: {len(train)}")
    print(f"Val images: {len(val)}")
    print(f"Missing labels (train): {missing_train}")
    print(f"Missing labels (val): {missing_val}")
    print(f"Wrote: {dataset_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
