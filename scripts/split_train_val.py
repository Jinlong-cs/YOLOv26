#!/usr/bin/env python3
"""Split YOLO-seg image/label pairs into train/val and write dataset.yaml."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import Any

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def str2bool(v: str) -> bool:
    value = str(v).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create train/val splits and Ultralytics dataset.yaml from paired YOLO-seg data."
    )
    parser.add_argument("--images_all", required=True, help="Input images directory")
    parser.add_argument("--labels_all", required=True, help="Input labels directory")
    parser.add_argument("--out_root", required=True, help="Output dataset root")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation ratio [0,1]")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for deterministic split")
    parser.add_argument(
        "--copy",
        type=str2bool,
        default=True,
        help="If true copy files, else create symlinks (default: true)",
    )
    parser.add_argument(
        "--write_dataset_yaml",
        default="data/dataset.yaml",
        help="Path to write Ultralytics dataset YAML",
    )
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config YAML")
    return parser.parse_args()


def load_names(classes_path: Path) -> dict[int, str]:
    data = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
    raw_names = data.get("names", {})
    if not isinstance(raw_names, dict) or not raw_names:
        raise ValueError("classes.yaml must include non-empty names mapping")
    names = {int(k): str(v) for k, v in raw_names.items()}
    return dict(sorted(names.items()))


def collect_pairs(images_all: Path, labels_all: Path) -> tuple[list[tuple[Path, Path]], int]:
    pairs: list[tuple[Path, Path]] = []
    missing = 0
    for img_path in sorted(images_all.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = labels_all / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))
        else:
            missing += 1
    return pairs, missing


def split_pairs(
    pairs: list[tuple[Path, Path]],
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    items = pairs[:]
    random.Random(seed).shuffle(items)

    if len(items) <= 1:
        return items, []

    if val_ratio <= 0:
        return items, []

    val_count = int(round(len(items) * val_ratio))
    val_count = max(1, min(len(items) - 1, val_count))
    val_pairs = items[:val_count]
    train_pairs = items[val_count:]
    return train_pairs, val_pairs


def ensure_empty_split_dirs(out_root: Path) -> None:
    for rel in [
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
    ]:
        p = out_root / rel
        if p.exists():
            if p.is_symlink() or p.is_file():
                p.unlink()
            else:
                shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        # Fallback when symlink permissions are restricted.
        shutil.copy2(src, dst)


def write_split(
    pairs: list[tuple[Path, Path]],
    split: str,
    out_root: Path,
    copy_files: bool,
) -> None:
    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    for img_src, lbl_src in pairs:
        place_file(img_src, img_out / img_src.name, copy_files)
        place_file(lbl_src, lbl_out / lbl_src.name, copy_files)


def write_dataset_yaml(path: Path, out_root: Path, names: dict[int, str]) -> Path:
    payload: dict[str, Any] = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    images_all = Path(args.images_all)
    labels_all = Path(args.labels_all)
    out_root = Path(args.out_root)
    dataset_yaml_path = Path(args.write_dataset_yaml)

    if not images_all.exists():
        print(f"[ERROR] images_all not found: {images_all}")
        return 2
    if not labels_all.exists():
        print(f"[ERROR] labels_all not found: {labels_all}")
        return 2
    if not (0.0 <= args.val_ratio <= 1.0):
        print("[ERROR] --val_ratio must be in [0, 1]")
        return 2

    names = load_names(Path(args.classes))
    pairs, missing_labels = collect_pairs(images_all, labels_all)
    if not pairs:
        print("[ERROR] No image-label pairs found. Ensure labels exist for images.")
        return 2

    train_pairs, val_pairs = split_pairs(pairs, args.val_ratio, args.seed)
    ensure_empty_split_dirs(out_root)
    write_split(train_pairs, "train", out_root, args.copy)
    write_split(val_pairs, "val", out_root, args.copy)
    dataset_yaml = write_dataset_yaml(dataset_yaml_path, out_root, names)

    print(f"[INFO] pairs_total: {len(pairs)}")
    print(f"[INFO] missing_labels_ignored: {missing_labels}")
    print(f"[INFO] train_pairs: {len(train_pairs)}")
    print(f"[INFO] val_pairs: {len(val_pairs)}")
    print(f"[INFO] out_root: {out_root}")
    print(f"[INFO] dataset_yaml: {dataset_yaml}")
    print(f"[INFO] mode: {'copy' if args.copy else 'symlink'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
