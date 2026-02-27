#!/usr/bin/env python3
"""Create train/val split with stairs-aware validation allocation for unified_4class_v2."""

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
        description="Split dataset with stairs-aware validation quota and write dataset.yaml/report."
    )
    parser.add_argument("--images_all", required=True, help="Input images_all directory")
    parser.add_argument("--labels_all", required=True, help="Input labels_all directory")
    parser.add_argument("--out_root", required=True, help="Output root for images/train|val and labels/train|val")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config YAML")
    parser.add_argument("--write_dataset_yaml", default="", help="Output dataset.yaml path (default: <out_root>/dataset.yaml)")
    parser.add_argument("--split_report", default="", help="Output split report markdown (default: <out_root>/split_report.md)")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Base validation ratio")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--min_val_stairs", type=int, default=50, help="Target minimum stairs images in val when possible")
    parser.add_argument("--copy", type=str2bool, default=True, help="Copy files (true) or symlink (false)")
    return parser.parse_args()


def load_names(classes_path: Path) -> dict[int, str]:
    raw = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
    names = raw.get("names", {})
    if not isinstance(names, dict) or not names:
        raise ValueError("classes.yaml must include names mapping")
    parsed = {int(k): str(v) for k, v in names.items()}
    expected = {0: "drivable_area", 1: "stairs", 2: "guardrail", 3: "other_obstacle"}
    for k, v in expected.items():
        if parsed.get(k) != v:
            raise ValueError(f"classes mismatch at id={k}: expected '{v}', got '{parsed.get(k)}'")
    return dict(sorted(parsed.items()))


def collect_pairs(images_all: Path, labels_all: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(images_all.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = labels_all / f"{img_path.stem}.txt"
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))
    return pairs


def label_class_ids(label_path: Path) -> list[int]:
    out: list[int] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        toks = line.split()
        try:
            cid = int(float(toks[0]))
        except Exception:  # noqa: BLE001
            continue
        out.append(cid)
    return out


def is_stairs_image(label_path: Path) -> bool:
    return any(cid == 1 for cid in label_class_ids(label_path))


def choose_stairs_target(total_stairs: int, min_val_stairs: int) -> int:
    if total_stairs <= 0:
        return 0
    baseline = min(min_val_stairs, max(1, int(0.2 * total_stairs)))
    if 1 < total_stairs < min_val_stairs:
        return total_stairs - 1
    return baseline


def ensure_split_dirs(out_root: Path) -> None:
    for rel in ["images/train", "images/val", "labels/train", "labels/val"]:
        d = out_root / rel
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def write_split(
    split_name: str, pairs: list[tuple[Path, Path]], out_root: Path, copy_files: bool
) -> None:
    out_img = out_root / "images" / split_name
    out_lbl = out_root / "labels" / split_name
    for img, lbl in pairs:
        place_file(img, out_img / img.name, copy_files)
        place_file(lbl, out_lbl / lbl.name, copy_files)


def class_instance_counts(pairs: list[tuple[Path, Path]]) -> dict[str, int]:
    counts = {"0": 0, "1": 0, "2": 0, "3": 0}
    for _, lbl in pairs:
        for cid in label_class_ids(lbl):
            if 0 <= cid <= 3:
                counts[str(cid)] += 1
    return counts


def write_dataset_yaml(path: Path, out_root: Path, names: dict[int, str]) -> None:
    payload: dict[str, Any] = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def write_split_report(
    path: Path,
    train_pairs: list[tuple[Path, Path]],
    val_pairs: list[tuple[Path, Path]],
    val_stairs_target: int,
    min_val_stairs: int,
) -> None:
    train_stairs = sum(1 for _, lbl in train_pairs if is_stairs_image(lbl))
    val_stairs = sum(1 for _, lbl in val_pairs if is_stairs_image(lbl))
    train_counts = class_instance_counts(train_pairs)
    val_counts = class_instance_counts(val_pairs)
    text = "\n".join(
        [
            "# unified_4class_v2 split report",
            "",
            f"- train_images: `{len(train_pairs)}`",
            f"- val_images: `{len(val_pairs)}`",
            f"- train_stairs_images: `{train_stairs}`",
            f"- val_stairs_images: `{val_stairs}`",
            f"- val_stairs_target: `{val_stairs_target}` (min_val_stairs={min_val_stairs})",
            f"- train_class_instance_counts: `{train_counts}`",
            f"- val_class_instance_counts: `{val_counts}`",
            "",
            "Notes:",
            "- val stairs target rule: min(50, max(1, int(0.2*|S|))).",
            "- when |S| < 50 and >1, put as many stairs images as possible into val while keeping at least one in train.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    images_all = Path(args.images_all)
    labels_all = Path(args.labels_all)
    out_root = Path(args.out_root)
    classes_path = Path(args.classes)
    dataset_yaml = Path(args.write_dataset_yaml) if args.write_dataset_yaml else (out_root / "dataset.yaml")
    split_report = Path(args.split_report) if args.split_report else (out_root / "split_report.md")

    for p in [images_all, labels_all, classes_path]:
        if not p.exists():
            print(f"[ERROR] required path not found: {p}")
            return 2

    names = load_names(classes_path)
    pairs = collect_pairs(images_all, labels_all)
    if len(pairs) < 2:
        print("[ERROR] need at least 2 pairs for split")
        return 2

    rnd = random.Random(args.seed)
    stairs_pairs = [(img, lbl) for img, lbl in pairs if is_stairs_image(lbl)]
    other_pairs = [(img, lbl) for img, lbl in pairs if not is_stairs_image(lbl)]
    rnd.shuffle(stairs_pairs)
    rnd.shuffle(other_pairs)

    total = len(pairs)
    base_val_total = int(round(total * args.val_ratio))
    base_val_total = max(1, min(total - 1, base_val_total))
    val_stairs_target = choose_stairs_target(len(stairs_pairs), args.min_val_stairs)

    val_pairs: list[tuple[Path, Path]] = stairs_pairs[:val_stairs_target]
    used = {(p[0].name, p[1].name) for p in val_pairs}

    remaining = [p for p in stairs_pairs[val_stairs_target:] + other_pairs if (p[0].name, p[1].name) not in used]
    rnd.shuffle(remaining)

    # Fill val to base ratio target after stair allocation.
    while len(val_pairs) < base_val_total and remaining:
        val_pairs.append(remaining.pop())

    train_pairs = remaining

    # Guarantee non-empty train/val.
    if not train_pairs and len(val_pairs) > 1:
        train_pairs.append(val_pairs.pop())
    if not val_pairs and len(train_pairs) > 1:
        val_pairs.append(train_pairs.pop())

    ensure_split_dirs(out_root)
    write_split("train", train_pairs, out_root, args.copy)
    write_split("val", val_pairs, out_root, args.copy)
    write_dataset_yaml(dataset_yaml, out_root, names)
    write_split_report(split_report, train_pairs, val_pairs, val_stairs_target, args.min_val_stairs)

    val_stairs = sum(1 for _, lbl in val_pairs if is_stairs_image(lbl))
    train_stairs = sum(1 for _, lbl in train_pairs if is_stairs_image(lbl))
    print(f"[INFO] total_pairs: {len(pairs)}")
    print(f"[INFO] stairs_pairs: {len(stairs_pairs)}")
    print(f"[INFO] val_target_total: {base_val_total}")
    print(f"[INFO] val_stairs_target: {val_stairs_target}")
    print(f"[INFO] train_pairs: {len(train_pairs)}")
    print(f"[INFO] val_pairs: {len(val_pairs)}")
    print(f"[INFO] train_stairs_images: {train_stairs}")
    print(f"[INFO] val_stairs_images: {val_stairs}")
    print(f"[INFO] dataset_yaml: {dataset_yaml}")
    print(f"[INFO] split_report: {split_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
