#!/usr/bin/env python3
"""Stairs-aware split for unified_4class_v3 (SELF + KITTI only)."""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
from pathlib import Path
from typing import Any

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def str2bool(v: str) -> bool:
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split unified_4class_v3 with self-focused stairs-aware validation set."
    )
    parser.add_argument(
        "--images_all",
        default="data/datasets_ultra/unified_4class_v3/images_all",
        help="images_all directory",
    )
    parser.add_argument(
        "--labels_all",
        default="data/datasets_ultra/unified_4class_v3/labels_all",
        help="labels_all directory",
    )
    parser.add_argument(
        "--manifest_csv",
        default="data/datasets_ultra/unified_4class_v3/manifest.csv",
        help="manifest.csv produced by v3 builder",
    )
    parser.add_argument(
        "--out_root",
        default="data/datasets_ultra/unified_4class_v3",
        help="output root",
    )
    parser.add_argument("--classes", default="configs/classes.yaml", help="classes yaml")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="validation ratio")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--copy", type=str2bool, default=True, help="copy files or use symlink")
    return parser.parse_args()


def parse_class_ids(label_path: Path) -> list[int]:
    ids: list[int] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        try:
            cid = int(float(toks[0]))
        except Exception:  # noqa: BLE001
            continue
        if 0 <= cid <= 3:
            ids.append(cid)
    return ids


def has_stairs(label_path: Path) -> bool:
    return any(cid == 1 for cid in parse_class_ids(label_path))


def load_names(classes_path: Path) -> dict[int, str]:
    raw = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
    names_raw = raw.get("names", {})
    names = {int(k): str(v) for k, v in names_raw.items()}
    expected = {0: "drivable_area", 1: "stairs", 2: "guardrail", 3: "other_obstacle"}
    for k, v in expected.items():
        if names.get(k) != v:
            raise ValueError(f"class mismatch for id {k}: expected {v}, got {names.get(k)}")
    return dict(sorted(names.items()))


def collect_pairs(images_all: Path, labels_all: Path) -> list[tuple[Path, Path]]:
    out: list[tuple[Path, Path]] = []
    for img in sorted(images_all.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = labels_all / f"{img.stem}.txt"
        if lbl.exists():
            out.append((img, lbl))
    return out


def load_source_map(manifest_csv: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not manifest_csv.exists():
        return out
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            new_name = row.get("new_name", "").strip()
            source = row.get("source", "").strip().lower()
            if new_name:
                out[new_name] = source
    return out


def infer_source(img_name: str, source_map: dict[str, str]) -> str:
    src = source_map.get(img_name, "")
    if src in {"self", "kitti"}:
        return src
    stem = Path(img_name).stem
    if stem.startswith("self_"):
        return "self"
    if stem.startswith("kitti_"):
        return "kitti"
    return "unknown"


def stairs_target_for_self(self_stairs_count: int) -> tuple[int, str]:
    if self_stairs_count <= 0:
        return 0, "no self stairs images"
    if self_stairs_count >= 100:
        target = min(max(100, int(0.2 * self_stairs_count)), self_stairs_count)
        return target, "rule: min(max(100, int(0.2*|S|)), |S|)"

    keep_train_min = math.ceil(0.8 * self_stairs_count)
    target = max(0, self_stairs_count - keep_train_min)
    return target, "rule(|S|<100): maximize val stairs while keeping >=80% of self stairs in train"


def ensure_split_dirs(out_root: Path) -> None:
    for rel in ["images/train", "images/val", "labels/train", "labels/val"]:
        p = out_root / rel
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def write_split(split: str, pairs: list[tuple[Path, Path]], out_root: Path, copy_files: bool) -> None:
    out_img = out_root / "images" / split
    out_lbl = out_root / "labels" / split
    for img, lbl in pairs:
        place_file(img, out_img / img.name, copy_files)
        place_file(lbl, out_lbl / lbl.name, copy_files)


def class_instance_counts(pairs: list[tuple[Path, Path]]) -> dict[str, int]:
    counts = {"0": 0, "1": 0, "2": 0, "3": 0}
    for _, lbl in pairs:
        for cid in parse_class_ids(lbl):
            counts[str(cid)] += 1
    return counts


def write_dataset_yaml(path: Path, out_root: Path, names: dict[int, str]) -> None:
    payload: dict[str, Any] = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> int:
    args = parse_args()
    images_all = Path(args.images_all)
    labels_all = Path(args.labels_all)
    out_root = Path(args.out_root)
    manifest = Path(args.manifest_csv)
    classes = Path(args.classes)
    dataset_yaml = out_root / "dataset.yaml"
    split_report = out_root / "split_report.md"

    for p in [images_all, labels_all, classes]:
        if not p.exists():
            print(f"[ERROR] required path not found: {p}")
            return 2
    if not (0.0 < args.val_ratio < 1.0):
        print("[ERROR] val_ratio must be in (0,1)")
        return 2

    names = load_names(classes)
    source_map = load_source_map(manifest)
    all_pairs = collect_pairs(images_all, labels_all)
    if len(all_pairs) < 2:
        print("[ERROR] need at least 2 image-label pairs")
        return 2

    self_pairs: list[tuple[Path, Path]] = []
    kitti_pairs: list[tuple[Path, Path]] = []
    unknown_pairs: list[tuple[Path, Path]] = []
    for img, lbl in all_pairs:
        src = infer_source(img.name, source_map)
        if src == "self":
            self_pairs.append((img, lbl))
        elif src == "kitti":
            kitti_pairs.append((img, lbl))
        else:
            unknown_pairs.append((img, lbl))

    # Unknowns are attached to kitti bucket for low-priority val sampling.
    kitti_pairs.extend(unknown_pairs)
    rnd = random.Random(args.seed)
    rnd.shuffle(self_pairs)
    rnd.shuffle(kitti_pairs)

    self_stairs = [(i, l) for i, l in self_pairs if has_stairs(l)]
    self_nonstairs = [(i, l) for i, l in self_pairs if not has_stairs(l)]
    rnd.shuffle(self_stairs)
    rnd.shuffle(self_nonstairs)

    stairs_target, stairs_policy_note = stairs_target_for_self(len(self_stairs))
    total_pairs = len(all_pairs)
    base_val_target = int(round(total_pairs * args.val_ratio))
    base_val_target = max(1, min(total_pairs - 1, base_val_target))

    # Keep val mostly self (80-90%), defaulting to 85%, but never below stairs target.
    desired_kitti_quota = min(len(kitti_pairs), int(round(base_val_target * 0.15)))
    if len(kitti_pairs) > 0 and desired_kitti_quota == 0:
        desired_kitti_quota = 1

    val_target_total = max(base_val_target, stairs_target + desired_kitti_quota)
    val_target_total = min(total_pairs - 1, val_target_total)

    val_kitti_target = min(
        len(kitti_pairs),
        desired_kitti_quota,
        max(0, val_target_total - min(stairs_target, len(self_pairs))),
    )
    val_self_target = val_target_total - val_kitti_target
    val_self_target = min(len(self_pairs), max(stairs_target, val_self_target))
    val_kitti_target = min(len(kitti_pairs), max(0, val_target_total - val_self_target))
    stairs_target = min(stairs_target, len(self_stairs), val_self_target)

    val_self_selected: list[tuple[Path, Path]] = []
    val_self_selected.extend(self_stairs[:stairs_target])
    remaining_stairs = self_stairs[stairs_target:]

    need_self_more = max(0, val_self_target - len(val_self_selected))
    take_nonstairs = min(need_self_more, len(self_nonstairs))
    val_self_selected.extend(self_nonstairs[:take_nonstairs])
    need_self_more -= take_nonstairs
    if need_self_more > 0:
        val_self_selected.extend(remaining_stairs[:need_self_more])

    val_kitti_selected = kitti_pairs[:val_kitti_target]

    val_pairs = val_self_selected + val_kitti_selected
    val_keys = {(img.name, lbl.name) for img, lbl in val_pairs}
    remaining_pool = [p for p in all_pairs if (p[0].name, p[1].name) not in val_keys]
    rnd.shuffle(remaining_pool)

    # Fill val to target from remaining pool if needed.
    while len(val_pairs) < val_target_total and remaining_pool:
        p = remaining_pool.pop()
        val_pairs.append(p)
        val_keys.add((p[0].name, p[1].name))

    train_pairs = [p for p in all_pairs if (p[0].name, p[1].name) not in val_keys]

    # Guarantee non-empty train/val.
    if not train_pairs and len(val_pairs) > 1:
        train_pairs.append(val_pairs.pop())
    if not val_pairs and len(train_pairs) > 1:
        val_pairs.append(train_pairs.pop())

    ensure_split_dirs(out_root)
    write_split("train", train_pairs, out_root, args.copy)
    write_split("val", val_pairs, out_root, args.copy)
    write_dataset_yaml(dataset_yaml, out_root, names)

    train_counts = class_instance_counts(train_pairs)
    val_counts = class_instance_counts(val_pairs)

    val_self_images = sum(1 for img, _ in val_pairs if infer_source(img.name, source_map) == "self")
    val_kitti_images = sum(1 for img, _ in val_pairs if infer_source(img.name, source_map) == "kitti")
    val_stairs_total = sum(1 for _, lbl in val_pairs if has_stairs(lbl))
    val_stairs_self = sum(
        1 for img, lbl in val_pairs if infer_source(img.name, source_map) == "self" and has_stairs(lbl)
    )
    train_stairs_self = sum(
        1 for img, lbl in train_pairs if infer_source(img.name, source_map) == "self" and has_stairs(lbl)
    )

    report_lines = [
        "# unified_4class_v3 split report",
        "",
        f"- strategy: `self-priority val split (80-90% self, 10-20% kitti)`",
        f"- stairs_policy: `{stairs_policy_note}`",
        f"- val_ratio: `{args.val_ratio}`",
        f"- total_images: `{total_pairs}`",
        f"- train_images: `{len(train_pairs)}`",
        f"- val_images: `{len(val_pairs)}`",
        f"- val_self_images: `{val_self_images}`",
        f"- val_kitti_images: `{val_kitti_images}`",
        f"- val_stairs_images_total: `{val_stairs_total}`",
        f"- val_stairs_images_self: `{val_stairs_self}`",
        f"- train_stairs_images_self: `{train_stairs_self}`",
        f"- train_class_instance_counts: `{train_counts}`",
        f"- val_class_instance_counts: `{val_counts}`",
        "",
    ]
    split_report.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"[INFO] total_images: {total_pairs}")
    print(f"[INFO] self_images: {len(self_pairs)}")
    print(f"[INFO] kitti_images: {len(kitti_pairs)}")
    print(f"[INFO] base_val_target_total: {base_val_target}")
    print(f"[INFO] val_target_total: {val_target_total}")
    print(f"[INFO] val_self_target: {val_self_target}")
    print(f"[INFO] val_kitti_target: {val_kitti_target}")
    print(f"[INFO] self_stairs_total: {len(self_stairs)}")
    print(f"[INFO] stairs_target_for_val_self: {stairs_target}")
    print(f"[INFO] train_images: {len(train_pairs)}")
    print(f"[INFO] val_images: {len(val_pairs)}")
    print(f"[INFO] val_stairs_images_total: {val_stairs_total}")
    print(f"[INFO] val_stairs_images_self: {val_stairs_self}")
    print(f"[INFO] train_stairs_images_self: {train_stairs_self}")
    print(f"[INFO] dataset_yaml: {dataset_yaml}")
    print(f"[INFO] split_report: {split_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
