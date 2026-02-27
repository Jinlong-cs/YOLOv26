#!/usr/bin/env python3
"""Build unified_4class_v3 from SELF + KITTI only (explicitly excludes ADE20K)."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge SELF + KITTI datasets into data/datasets_ultra/unified_4class_v3."
    )
    parser.add_argument("--self_images_all", default="", help="Optional override for self images_all")
    parser.add_argument("--self_labels_all", default="", help="Optional override for self labels_all")
    parser.add_argument("--kitti_images_all", default="", help="Optional override for KITTI images_all")
    parser.add_argument("--kitti_labels_all", default="", help="Optional override for KITTI labels_all")
    parser.add_argument(
        "--out_root",
        default="data/datasets_ultra/unified_4class_v3",
        help="Output root for merged dataset",
    )
    return parser.parse_args()


def count_image_files(images_dir: Path) -> int:
    if not images_dir.exists():
        return 0
    return sum(1 for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def collect_pairs(images_dir: Path, labels_dir: Path, stem_prefix: str = "") -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    if not images_dir.exists() or not labels_dir.exists():
        return pairs
    for img in sorted(images_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        if stem_prefix and not img.stem.startswith(stem_prefix):
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
    return pairs


def discover_self_source() -> tuple[Path, Path, str, str]:
    # A) data/self_data/frames/images_all + labels_all
    a_img = Path("data/self_data/frames/images_all")
    a_lbl = Path("data/self_data/frames/labels_all")
    a_pairs = collect_pairs(a_img, a_lbl)
    if a_pairs:
        return a_img, a_lbl, "", "A:data/self_data/frames"

    # B) unified_4class_v2 images_all/labels_all with self_ prefix
    b_img = Path("data/datasets_ultra/unified_4class_v2/images_all")
    b_lbl = Path("data/datasets_ultra/unified_4class_v2/labels_all")
    b_pairs = collect_pairs(b_img, b_lbl, stem_prefix="self_")
    if b_pairs:
        return b_img, b_lbl, "self_", "B:unified_4class_v2(self_ subset)"

    raise FileNotFoundError("SELF source not found: checked self_data and unified_4class_v2 self_ subset")


def discover_kitti_source() -> tuple[Path, Path, str]:
    candidates: list[tuple[Path, Path, str]] = [
        (
            Path("data/datasets_ultra/kitti_4class/images_all"),
            Path("data/datasets_ultra/kitti_4class/labels_all"),
            "A:data/datasets_ultra/kitti_4class",
        ),
        (
            Path("data/datasets_ultra/kitti_semantic_yolo_seg/images_all"),
            Path("data/datasets_ultra/kitti_semantic_yolo_seg/labels_all"),
            "B:data/datasets_ultra/kitti_semantic_yolo_seg",
        ),
    ]

    for img, lbl, src in candidates:
        if collect_pairs(img, lbl):
            return img, lbl, src

    # C) search under data/datasets_ultra for directory containing "kitti" with images_all/labels_all.
    root = Path("data/datasets_ultra")
    if root.exists():
        for d in sorted(root.iterdir()):
            if not d.is_dir():
                continue
            if "kitti" not in d.name.lower():
                continue
            img = d / "images_all"
            lbl = d / "labels_all"
            if collect_pairs(img, lbl):
                return img, lbl, f"C:search({d})"

    raise FileNotFoundError("KITTI source not found under known candidates")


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


def normalize_stem(stem: str, source: str) -> str:
    if source == "self" and stem.startswith("self_"):
        return stem[len("self_") :]
    if source == "kitti" and stem.startswith("kitti_"):
        return stem[len("kitti_") :]
    return stem


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def safe_copy_with_unique_stem(
    img_src: Path,
    lbl_src: Path,
    source: str,
    taken_stems: set[str],
    out_images: Path,
    out_labels: Path,
) -> str:
    prefix = "self_" if source == "self" else "kitti_"
    base = normalize_stem(img_src.stem, source)
    new_stem = f"{prefix}{base}"
    if new_stem in taken_stems:
        i = 1
        while f"{new_stem}_{i}" in taken_stems:
            i += 1
        new_stem = f"{new_stem}_{i}"
    taken_stems.add(new_stem)

    out_img = out_images / f"{new_stem}{img_src.suffix.lower()}"
    out_lbl = out_labels / f"{new_stem}.txt"
    shutil.copy2(img_src, out_img)
    shutil.copy2(lbl_src, out_lbl)
    return out_img.name


def main() -> int:
    args = parse_args()
    out_root = Path(args.out_root)
    out_images = out_root / "images_all"
    out_labels = out_root / "labels_all"
    manifest = out_root / "manifest.csv"
    stats_md = out_root / "dataset_stats.md"

    if args.self_images_all and args.self_labels_all:
        self_images = Path(args.self_images_all)
        self_labels = Path(args.self_labels_all)
        self_filter = ""
        self_src_note = "manual override"
    else:
        self_images, self_labels, self_filter, self_src_note = discover_self_source()

    if args.kitti_images_all and args.kitti_labels_all:
        kitti_images = Path(args.kitti_images_all)
        kitti_labels = Path(args.kitti_labels_all)
        kitti_src_note = "manual override"
    else:
        kitti_images, kitti_labels, kitti_src_note = discover_kitti_source()

    self_pairs = collect_pairs(self_images, self_labels, stem_prefix=self_filter)
    kitti_pairs = collect_pairs(kitti_images, kitti_labels)
    if not self_pairs:
        print(f"[ERROR] no SELF pairs found from {self_images}")
        return 2
    if not kitti_pairs:
        print(f"[ERROR] no KITTI pairs found from {kitti_images}")
        return 2

    print(f"[INFO] SELF source: {self_src_note} -> {self_images} / {self_labels}")
    print(f"[INFO] KITTI source: {kitti_src_note} -> {kitti_images} / {kitti_labels}")
    print("[INFO] ADE excluded: True (ADE20K is not used for unified_4class_v3 merge)")

    ensure_empty_dir(out_images)
    ensure_empty_dir(out_labels)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    taken: set[str] = set()
    images_self = 0
    images_kitti = 0
    stairs_images_self = 0
    stairs_images_kitti = 0
    cls_counts = {"0": 0, "1": 0, "2": 0, "3": 0}

    with manifest.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["new_name", "source", "original_path"])

        for img, lbl in self_pairs:
            new_name = safe_copy_with_unique_stem(img, lbl, "self", taken, out_images, out_labels)
            writer.writerow([new_name, "self", str(img)])
            images_self += 1
            if has_stairs(lbl):
                stairs_images_self += 1
            for cid in parse_class_ids(lbl):
                cls_counts[str(cid)] += 1

        for img, lbl in kitti_pairs:
            new_name = safe_copy_with_unique_stem(img, lbl, "kitti", taken, out_images, out_labels)
            writer.writerow([new_name, "kitti", str(img)])
            images_kitti += 1
            if has_stairs(lbl):
                stairs_images_kitti += 1
            for cid in parse_class_ids(lbl):
                cls_counts[str(cid)] += 1

    images_total = images_self + images_kitti
    lines = [
        "# unified_4class_v3 dataset stats",
        "",
        f"- ADE excluded: `True`",
        f"- self_source: `{self_images}`",
        f"- kitti_source: `{kitti_images}`",
        f"- images_total: `{images_total}`",
        f"- images_self: `{images_self}`",
        f"- images_kitti: `{images_kitti}`",
        f"- stairs_images_self: `{stairs_images_self}`",
        f"- stairs_images_kitti: `{stairs_images_kitti}`",
        f"- per_class_instance_counts: `{cls_counts}`",
        "",
    ]
    stats_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[INFO] images_total: {images_total}")
    print(f"[INFO] images_self: {images_self}")
    print(f"[INFO] images_kitti: {images_kitti}")
    print(f"[INFO] stairs_images_self: {stairs_images_self}")
    print(f"[INFO] stairs_images_kitti: {stairs_images_kitti}")
    print(f"[INFO] manifest: {manifest}")
    print(f"[INFO] stats: {stats_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
