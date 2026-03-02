#!/usr/bin/env python3
"""Export keep/relabel subsets from fullpack v4 review table."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export selected subsets from dataset_v4_fullpack review table")
    p.add_argument("--review_csv", default="data/self_data/dataset_v4_fullpack/tables/review_table.csv")
    p.add_argument("--review_root", default="data/self_data/dataset_v4_fullpack")
    p.add_argument("--out_keep", default="data/self_data/final_selected_v4")
    p.add_argument("--out_relabel", default="data/self_data/needs_relabel_v4")
    p.add_argument("--mode", choices=["copy", "symlink"], default="copy")
    return p.parse_args()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    args = parse_args()
    review_csv = Path(args.review_csv)
    review_root = Path(args.review_root)

    if not review_csv.exists():
        print(f"[ERROR] review_csv not found: {review_csv}")
        return 2
    if not review_root.exists():
        print(f"[ERROR] review_root not found: {review_root}")
        return 2

    images_root = review_root / "images_all"
    labels_root = review_root / "labels_all"
    overlays_root = review_root / "overlays_all"
    if not images_root.exists() or not labels_root.exists():
        print("[ERROR] review_root missing images_all/labels_all")
        return 2

    keep_img = Path(args.out_keep) / "images_all"
    keep_lbl = Path(args.out_keep) / "labels_all"
    keep_ovr = Path(args.out_keep) / "overlays_all"
    rel_img = Path(args.out_relabel) / "images_all"
    rel_lbl = Path(args.out_relabel) / "labels_all"
    rel_ovr = Path(args.out_relabel) / "overlays_all"

    for d in [keep_img, keep_lbl, keep_ovr, rel_img, rel_lbl, rel_ovr]:
        reset_dir(d)

    keep_n = 0
    relabel_n = 0
    drop_n = 0

    with review_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            image_name = (row.get("image_name", "") or "").strip()
            if not image_name:
                continue
            action = (row.get("review_action", "") or "").strip().lower()
            if action not in {"keep", "drop", "relabel"}:
                continue

            stem = Path(image_name).stem
            src_img = images_root / image_name
            src_lbl = labels_root / f"{stem}.txt"
            src_ovr = overlays_root / f"{stem}.jpg"

            if action == "keep":
                if src_img.exists():
                    place(src_img, keep_img / src_img.name, args.mode)
                if src_lbl.exists():
                    place(src_lbl, keep_lbl / src_lbl.name, args.mode)
                if src_ovr.exists():
                    place(src_ovr, keep_ovr / src_ovr.name, args.mode)
                keep_n += 1
            elif action == "relabel":
                if src_img.exists():
                    place(src_img, rel_img / src_img.name, args.mode)
                if src_lbl.exists():
                    place(src_lbl, rel_lbl / src_lbl.name, args.mode)
                if src_ovr.exists():
                    place(src_ovr, rel_ovr / src_ovr.name, args.mode)
                relabel_n += 1
            else:
                drop_n += 1

    print(f"[INFO] keep: {keep_n}")
    print(f"[INFO] relabel: {relabel_n}")
    print(f"[INFO] drop: {drop_n}")
    print(f"[INFO] out_keep: {Path(args.out_keep)}")
    print(f"[INFO] out_relabel: {Path(args.out_relabel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
