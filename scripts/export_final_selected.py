#!/usr/bin/env python3
"""Export final selected dataset from manual review_table.csv actions."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export keep/relabel samples from review table.")
    parser.add_argument("--review_csv", default="data/self_data/review_pack_rampfix/tables/review_table.csv")
    parser.add_argument("--review_root", default="data/self_data/review_pack_rampfix")
    parser.add_argument("--out_keep", default="data/self_data/final_selected")
    parser.add_argument("--out_relabel", default="data/self_data/needs_relabel")
    parser.add_argument("--mode", choices=["copy", "symlink"], default="symlink")
    return parser.parse_args()


def ensure_clean_dir(path: Path) -> None:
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


def norm_action(action: str, split: str) -> str:
    a = (action or "").strip().lower()
    if a in {"keep"}:
        return "keep"
    if a in {"drop", "reject"}:
        return "drop"
    if a in {"relabel", "needs_relabel", "need_relabel", "needs-relabel"}:
        return "relabel"
    # default when empty/unknown
    if split == "clean":
        return "keep"
    return "drop"


def main() -> int:
    args = parse_args()
    review_csv = Path(args.review_csv)
    review_root = Path(args.review_root)
    images_root = review_root / "images_all"
    labels_root = review_root / "labels_all"

    if not review_csv.exists():
        print(f"[ERROR] review_csv not found: {review_csv}")
        return 2
    if not images_root.exists() or not labels_root.exists():
        print(f"[ERROR] review_root images/labels not found: {review_root}")
        return 2

    keep_img_out = Path(args.out_keep) / "images_all"
    keep_lbl_out = Path(args.out_keep) / "labels_all"
    rel_img_out = Path(args.out_relabel) / "images_all"
    rel_lbl_out = Path(args.out_relabel) / "labels_all"
    ensure_clean_dir(keep_img_out)
    ensure_clean_dir(keep_lbl_out)
    ensure_clean_dir(rel_img_out)
    ensure_clean_dir(rel_lbl_out)

    stats = {
        "keep": 0,
        "drop": 0,
        "relabel": 0,
        "missing_image": 0,
        "missing_label": 0,
    }

    with review_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            image_name = row.get("image_name", "").strip()
            image_stem = row.get("image_stem", "").strip() or Path(image_name).stem
            split = row.get("split", "").strip().lower()
            action = norm_action(row.get("review_action", ""), split)

            src_img = Path(row.get("image_path", "").strip()) if row.get("image_path", "").strip() else (images_root / image_name)
            if not src_img.exists():
                # fallback by stem
                candidates = sorted(images_root.glob(f"{image_stem}.*"))
                src_img = candidates[0] if candidates else src_img
            src_lbl = Path(row.get("label_path", "").strip()) if row.get("label_path", "").strip() else (labels_root / f"{image_stem}.txt")
            if not src_lbl.exists():
                src_lbl = labels_root / f"{image_stem}.txt"

            if action == "drop":
                stats["drop"] += 1
                continue

            if not src_img.exists():
                stats["missing_image"] += 1
                continue
            if not src_lbl.exists():
                stats["missing_label"] += 1
                continue

            if action == "keep":
                place(src_img, keep_img_out / src_img.name, args.mode)
                place(src_lbl, keep_lbl_out / src_lbl.name, args.mode)
                stats["keep"] += 1
            elif action == "relabel":
                place(src_img, rel_img_out / src_img.name, args.mode)
                place(src_lbl, rel_lbl_out / src_lbl.name, args.mode)
                stats["relabel"] += 1
            else:
                stats["drop"] += 1

    print(f"[INFO] export mode: {args.mode}")
    print(f"[INFO] keep -> {Path(args.out_keep)} (count={stats['keep']})")
    print(f"[INFO] relabel -> {Path(args.out_relabel)} (count={stats['relabel']})")
    print(f"[INFO] drop count: {stats['drop']}")
    if stats["missing_image"] or stats["missing_label"]:
        print(f"[WARN] missing_image={stats['missing_image']} missing_label={stats['missing_label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
