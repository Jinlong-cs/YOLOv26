#!/usr/bin/env python3
"""Convert ADE20K semantic masks to 4-class YOLO segmentation polygons."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from common import (
    IMAGE_EXTS,
    build_raw_to_target_mapping,
    copy_image,
    detect_ade20k_root,
    ensure_clean_dir,
    list_files,
    load_target_names,
    load_yaml,
    mask_to_yolo_lines,
    parse_objectinfo150,
    remap_mask,
    resolve_priority_masks,
    write_class_csv,
    write_label_file,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert ADE20K to Ultralytics YOLO-seg 4-class labels.")
    parser.add_argument("--raw_root", default="", help="ADE20K raw root (auto from map or search if omitted)")
    parser.add_argument("--map", default="configs/dataset_maps/ade20k_map.yaml", help="Mapping YAML")
    parser.add_argument("--out_root", default="data/datasets_ultra/ade20k_4class", help="Output root")
    parser.add_argument("--max_samples", type=int, default=0, help="Max samples to convert (0 = all)")
    parser.add_argument("--min_area", type=int, default=300, help="Min contour area")
    parser.add_argument("--epsilon_ratio", type=float, default=0.002, help="Polygon simplification epsilon ratio")
    parser.add_argument(
        "--split_mode",
        choices=["training", "validation", "both"],
        default="both",
        help="Which ADE split(s) to convert",
    )
    parser.add_argument("--clean", action="store_true", help="Remove existing output files before conversion")
    parser.add_argument("--class_csv", default="logs/ade20k_class_list.csv", help="Write class id/name CSV")
    parser.add_argument("--log_json", default="", help="Optional JSON conversion summary path")
    return parser.parse_args()


def resolve_root(args: argparse.Namespace, map_cfg: dict[str, Any]) -> Path:
    if args.raw_root:
        return Path(args.raw_root)
    map_root = str(map_cfg.get("raw_root", "")).strip()
    if map_root:
        return Path(map_root)
    auto = detect_ade20k_root([Path("/workspace"), Path("/mnt")])
    if auto is None:
        raise FileNotFoundError("ADE20K root not found; provide --raw_root")
    return auto


def collect_pairs(root: Path, split_mode: str) -> list[tuple[str, Path, Path]]:
    pairs: list[tuple[str, Path, Path]] = []
    splits = ["training", "validation"] if split_mode == "both" else [split_mode]
    for split in splits:
        img_dir = root / "images" / split
        ann_dir = root / "annotations" / split
        images = list_files(img_dir, IMAGE_EXTS)
        for img in images:
            ann = ann_dir / f"{img.stem}.png"
            if not ann.exists():
                continue
            pairs.append((split, img, ann))
    return pairs


def main() -> int:
    args = parse_args()
    map_cfg = load_yaml(Path(args.map))
    names = load_target_names(map_cfg)
    class_ids = sorted(names.keys())
    priority = [int(x) for x in map_cfg.get("priority", [1, 3, 2, 0])]

    root = resolve_root(args, map_cfg)
    if not root.exists():
        print(f"[ERROR] ADE20K root does not exist: {root}")
        return 2

    class_source = Path(str(map_cfg.get("class_name_source", root / "objectInfo150.txt")))
    if not class_source.is_absolute():
        class_source = Path.cwd() / class_source
    raw_id_to_name = parse_objectinfo150(class_source)
    if raw_id_to_name:
        write_class_csv(Path(args.class_csv), raw_id_to_name)

    raw_to_target, default_target, ignore_ids = build_raw_to_target_mapping(map_cfg, raw_id_to_name)

    pairs = collect_pairs(root, args.split_mode)
    if not pairs:
        print(f"[ERROR] No ADE20K image/annotation pairs found under {root}")
        return 2
    if args.max_samples > 0:
        pairs = pairs[: args.max_samples]

    out_root = Path(args.out_root)
    images_out = out_root / "images_all"
    labels_out = out_root / "labels_all"
    ensure_clean_dir(images_out, IMAGE_EXTS if args.clean else None)
    ensure_clean_dir(labels_out, {".txt"} if args.clean else None)

    manifest_path = out_root / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "dataset": "ADE20K",
        "raw_root": str(root),
        "out_root": str(out_root),
        "samples_requested": args.max_samples,
        "pairs_converted": 0,
        "empty_labels": 0,
        "read_failures": 0,
        "class_line_counts": {int(cid): 0 for cid in class_ids},
        "mapping_size": len(raw_to_target),
        "default_target": int(default_target),
        "ignore_raw_ids": sorted(int(x) for x in ignore_ids),
    }

    with manifest_path.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.writer(mf)
        writer.writerow(["dataset", "split", "image_src", "mask_src", "image_out", "label_out"])

        for split, img_path, ann_path in tqdm(pairs, desc="convert-ade20k", unit="img"):
            image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(ann_path), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None:
                summary["read_failures"] += 1
                continue

            if mask.ndim == 3:
                mask = mask[:, :, 0]
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

            remapped = remap_mask(mask.astype(np.int32), raw_to_target, default_target, ignore_ids)
            class_masks = {cid: (remapped == cid) for cid in class_ids}
            class_masks = resolve_priority_masks(class_masks, priority, class_ids)

            lines_with_area: list[tuple[float, str, int]] = []
            h, w = image.shape[:2]
            for cid in class_ids:
                polys = mask_to_yolo_lines(
                    class_masks[cid].astype(np.uint8) * 255,
                    class_id=cid,
                    width=w,
                    height=h,
                    min_area=args.min_area,
                    epsilon_ratio=args.epsilon_ratio,
                )
                for area, line in polys:
                    lines_with_area.append((area, line, cid))

            lines_with_area.sort(key=lambda x: (x[2], -x[0], x[1]))
            lines = [line for _, line, _ in lines_with_area]

            out_image = images_out / img_path.name
            out_label = labels_out / f"{img_path.stem}.txt"
            copy_image(img_path, out_image)
            write_label_file(out_label, lines)

            if not lines:
                summary["empty_labels"] += 1
            for _, _, cid in lines_with_area:
                summary["class_line_counts"][int(cid)] += 1

            writer.writerow(
                [
                    "ADE20K",
                    split,
                    str(img_path),
                    str(ann_path),
                    out_image.name,
                    out_label.name,
                ]
            )
            summary["pairs_converted"] += 1

    print("[ADE20K convert] summary")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.log_json:
        p = Path(args.log_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[INFO] wrote log: {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
