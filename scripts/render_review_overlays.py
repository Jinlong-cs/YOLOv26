#!/usr/bin/env python3
"""Render full-review overlays with metrics text from review_table.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PALETTE = {
    0: (60, 180, 75),
    1: (75, 25, 230),
    2: (0, 130, 200),
    3: (245, 130, 48),
}
CLASS_NAME = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "other_obstacle",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render review overlays for all samples.")
    parser.add_argument("--images_dir", default="data/self_data/review_pack_rampfix/images_all")
    parser.add_argument("--labels_dir", default="data/self_data/review_pack_rampfix/labels_all")
    parser.add_argument("--table_csv", default="data/self_data/review_pack_rampfix/tables/review_table.csv")
    parser.add_argument("--out_dir", default="data/self_data/review_pack_rampfix/overlays_all")
    parser.add_argument("--max_n", type=int, default=0, help="0 means all")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def parse_label(path: Path) -> list[tuple[int, np.ndarray]]:
    out: list[tuple[int, np.ndarray]] = []
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            cid = int(float(parts[0]))
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        except Exception:  # noqa: BLE001
            continue
        if cid not in CLASS_NAME or coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        if len(pts) < 3:
            continue
        out.append((cid, pts))
    return out


def to_masks(instances: list[tuple[int, np.ndarray]], h: int, w: int) -> dict[int, np.ndarray]:
    masks = {cid: np.zeros((h, w), dtype=np.uint8) for cid in CLASS_NAME}
    for cid, pts_norm in instances:
        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            continue
        cv2.fillPoly(masks[cid], [pts], 1)
    return masks


def load_table(table_csv: Path) -> dict[str, dict[str, str]]:
    by_stem: dict[str, dict[str, str]] = {}
    with table_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            stem = row.get("image_stem", "").strip() or Path(row.get("image_name", "")).stem
            if not stem:
                continue
            by_stem[stem] = row
    return by_stem


def draw_overlay(
    img: np.ndarray,
    masks: dict[int, np.ndarray],
    row: dict[str, str],
) -> np.ndarray:
    h, w = img.shape[:2]
    overlay = img.copy()
    out = img.copy()

    # masks + contours
    for cid, mask in masks.items():
        color = PALETTE[cid]
        overlay[mask > 0] = (0.65 * overlay[mask > 0] + 0.35 * np.array(color, dtype=np.float32)).astype(np.uint8)

        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 20:
                continue
            cv2.drawContours(out, [c], -1, color, 1, cv2.LINE_AA)

    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)

    # top-half split
    top_h = h // 2
    cv2.line(out, (0, top_h), (w - 1, top_h), (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "top-half split", (10, max(20, top_h - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    split = row.get("split", "")
    risk = row.get("risk_score", "")
    trig = row.get("triggers", "")
    trig_disp = trig if len(trig) <= 80 else trig[:77] + "..."
    ramp = row.get("ramp_exempted", "")
    dri = row.get("drivable_ratio", "")
    dri_top = row.get("drivable_top_area_ratio", "")
    other = row.get("other_ratio", "")
    edge = row.get("edge_density", "")
    stairs = row.get("stairs_ratio", "")
    guard = row.get("guardrail_ratio", "")

    lines = [
        f"split={split} risk={risk} ramp_exempted={ramp}",
        f"triggers={trig_disp if trig_disp else 'none'}",
        f"drivable={dri} drivable_top_area={dri_top}",
        f"other={other} edge={edge}",
        f"stairs={stairs} guardrail={guard}",
    ]

    y = 24
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
        y += 22
    return out


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    table_csv = Path(args.table_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not images_dir.exists():
        print(f"[ERROR] images_dir not found: {images_dir}")
        return 2
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2
    if not table_csv.exists():
        print(f"[ERROR] table_csv not found: {table_csv}")
        return 2

    table = load_table(table_csv)
    images = list_images(images_dir)
    if args.max_n > 0:
        images = images[: args.max_n]

    written = 0
    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        row = table.get(img_path.stem, {})
        instances = parse_label(lbl_path)
        masks = to_masks(instances, img.shape[0], img.shape[1])
        out = draw_overlay(img, masks, row)
        out_path = out_dir / f"{img_path.stem}.jpg"
        if cv2.imwrite(str(out_path), out):
            written += 1
        if idx % 200 == 0:
            print(f"[INFO] rendered {idx}/{len(images)}")

    print(f"[INFO] rendered overlays: {written}/{len(images)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
