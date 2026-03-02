#!/usr/bin/env python3
"""Score SAM3 auto-label quality and mine suspicious samples for fast manual review."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "wall_or_solid_obstacle",
}
PALETTE = {
    0: (60, 180, 75),
    1: (75, 25, 230),
    2: (0, 130, 200),
    3: (245, 130, 48),
}


@dataclass
class SampleMetrics:
    image_name: str
    image_path: str
    label_path: str
    label_exists: bool
    width: int
    height: int
    drivable_ratio: float
    drivable_top_ratio: float
    drivable_top_area_ratio: float
    wall_ratio: float
    other_ratio: float
    stairs_ratio: float
    guardrail_ratio: float
    stairs_top_ratio: float
    edge_density: float
    drivable_cc_area_ratio: float
    drivable_cc_touches_bottom: bool
    drivable_cc_reaches_top_half: bool
    ramp_exempted: bool
    risk_score: int
    triggers: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label quality filter for SAM3 auto-labeled YOLO-seg data.")
    parser.add_argument("--images_dir", default="data/self_data/frames/images_all")
    parser.add_argument("--labels_dir", default="data/self_data/frames/labels_v4")
    parser.add_argument("--out_dir", default="reports/label_quality")
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--mid_k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drivable_top_thr", type=float, default=0.15)
    parser.add_argument("--drivable_full_thr", type=float, default=0.75)
    parser.add_argument("--wall_low_thr", type=float, default=0.01)
    parser.add_argument("--other_low_thr", type=float, default=-1.0, help=argparse.SUPPRESS)
    parser.add_argument("--edge_thr", type=float, default=0.08)
    parser.add_argument("--ramp_cc_min_ratio", type=float, default=0.05)
    parser.add_argument("--ramp_bottom_y_ratio", type=float, default=0.95)
    parser.add_argument("--ramp_top_y_ratio", type=float, default=0.50)
    parser.add_argument("--save_overlays", dest="save_overlays", action="store_true")
    parser.add_argument("--no_save_overlays", dest="save_overlays", action="store_false")
    parser.add_argument("--export_clean", action="store_true", default=False)
    parser.add_argument("--clean_out_dir", default="data/self_data/clean_filtered")
    parser.add_argument("--max_n", type=int, default=0, help="Optional limit for quick runs (0 = all)")
    parser.set_defaults(save_overlays=True)
    return parser.parse_args()


def list_image_files(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def count_pairs(images_dir: Path, labels_dir: Path) -> int:
    if not images_dir.exists() or not labels_dir.exists():
        return 0
    c = 0
    for img in list_image_files(images_dir):
        if (labels_dir / f"{img.stem}.txt").exists():
            c += 1
    return c


def detect_self_dirs() -> tuple[Path, Path, str]:
    root = Path("data/self_data")
    if not root.exists():
        raise FileNotFoundError("data/self_data not found")

    exact_images = root / "frames" / "images_all"
    exact_labels = root / "frames" / "labels_v4"
    if exact_images.exists() and exact_labels.exists() and count_pairs(exact_images, exact_labels) > 0:
        return exact_images, exact_labels, "exact:data/self_data/frames/{images_all,labels_v4}"

    exact_labels_fallback = root / "frames" / "labels_all"
    if exact_images.exists() and exact_labels_fallback.exists() and count_pairs(exact_images, exact_labels_fallback) > 0:
        return exact_images, exact_labels_fallback, "fallback:data/self_data/frames/{images_all,labels_all}"

    image_dirs: list[Path] = []
    label_dirs: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        n = p.name.lower()
        if "image" in n:
            image_dirs.append(p)
        if "label" in n:
            label_dirs.append(p)

    best: tuple[int, Path, Path, str] | None = None
    # Prefer sibling pairs first.
    for img_dir in image_dirs:
        sib_v4 = img_dir.parent / "labels_v4"
        sib_all = img_dir.parent / "labels_all"
        candidates: list[Path] = []
        if sib_v4.exists():
            candidates.append(sib_v4)
        if sib_all.exists():
            candidates.append(sib_all)
        for lbl_dir in candidates:
            pairs = count_pairs(img_dir, lbl_dir)
            score = pairs + 500 + (100 if lbl_dir.name == "labels_v4" else 0)
            if pairs > 0 and (best is None or score > best[0]):
                best = (score, img_dir, lbl_dir, "auto:sibling labels_v4/labels_all")

    # Fallback to best scoring image/label pair.
    for img_dir in image_dirs:
        for lbl_dir in label_dirs:
            pairs = count_pairs(img_dir, lbl_dir)
            if pairs == 0:
                continue
            score = pairs
            if img_dir.name == "images_all":
                score += 200
            if lbl_dir.name == "labels_all":
                score += 200
            if "frames" in str(img_dir):
                score += 30
            if img_dir.parent == lbl_dir.parent:
                score += 50
            if best is None or score > best[0]:
                best = (score, img_dir, lbl_dir, "auto:best_scored_pair")

    if best is None:
        raise FileNotFoundError("could not auto-detect images_all/labels_all under data/self_data")
    return best[1], best[2], best[3]


def resolve_dirs(images_arg: str, labels_arg: str) -> tuple[Path, Path, str]:
    images_dir = Path(images_arg)
    labels_dir = Path(labels_arg)
    if images_dir.exists() and labels_dir.exists():
        return images_dir, labels_dir, "user/default args"

    # If one exists, try sibling default.
    if images_dir.exists() and not labels_dir.exists():
        sibling = images_dir.parent / "labels_v4"
        if sibling.exists():
            return images_dir, sibling, "resolved labels_dir from sibling labels_v4"
        sibling = images_dir.parent / "labels_all"
        if sibling.exists():
            return images_dir, sibling, "resolved labels_dir from sibling labels_all"
    if labels_dir.exists() and not images_dir.exists():
        sibling = labels_dir.parent / "images_all"
        if sibling.exists():
            return sibling, labels_dir, "resolved images_dir from sibling images_all"

    auto_img, auto_lbl, reason = detect_self_dirs()
    return auto_img, auto_lbl, f"auto-detected ({reason})"


def parse_label_instances(label_path: Path) -> list[tuple[int, np.ndarray]]:
    instances: list[tuple[int, np.ndarray]] = []
    if not label_path.exists():
        return instances
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            cid = int(float(parts[0]))
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        except ValueError:
            continue
        if cid not in CLASS_NAMES:
            continue
        if coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        if len(pts) < 3:
            continue
        instances.append((cid, pts))
    return instances


def instances_to_class_masks(instances: list[tuple[int, np.ndarray]], h: int, w: int) -> dict[int, np.ndarray]:
    masks: dict[int, np.ndarray] = {cid: np.zeros((h, w), dtype=np.uint8) for cid in CLASS_NAMES}
    for cid, pts_norm in instances:
        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            continue
        cv2.fillPoly(masks[cid], [pts], 1)
    return masks


def drivable_connectivity_stats(
    drivable_mask_bool: np.ndarray,
    min_cc_ratio: float,
    bottom_y_ratio: float,
    top_y_ratio: float,
) -> tuple[bool, float, bool, bool]:
    """Return ramp-like flag and largest drivable connected-component stats.

    Ramp-like condition:
    - largest drivable CC touches near-bottom rows
    - and reaches top-half rows
    - and has enough area ratio
    """
    h, w = drivable_mask_bool.shape[:2]
    total = float(max(1, h * w))
    mask_u8 = (drivable_mask_bool.astype(np.uint8) * 255)
    if mask_u8.max() == 0:
        return False, 0.0, False, False

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return False, 0.0, False, False

    # Largest non-background CC.
    cc_areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = int(np.argmax(cc_areas)) + 1
    area = float(stats[max_idx, cv2.CC_STAT_AREA])
    area_ratio = area / total

    ys = np.where(labels == max_idx)[0]
    if ys.size == 0:
        return False, area_ratio, False, False

    y_min = float(ys.min())
    y_max = float(ys.max())
    touches_bottom = y_max >= (bottom_y_ratio * max(1, h - 1))
    reaches_top_half = y_min <= (top_y_ratio * max(1, h - 1))
    is_ramp_like = bool(area_ratio >= min_cc_ratio and touches_bottom and reaches_top_half)
    return is_ramp_like, area_ratio, bool(touches_bottom), bool(reaches_top_half)


def compute_metrics(
    image: np.ndarray,
    masks: dict[int, np.ndarray],
    args: argparse.Namespace,
) -> tuple[dict[str, float | bool], int, list[str]]:
    h, w = image.shape[:2]
    total = float(h * w)
    top_h = h // 2
    top_area = float(max(1, top_h * w))

    drivable = masks[0].astype(bool)
    stairs = masks[1].astype(bool)
    guardrail = masks[2].astype(bool)
    wall = masks[3].astype(bool)

    drivable_pixels = float(drivable.sum())
    stairs_pixels = float(stairs.sum())
    guardrail_pixels = float(guardrail.sum())
    wall_pixels = float(wall.sum())

    drivable_top_pixels = float(drivable[:top_h, :].sum())
    stairs_top_pixels = float(stairs[:top_h, :].sum())

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float((edges > 0).sum() / total)

    drivable_ratio = float(drivable_pixels / total)
    drivable_top_ratio = float(drivable_top_pixels / max(1.0, drivable_pixels))
    drivable_top_area_ratio = float(drivable_top_pixels / top_area)
    wall_ratio = float(wall_pixels / total)
    other_ratio = wall_ratio
    stairs_ratio = float(stairs_pixels / total)
    guardrail_ratio = float(guardrail_pixels / total)
    stairs_top_ratio = float(stairs_top_pixels / max(1.0, stairs_pixels))

    ramp_like, cc_area_ratio, cc_touches_bottom, cc_reaches_top_half = drivable_connectivity_stats(
        drivable,
        min_cc_ratio=args.ramp_cc_min_ratio,
        bottom_y_ratio=args.ramp_bottom_y_ratio,
        top_y_ratio=args.ramp_top_y_ratio,
    )

    score = 0
    triggers: list[str] = []
    ramp_exempted = False

    # Rule intent: drivable on the top-half often catches ceiling/upper-wall false positives.
    if drivable_top_area_ratio > args.drivable_top_thr:
        if ramp_like:
            # Exempt connected drivable that plausibly represents ramp/uphill surfaces.
            ramp_exempted = True
            triggers.append("R1_ramp_exempted")
        else:
            score += 2
            triggers.append("R1_drivable_top_area_high")

    # Rule intent: drivable covering most of image is suspicious for indoor/self scenes.
    if drivable_ratio > args.drivable_full_thr:
        score += 2
        triggers.append("R2_drivable_full_high")

    wall_low_thr = args.wall_low_thr if args.other_low_thr < 0 else args.other_low_thr
    # Rule intent: strong edges with almost no wall/surface obstacle may indicate missed class-3 labels.
    if wall_ratio < wall_low_thr and edge_density > args.edge_thr:
        score += 2
        triggers.append("R3_wall_too_low_vs_edges")

    # Rule intent: excessive guardrail area suggests semantic confusion (e.g., wide wall/fence spill).
    if guardrail_ratio > 0.20:
        score += 1
        triggers.append("R4_guardrail_too_large")

    # Rule intent: stairs should usually not dominate upper half; catches staircase-to-ceiling bleed.
    if stairs_ratio > 0.20 and stairs_top_ratio > 0.60:
        score += 1
        triggers.append("R5_stairs_top_heavy")

    metrics = {
        "drivable_ratio": drivable_ratio,
        "drivable_top_ratio": drivable_top_ratio,
        "drivable_top_area_ratio": drivable_top_area_ratio,
        "wall_ratio": wall_ratio,
        "other_ratio": other_ratio,
        "stairs_ratio": stairs_ratio,
        "guardrail_ratio": guardrail_ratio,
        "stairs_top_ratio": stairs_top_ratio,
        "edge_density": edge_density,
        "drivable_cc_area_ratio": float(cc_area_ratio),
        "drivable_cc_touches_bottom": bool(cc_touches_bottom),
        "drivable_cc_reaches_top_half": bool(cc_reaches_top_half),
        "ramp_exempted": bool(ramp_exempted),
    }
    return metrics, score, triggers


def draw_overlay(
    image: np.ndarray,
    masks: dict[int, np.ndarray],
    metrics: SampleMetrics,
    out_path: Path,
) -> None:
    h, w = image.shape[:2]
    overlay = image.copy()
    out = image.copy()

    for cid, mask in masks.items():
        color = PALETTE[cid]
        overlay[mask > 0] = (0.65 * overlay[mask > 0] + 0.35 * np.array(color, dtype=np.float32)).astype(np.uint8)

    out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
    top_h = h // 2
    cv2.line(out, (0, top_h), (w - 1, top_h), (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "top-half split", (10, max(20, top_h - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    txt = [
        f"risk={metrics.risk_score} triggers={','.join(metrics.triggers) if metrics.triggers else 'none'}",
        f"dri={metrics.drivable_ratio:.3f} dri_top_area={metrics.drivable_top_area_ratio:.3f}",
        f"wall={metrics.wall_ratio:.3f} edge={metrics.edge_density:.3f}",
        f"stairs={metrics.stairs_ratio:.3f} guardrail={metrics.guardrail_ratio:.3f}",
        f"ramp_exempted={metrics.ramp_exempted} cc_ratio={metrics.drivable_cc_area_ratio:.3f}",
    ]
    if metrics.ramp_exempted:
        txt.append("R1 top-half drivable but ramp-like connected -> exempt")
    y = 24
    for line in txt:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        y += 24

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


def write_list(path: Path, rows: list[SampleMetrics]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows, start=1):
            trigger_s = ",".join(r.triggers) if r.triggers else "none"
            f.write(
                f"{i:04d} {r.image_name} score={r.risk_score} "
                f"dri={r.drivable_ratio:.4f} dri_top={r.drivable_top_area_ratio:.4f} "
                f"wall={r.wall_ratio:.4f} edge={r.edge_density:.4f} "
                f"ramp_exempted={r.ramp_exempted} triggers={trigger_s}\n"
            )


def export_clean_dataset(clean_rows: list[SampleMetrics], clean_out_dir: Path) -> tuple[int, int]:
    out_images = clean_out_dir / "images_all"
    out_labels = clean_out_dir / "labels_all"
    if out_images.exists():
        shutil.rmtree(out_images)
    if out_labels.exists():
        shutil.rmtree(out_labels)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    copied_images = 0
    copied_labels = 0
    for r in clean_rows:
        src_img = Path(r.image_path)
        src_lbl = Path(r.label_path)
        dst_img = out_images / src_img.name
        dst_lbl = out_labels / src_lbl.name
        if src_img.exists():
            shutil.copy2(src_img, dst_img)
            copied_images += 1
        if src_lbl.exists():
            shutil.copy2(src_lbl, dst_lbl)
            copied_labels += 1
    return copied_images, copied_labels


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images_dir, labels_dir, source_reason = resolve_dirs(args.images_dir, args.labels_dir)
    print(f"[INFO] images_dir: {images_dir}")
    print(f"[INFO] labels_dir: {labels_dir}")
    print(f"[INFO] path_selection: {source_reason}")

    if not images_dir.exists():
        print(f"[ERROR] images_dir not found: {images_dir}")
        return 2
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2

    images = list_image_files(images_dir)
    if args.max_n > 0:
        images = images[: args.max_n]
    if not images:
        print("[ERROR] no images found")
        return 2

    rows: list[SampleMetrics] = []
    rule_counts = {
        "R1_drivable_top_area_high": 0,
        "R1_ramp_exempted": 0,
        "R2_drivable_full_high": 0,
        "R3_wall_too_low_vs_edges": 0,
        "R4_guardrail_too_large": 0,
        "R5_stairs_top_heavy": 0,
    }
    risk_hist: dict[str, int] = {}

    for idx, image_path in enumerate(images, start=1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[WARN] failed to read image, skip: {image_path}")
            continue
        h, w = image.shape[:2]
        label_path = labels_dir / f"{image_path.stem}.txt"
        instances = parse_label_instances(label_path)
        masks = instances_to_class_masks(instances, h, w)
        m, score, triggers = compute_metrics(image, masks, args)
        for t in triggers:
            rule_counts[t] += 1
        risk_hist[str(score)] = risk_hist.get(str(score), 0) + 1

        rows.append(
            SampleMetrics(
                image_name=image_path.name,
                image_path=str(image_path),
                label_path=str(label_path),
                label_exists=label_path.exists(),
                width=w,
                height=h,
                drivable_ratio=m["drivable_ratio"],
                drivable_top_ratio=m["drivable_top_ratio"],
                drivable_top_area_ratio=m["drivable_top_area_ratio"],
                wall_ratio=m["wall_ratio"],
                other_ratio=m["other_ratio"],
                stairs_ratio=m["stairs_ratio"],
                guardrail_ratio=m["guardrail_ratio"],
                stairs_top_ratio=m["stairs_top_ratio"],
                edge_density=m["edge_density"],
                drivable_cc_area_ratio=float(m["drivable_cc_area_ratio"]),
                drivable_cc_touches_bottom=bool(m["drivable_cc_touches_bottom"]),
                drivable_cc_reaches_top_half=bool(m["drivable_cc_reaches_top_half"]),
                ramp_exempted=bool(m["ramp_exempted"]),
                risk_score=score,
                triggers=triggers,
            )
        )
        if idx % 200 == 0:
            print(f"[INFO] processed {idx}/{len(images)}")

    if not rows:
        print("[ERROR] no valid samples processed")
        return 2

    rows_sorted = sorted(
        rows,
        key=lambda r: (
            -r.risk_score,
            -len(r.triggers),
            -r.drivable_top_area_ratio,
            -r.drivable_ratio,
            r.other_ratio,
            -r.edge_density,
        ),
    )

    high_candidates = [r for r in rows_sorted if not r.ramp_exempted]
    top_k = max(0, min(args.top_k, len(high_candidates)))
    high_rows = high_candidates[:top_k]
    high_names = {r.image_name for r in high_rows}

    remaining = [r for r in rows if r.image_name not in high_names]
    rnd = random.Random(args.seed)
    mid_k = max(0, min(args.mid_k, len(remaining)))
    mid_rows = rnd.sample(remaining, mid_k) if mid_k > 0 else []
    mid_rows = sorted(mid_rows, key=lambda r: r.image_name)
    mid_names = {r.image_name for r in mid_rows}

    clean_rows = [r for r in rows if r.image_name not in high_names and r.image_name not in mid_names]
    clean_rows = sorted(clean_rows, key=lambda r: r.image_name)

    # Full CSV
    csv_path = out_dir / "label_quality.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_name",
                "image_path",
                "label_path",
                "label_exists",
                "width",
                "height",
                "drivable_ratio",
                "drivable_top_ratio",
                "drivable_top_area_ratio",
                "wall_ratio",
                "other_ratio",
                "stairs_ratio",
                "guardrail_ratio",
                "stairs_top_ratio",
                "edge_density",
                "drivable_cc_area_ratio",
                "drivable_cc_touches_bottom",
                "drivable_cc_reaches_top_half",
                "ramp_exempted",
                "risk_score",
                "triggers",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.image_name,
                    r.image_path,
                    r.label_path,
                    int(r.label_exists),
                    r.width,
                    r.height,
                    f"{r.drivable_ratio:.6f}",
                    f"{r.drivable_top_ratio:.6f}",
                    f"{r.drivable_top_area_ratio:.6f}",
                    f"{r.wall_ratio:.6f}",
                    f"{r.other_ratio:.6f}",
                    f"{r.stairs_ratio:.6f}",
                    f"{r.guardrail_ratio:.6f}",
                    f"{r.stairs_top_ratio:.6f}",
                    f"{r.edge_density:.6f}",
                    f"{r.drivable_cc_area_ratio:.6f}",
                    int(r.drivable_cc_touches_bottom),
                    int(r.drivable_cc_reaches_top_half),
                    int(r.ramp_exempted),
                    r.risk_score,
                    ",".join(r.triggers),
                ]
            )

    write_list(out_dir / "high_risk.txt", high_rows)
    write_list(out_dir / "mid_risk.txt", mid_rows)
    with (out_dir / "clean.txt").open("w", encoding="utf-8") as f:
        for r in clean_rows:
            f.write(f"{r.image_name}\n")

    if args.save_overlays:
        high_dir = out_dir / "suspects" / "high"
        mid_dir = out_dir / "suspects" / "mid"
        ramp_dir = out_dir / "suspects" / "ramp_exempted"
        for i, r in enumerate(high_rows, start=1):
            image = cv2.imread(r.image_path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            masks = instances_to_class_masks(parse_label_instances(Path(r.label_path)), image.shape[0], image.shape[1])
            draw_overlay(image, masks, r, high_dir / f"{i:04d}_{Path(r.image_name).stem}_s{r.risk_score}.jpg")
        for i, r in enumerate(mid_rows, start=1):
            image = cv2.imread(r.image_path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            masks = instances_to_class_masks(parse_label_instances(Path(r.label_path)), image.shape[0], image.shape[1])
            draw_overlay(image, masks, r, mid_dir / f"{i:04d}_{Path(r.image_name).stem}_s{r.risk_score}.jpg")
        ramp_rows = sorted(
            [r for r in rows if r.ramp_exempted],
            key=lambda x: (-x.drivable_top_area_ratio, -x.drivable_cc_area_ratio, x.image_name),
        )[:10]
        for i, r in enumerate(ramp_rows, start=1):
            image = cv2.imread(r.image_path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            masks = instances_to_class_masks(parse_label_instances(Path(r.label_path)), image.shape[0], image.shape[1])
            draw_overlay(image, masks, r, ramp_dir / f"{i:04d}_{Path(r.image_name).stem}_exempt.jpg")

    copied_images = 0
    copied_labels = 0
    if args.export_clean:
        copied_images, copied_labels = export_clean_dataset(clean_rows, Path(args.clean_out_dir))

    trigger_rank = sorted(rule_counts.items(), key=lambda x: x[1], reverse=True)
    summary = {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "path_selection": source_reason,
        "num_images_processed": len(rows),
        "top_k": top_k,
        "mid_k": mid_k,
        "high_risk_count": len(high_rows),
        "mid_risk_count": len(mid_rows),
        "clean_count": len(clean_rows),
        "ramp_exempted_count": sum(1 for r in rows if r.ramp_exempted),
        "rule_trigger_counts": rule_counts,
        "risk_histogram": risk_hist,
        "top_triggered_rules": trigger_rank[:3],
        "thresholds": {
            "drivable_top_thr": args.drivable_top_thr,
            "drivable_full_thr": args.drivable_full_thr,
            "wall_low_thr": args.wall_low_thr if args.other_low_thr < 0 else args.other_low_thr,
            "edge_thr": args.edge_thr,
            "ramp_cc_min_ratio": args.ramp_cc_min_ratio,
            "ramp_bottom_y_ratio": args.ramp_bottom_y_ratio,
            "ramp_top_y_ratio": args.ramp_top_y_ratio,
        },
        "threshold_suggestions": {
            "note": "If high_risk is too large, increase drivable_top_thr and edge_thr slightly; if too small, decrease them.",
            "rule_rationale": {
                "R1/R2": "Catch ceiling/upper-wall mislabeled as drivable area.",
                "R1_exempt": "Do not penalize drivable that is connected from bottom to top-half with enough area (ramp-like uphill).",
                "R3": "Catch missed wall/solid-obstacle labeling when image has rich edges.",
                "R4": "Catch oversized guardrail spill.",
                "R5": "Catch stairs masks bleeding heavily into upper half.",
            },
        },
        "export_clean": args.export_clean,
        "clean_out_dir": args.clean_out_dir if args.export_clean else "",
        "clean_export_counts": {
            "images": copied_images,
            "labels": copied_labels,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[INFO] wrote CSV: {csv_path}")
    print(f"[INFO] high_risk: {len(high_rows)} -> {out_dir / 'high_risk.txt'}")
    print(f"[INFO] mid_risk: {len(mid_rows)} -> {out_dir / 'mid_risk.txt'}")
    print(f"[INFO] clean: {len(clean_rows)} -> {out_dir / 'clean.txt'}")
    print(f"[INFO] summary: {out_dir / 'summary.json'}")
    if args.save_overlays:
        print(f"[INFO] overlays high: {out_dir / 'suspects' / 'high'}")
        print(f"[INFO] overlays mid: {out_dir / 'suspects' / 'mid'}")
        print(f"[INFO] overlays ramp_exempted(top10): {out_dir / 'suspects' / 'ramp_exempted'}")
    if args.export_clean:
        print(
            f"[INFO] exported clean dataset to {args.clean_out_dir} "
            f"(images={copied_images}, labels={copied_labels})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
