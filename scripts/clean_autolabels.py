#!/usr/bin/env python3
"""Rule-based cleanup for SAM3 auto-label polygons.

Input: images_all + labels_all
Output:
  out_dir/
    images_all/            (symlink to source images)
    labels_all/            (cleaned labels)
    overlays_compare/      (left=before, right=after)
    reports/cleanup_stats.json
    reports/cleanup_examples.md
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.label_cleanup_rules import (
    compose_by_priority,
    connected_components,
    largest_cc_ramp_stats,
    mask_to_polygons,
    parse_yolo_polygons,
)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_IDS = [0, 1, 2, 3]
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
PRIORITY = [1, 3, 2, 0]  # stairs > wall > guardrail > drivable


@dataclass
class ImageStats:
    image_name: str
    changed_pixels: int
    stairs_removed_pixels: int
    guardrail_added_pixels: int
    guardrail_moved_from_stairs_pixels: int
    drivable_removed_top_pixels: int
    drivable_components_removed: int
    ramp_exempted: bool
    before_ratios: dict[str, float]
    after_ratios: dict[str, float]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean auto-label polygons with post rules")
    p.add_argument("--images_dir", default="")
    p.add_argument("--labels_dir", default="")
    p.add_argument("--out_dir", default="data/self_data/dataset_v4_fullpack_cleaned")
    p.add_argument("--min_area", type=int, default=300)
    p.add_argument("--stairs_max_area_ratio", type=float, default=0.30)
    p.add_argument("--stairs_bottom_touch_ratio", type=float, default=0.15)
    p.add_argument("--guardrail_min_aspect", type=float, default=3.0)
    p.add_argument("--guardrail_max_area_ratio", type=float, default=0.08)
    p.add_argument("--drivable_top_area_thr", type=float, default=0.15)
    p.add_argument("--ramp_cc_min_ratio", type=float, default=0.05)
    p.add_argument("--ramp_bottom_y_ratio", type=float, default=0.95)
    p.add_argument("--ramp_top_y_ratio", type=float, default=0.50)
    p.add_argument("--render_compare", dest="render_compare", action="store_true")
    p.add_argument("--no_render_compare", dest="render_compare", action="store_false")
    p.add_argument("--max_n", type=int, default=0)
    p.set_defaults(render_compare=True)
    return p.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def count_pairs(images_dir: Path, labels_dir: Path) -> int:
    if not images_dir.exists() or not labels_dir.exists():
        return 0
    n = 0
    for img in list_images(images_dir):
        if (labels_dir / f"{img.stem}.txt").exists():
            n += 1
    return n


def detect_default_dirs() -> tuple[Path, Path, str]:
    d_img = Path("data/self_data/dataset_v4_fullpack/images_all")
    d_lbl = Path("data/self_data/dataset_v4_fullpack/labels_all")
    if d_img.exists() and d_lbl.exists() and count_pairs(d_img, d_lbl) > 0:
        return d_img, d_lbl, "default:data/self_data/dataset_v4_fullpack"

    root = Path("data/self_data")
    if not root.exists():
        raise FileNotFoundError("data/self_data not found and no explicit --images_dir/--labels_dir provided")

    best: tuple[int, Path, Path, str] | None = None
    for lbl in root.rglob("labels_all"):
        if not lbl.is_dir():
            continue
        img = lbl.parent / "images_all"
        if not img.exists() or not img.is_dir():
            continue
        pairs = count_pairs(img, lbl)
        if pairs <= 0:
            continue
        score = pairs
        if "fullpack" in str(lbl).lower():
            score += 500
        if best is None or score > best[0]:
            best = (score, img, lbl, f"search:{lbl.parent}")

    if best is None:
        raise FileNotFoundError("could not auto-detect images_all+labels_all under data/self_data")
    return best[1], best[2], best[3]


def resolve_dirs(images_arg: str, labels_arg: str) -> tuple[Path, Path, str]:
    i = Path(images_arg) if images_arg else Path("")
    l = Path(labels_arg) if labels_arg else Path("")

    if images_arg and labels_arg and i.exists() and l.exists():
        return i, l, "cli"

    if images_arg and i.exists() and not labels_arg:
        sib = i.parent / "labels_all"
        if sib.exists():
            return i, sib, "resolved labels from sibling labels_all"

    if labels_arg and l.exists() and not images_arg:
        sib = l.parent / "images_all"
        if sib.exists():
            return sib, l, "resolved images from sibling images_all"

    return detect_default_dirs()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def ratios_by_class(masks: dict[int, np.ndarray]) -> dict[str, float]:
    h, w = next(iter(masks.values())).shape[:2]
    total = float(max(1, h * w))
    return {str(cid): float(masks[cid].sum() / total) for cid in CLASS_IDS}


def draw_overlay(image: np.ndarray, masks: dict[int, np.ndarray], alpha: float = 0.5) -> np.ndarray:
    out = image.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    for cid in CLASS_IDS:
        m = masks[cid].astype(bool)
        if not np.any(m):
            continue
        c = np.asarray(PALETTE[cid], dtype=np.float32)
        out[m] = ((1.0 - a) * out[m].astype(np.float32) + a * c).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cc in cnts:
            if cv2.contourArea(cc) < 20:
                continue
            cv2.drawContours(out, [cc], -1, PALETTE[cid], 1, cv2.LINE_AA)
    return out


def rule_a_stairs_destick(stairs: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = stairs.shape[:2]
    total = float(max(1, h * w))
    out = stairs.astype(bool).copy()

    stairs_pixels = int(out.sum())
    bottom_start = int(round(h * 0.85))
    stairs_area_ratio = float(stairs_pixels / total)
    stairs_bottom_ratio = float(out[bottom_start:, :].sum() / max(1, stairs_pixels))
    triggered = bool(
        stairs_area_ratio > float(args.stairs_max_area_ratio)
        or stairs_bottom_ratio > float(args.stairs_bottom_touch_ratio)
    )

    removed = 0
    comps_before = 0
    comps_kept = 0
    if triggered and stairs_pixels > 0:
        comps = connected_components(out)
        comps_before = len(comps)
        keep = np.zeros_like(out, dtype=bool)

        for c in comps:
            area_ratio = float(c["area"] / total)
            bw = int(c["w"])
            bh = int(c["h"])
            blocky = bool(bh > 0.12 * h and bw > 0.12 * w)
            too_wide_ground = bool(bw > 0.70 * w and bh < 0.18 * h)
            if area_ratio < 0.25 and blocky and not too_wide_ground:
                keep |= c["mask"]
                comps_kept += 1

        if not np.any(keep):
            # conservative fallback: keep at most one medium stair-like component.
            candidates = [
                c
                for c in comps
                if (c["h"] > 0.10 * h and c["w"] > 0.10 * w and float(c["area"] / total) < 0.30)
            ]
            if candidates:
                keep |= candidates[0]["mask"]
                comps_kept = 1

        removed = int((out & (~keep)).sum())
        out = keep

    info = {
        "triggered": triggered,
        "stairs_area_ratio": stairs_area_ratio,
        "stairs_bottom_ratio": stairs_bottom_ratio,
        "stairs_removed_pixels": int(removed),
        "stairs_components_before": int(comps_before),
        "stairs_components_kept": int(comps_kept),
    }
    return out, info


def rule_b_guardrail_recover(
    stairs: np.ndarray,
    guardrail: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    h, w = stairs.shape[:2]
    total = float(max(1, h * w))

    st0 = stairs.astype(bool).copy()
    gr0 = guardrail.astype(bool).copy()
    st = st0.copy()
    gr = gr0.copy()

    # Guardrail wins in overlap region.
    overlap = st & gr
    if np.any(overlap):
        st &= ~overlap

    # Recover slender structures from stairs.
    moved_masks: list[np.ndarray] = []
    for c in connected_components(st):
        area_ratio = float(c["area"] / total)
        aspect = float(c["aspect"])
        if aspect >= float(args.guardrail_min_aspect) and area_ratio <= max(float(args.guardrail_max_area_ratio) * 1.5, 0.12):
            moved_masks.append(c["mask"])

    for m in moved_masks:
        gr |= m
        st &= ~m

    # If guardrail too large, keep top slender components only.
    gr_pixels = int(gr.sum())
    max_pixels = int(float(args.guardrail_max_area_ratio) * total)
    if gr_pixels > max(1, max_pixels):
        comps = connected_components(gr)
        ranked: list[tuple[float, int, dict[str, Any]]] = []
        for c in comps:
            ranked.append((float(c["aspect"]), int(c["area"]), c))
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)

        keep = np.zeros_like(gr, dtype=bool)
        accum = 0
        for aspect, area, c in ranked:
            if aspect < float(args.guardrail_min_aspect) and accum > 0:
                continue
            if accum + area > max_pixels and accum > 0:
                continue
            keep |= c["mask"]
            accum += area

        if not np.any(keep) and ranked:
            keep |= ranked[0][2]["mask"]
        gr = keep

    guardrail_added_pixels = int((gr & (~gr0)).sum())
    moved_from_stairs_pixels = int((gr & st0).sum())

    info = {
        "triggered": bool(guardrail_added_pixels > 0 or moved_from_stairs_pixels > 0 or np.any(overlap)),
        "guardrail_added_pixels": guardrail_added_pixels,
        "guardrail_moved_from_stairs_pixels": moved_from_stairs_pixels,
        "overlap_pixels_stairs_guardrail": int(overlap.sum()),
        "guardrail_area_ratio": float(gr.sum() / total),
    }
    return st, gr, info


def rule_c_drivable_top_leak(
    drivable: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = drivable.shape[:2]
    total = float(max(1, h * w))
    top_h = h // 2
    top_area = float(max(1, top_h * w))

    d0 = drivable.astype(bool).copy()
    out = d0.copy()

    top_area_ratio = float(out[:top_h, :].sum() / top_area)
    triggered = bool(top_area_ratio > float(args.drivable_top_area_thr))

    ramp_info = largest_cc_ramp_stats(
        out,
        ramp_cc_min_ratio=float(args.ramp_cc_min_ratio),
        ramp_bottom_y_ratio=float(args.ramp_bottom_y_ratio),
        ramp_top_y_ratio=float(args.ramp_top_y_ratio),
    )
    ramp_exempted = bool(triggered and ramp_info["is_ramp_like"])

    removed_top_pixels = 0
    removed_components = 0
    if triggered and not ramp_exempted and np.any(out):
        keep = np.zeros_like(out, dtype=bool)
        comps = connected_components(out)
        bottom_thr = float(args.ramp_bottom_y_ratio) * max(1, h - 1)

        for c in comps:
            y_max = int(c["y"] + c["h"] - 1)
            touches_bottom = bool(y_max >= bottom_thr)
            if touches_bottom:
                keep |= c["mask"]
            else:
                removed_components += 1

        removed_top_pixels = int(keep[:top_h, :].sum())
        keep[:top_h, :] = False
        out = keep

    info = {
        "triggered": triggered,
        "ramp_exempted": ramp_exempted,
        "drivable_top_area_ratio": top_area_ratio,
        "drivable_removed_top_pixels": int(removed_top_pixels),
        "drivable_components_removed": int(removed_components),
        "ramp_area_ratio": float(ramp_info["area_ratio"]),
        "ramp_touches_bottom": bool(ramp_info["touches_bottom"]),
        "ramp_reaches_top_half": bool(ramp_info["reaches_top_half"]),
    }
    return out, info


def to_compare_panel(
    image: np.ndarray,
    before_masks: dict[int, np.ndarray],
    after_masks: dict[int, np.ndarray],
    row_name: str,
    split: str,
    stat_text: list[str],
) -> np.ndarray:
    left = draw_overlay(image, before_masks, alpha=0.5)
    right = draw_overlay(image, after_masks, alpha=0.5)
    h, w = image.shape[:2]
    panel = np.concatenate([left, right], axis=1)

    cv2.putText(panel, "BEFORE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "AFTER", (w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    y = 48
    lines = [f"name={row_name} split={split}"] + stat_text
    for line in lines:
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        y += 24
    return panel


def main() -> int:
    args = parse_args()

    try:
        images_dir, labels_dir, sel_reason = resolve_dirs(args.images_dir, args.labels_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] failed to resolve input dirs: {exc}")
        return 2

    if not images_dir.exists() or not labels_dir.exists():
        print(f"[ERROR] input dirs not found: images={images_dir}, labels={labels_dir}")
        return 2

    out_root = Path(args.out_dir)
    out_images = out_root / "images_all"
    out_labels = out_root / "labels_all"
    out_overlays = out_root / "overlays_compare"
    out_reports = out_root / "reports"

    reset_dir(out_images)
    reset_dir(out_labels)
    if args.render_compare:
        reset_dir(out_overlays)
    else:
        out_overlays.mkdir(parents=True, exist_ok=True)
    reset_dir(out_reports)

    images = list_images(images_dir)
    if args.max_n > 0:
        images = images[: args.max_n]
    if not images:
        print(f"[ERROR] no images found in {images_dir}")
        return 2

    print(f"[INFO] images_dir: {images_dir}")
    print(f"[INFO] labels_dir: {labels_dir}")
    print(f"[INFO] path_selection: {sel_reason}")
    print(f"[INFO] out_dir: {out_root}")
    print(f"[INFO] render_compare: {args.render_compare}")

    totals: dict[str, Any] = {
        "images_processed": 0,
        "changed_images": 0,
        "stairs_removed_pixels": 0,
        "guardrail_added_pixels": 0,
        "guardrail_moved_from_stairs_pixels": 0,
        "drivable_removed_top_pixels": 0,
        "drivable_components_removed": 0,
        "ramp_exempted_images": 0,
        "rule_a_triggered_images": 0,
        "rule_b_triggered_images": 0,
        "rule_c_triggered_images": 0,
        "class_pixels_before": {str(cid): 0 for cid in CLASS_IDS},
        "class_pixels_after": {str(cid): 0 for cid in CLASS_IDS},
    }

    image_stats: list[ImageStats] = []

    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = labels_dir / f"{img_path.stem}.txt"

        raw_masks, _ = parse_yolo_polygons(lbl_path, width=w, height=h, num_classes=4)
        before_masks, _ = compose_by_priority(raw_masks, priority=PRIORITY, class_ids=CLASS_IDS)

        drivable = before_masks[0].copy()
        stairs = before_masks[1].copy()
        guardrail = before_masks[2].copy()
        wall = before_masks[3].copy()

        stairs_new, stat_a = rule_a_stairs_destick(stairs, args)
        stairs_new, guardrail_new, stat_b = rule_b_guardrail_recover(stairs_new, guardrail, args)
        drivable_new, stat_c = rule_c_drivable_top_leak(drivable, args)

        if stat_a["triggered"]:
            totals["rule_a_triggered_images"] += 1
        if stat_b["triggered"]:
            totals["rule_b_triggered_images"] += 1
        if stat_c["triggered"]:
            totals["rule_c_triggered_images"] += 1
        if stat_c["ramp_exempted"]:
            totals["ramp_exempted_images"] += 1

        clean_masks_input = {
            0: drivable_new,
            1: stairs_new,
            2: guardrail_new,
            3: wall,
        }
        after_masks, _ = compose_by_priority(clean_masks_input, priority=PRIORITY, class_ids=CLASS_IDS)

        # Write cleaned labels.
        out_lines: list[str] = []
        for cid in CLASS_IDS:
            out_lines.extend(
                mask_to_polygons(
                    after_masks[cid],
                    class_id=cid,
                    width=w,
                    height=h,
                    min_area=int(args.min_area),
                    epsilon_ratio=0.002,
                )
            )

        out_label = out_labels / f"{img_path.stem}.txt"
        out_label.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

        # Link original image into cleaned pack.
        link_or_copy(img_path, out_images / img_path.name)

        before_r = ratios_by_class(before_masks)
        after_r = ratios_by_class(after_masks)

        for cid in CLASS_IDS:
            totals["class_pixels_before"][str(cid)] += int(before_masks[cid].sum())
            totals["class_pixels_after"][str(cid)] += int(after_masks[cid].sum())

        changed_pixels = int(sum(np.logical_xor(before_masks[cid], after_masks[cid]).sum() for cid in CLASS_IDS))
        if changed_pixels > 0:
            totals["changed_images"] += 1

        stairs_removed = int(stat_a["stairs_removed_pixels"])
        guard_added = int(stat_b["guardrail_added_pixels"])
        guard_moved = int(stat_b["guardrail_moved_from_stairs_pixels"])
        drivable_top_removed = int(stat_c["drivable_removed_top_pixels"])
        drivable_cc_removed = int(stat_c["drivable_components_removed"])

        totals["stairs_removed_pixels"] += stairs_removed
        totals["guardrail_added_pixels"] += guard_added
        totals["guardrail_moved_from_stairs_pixels"] += guard_moved
        totals["drivable_removed_top_pixels"] += drivable_top_removed
        totals["drivable_components_removed"] += drivable_cc_removed

        image_stats.append(
            ImageStats(
                image_name=img_path.name,
                changed_pixels=changed_pixels,
                stairs_removed_pixels=stairs_removed,
                guardrail_added_pixels=guard_added,
                guardrail_moved_from_stairs_pixels=guard_moved,
                drivable_removed_top_pixels=drivable_top_removed,
                drivable_components_removed=drivable_cc_removed,
                ramp_exempted=bool(stat_c["ramp_exempted"]),
                before_ratios=before_r,
                after_ratios=after_r,
            )
        )

        if args.render_compare:
            stat_lines = [
                (
                    "before: "
                    f"dri={before_r['0']:.3f} stairs={before_r['1']:.3f} "
                    f"guard={before_r['2']:.3f} wall={before_r['3']:.3f}"
                ),
                (
                    "after: "
                    f"dri={after_r['0']:.3f} stairs={after_r['1']:.3f} "
                    f"guard={after_r['2']:.3f} wall={after_r['3']:.3f}"
                ),
                (
                    f"R-A stairs_removed={stairs_removed} "
                    f"R-B guard_added={guard_added} moved={guard_moved} "
                    f"R-C dri_top_removed={drivable_top_removed} cc_removed={drivable_cc_removed} "
                    f"ramp_exempted={stat_c['ramp_exempted']}"
                ),
            ]
            panel = to_compare_panel(
                image=img,
                before_masks=before_masks,
                after_masks=after_masks,
                row_name=img_path.name,
                split="cleanup",
                stat_text=stat_lines,
            )
            cv2.imwrite(str(out_overlays / f"{img_path.stem}.jpg"), panel)

        totals["images_processed"] += 1
        if idx % 100 == 0:
            print(f"[INFO] processed {idx}/{len(images)}")

    # Build reports.
    top_changed = sorted(image_stats, key=lambda x: x.changed_pixels, reverse=True)[:30]

    report_obj = {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "path_selection": sel_reason,
        "out_dir": str(out_root),
        "params": {
            "min_area": args.min_area,
            "stairs_max_area_ratio": args.stairs_max_area_ratio,
            "stairs_bottom_touch_ratio": args.stairs_bottom_touch_ratio,
            "guardrail_min_aspect": args.guardrail_min_aspect,
            "guardrail_max_area_ratio": args.guardrail_max_area_ratio,
            "drivable_top_area_thr": args.drivable_top_area_thr,
            "ramp_cc_min_ratio": args.ramp_cc_min_ratio,
            "ramp_bottom_y_ratio": args.ramp_bottom_y_ratio,
            "ramp_top_y_ratio": args.ramp_top_y_ratio,
            "max_n": args.max_n,
            "priority": PRIORITY,
        },
        "totals": totals,
        "top_changed_examples": [
            {
                "image_name": x.image_name,
                "changed_pixels": x.changed_pixels,
                "stairs_removed_pixels": x.stairs_removed_pixels,
                "guardrail_added_pixels": x.guardrail_added_pixels,
                "guardrail_moved_from_stairs_pixels": x.guardrail_moved_from_stairs_pixels,
                "drivable_removed_top_pixels": x.drivable_removed_top_pixels,
                "drivable_components_removed": x.drivable_components_removed,
                "ramp_exempted": x.ramp_exempted,
                "before_ratios": x.before_ratios,
                "after_ratios": x.after_ratios,
            }
            for x in top_changed
        ],
    }
    (out_reports / "cleanup_stats.json").write_text(json.dumps(report_obj, indent=2), encoding="utf-8")

    md_lines = [
        "# Cleanup Examples",
        "",
        f"- images_processed: `{totals['images_processed']}`",
        f"- changed_images: `{totals['changed_images']}`",
        f"- stairs_removed_pixels: `{totals['stairs_removed_pixels']}`",
        f"- guardrail_added_pixels: `{totals['guardrail_added_pixels']}`",
        f"- guardrail_moved_from_stairs_pixels: `{totals['guardrail_moved_from_stairs_pixels']}`",
        f"- drivable_removed_top_pixels: `{totals['drivable_removed_top_pixels']}`",
        f"- ramp_exempted_images: `{totals['ramp_exempted_images']}`",
        "",
        "## Top Changed",
        "",
    ]

    for x in top_changed[:20]:
        md_lines += [
            f"- `{x.image_name}` changed_px=`{x.changed_pixels}` stairs_rm=`{x.stairs_removed_pixels}` "
            f"guard_add=`{x.guardrail_added_pixels}` dri_top_rm=`{x.drivable_removed_top_pixels}` "
            f"ramp_exempted=`{x.ramp_exempted}`",
            f"  overlay: `overlays_compare/{Path(x.image_name).stem}.jpg`",
        ]

    (out_reports / "cleanup_examples.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[INFO] cleaned labels: {out_labels}")
    print(f"[INFO] compare overlays: {out_overlays}")
    print(f"[INFO] cleanup stats: {out_reports / 'cleanup_stats.json'}")
    print(f"[INFO] cleanup examples: {out_reports / 'cleanup_examples.md'}")
    print(f"[INFO] images_processed: {totals['images_processed']}")
    print(f"[INFO] changed_images: {totals['changed_images']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
