#!/usr/bin/env python3
"""Post-cleanup helpers for auto-labeled YOLO polygon datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_yolo_polygons(
    label_path: str | Path,
    width: int,
    height: int,
    num_classes: int = 4,
) -> tuple[dict[int, np.ndarray], dict[int, list[np.ndarray]]]:
    """Parse YOLO polygon labels into class masks and polygon instances.

    Returns:
      masks: {class_id: bool[H,W]}
      instances: {class_id: [pts_norm Nx2 float32]}
    """
    masks_u8 = {cid: np.zeros((height, width), dtype=np.uint8) for cid in range(num_classes)}
    instances: dict[int, list[np.ndarray]] = {cid: [] for cid in range(num_classes)}

    p = Path(label_path)
    if not p.exists():
        return {cid: m.astype(bool) for cid, m in masks_u8.items()}, instances

    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) < 7:
            continue
        try:
            cid = int(float(toks[0]))
            coords = np.asarray([float(x) for x in toks[1:]], dtype=np.float32)
        except Exception:  # noqa: BLE001
            continue
        if cid not in masks_u8:
            continue
        if coords.size % 2 != 0:
            continue
        pts_norm = coords.reshape(-1, 2)
        if len(pts_norm) < 3:
            continue

        instances[cid].append(pts_norm)
        pts = np.stack([pts_norm[:, 0] * width, pts_norm[:, 1] * height], axis=1)
        pts = np.clip(pts, [0, 0], [max(0, width - 1), max(0, height - 1)]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(masks_u8[cid], [pts], 1)

    return {cid: m.astype(bool) for cid, m in masks_u8.items()}, instances


def mask_to_polygons(
    mask: np.ndarray,
    class_id: int,
    width: int,
    height: int,
    min_area: int = 300,
    epsilon_ratio: float = 0.002,
) -> list[str]:
    """Convert a binary mask back to YOLO polygon lines."""
    out: list[str] = []
    if mask is None or not np.any(mask):
        return out

    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(c))
        if area < float(min_area):
            continue
        peri = float(cv2.arcLength(c, True))
        eps = max(1e-6, float(epsilon_ratio) * peri)
        ap = cv2.approxPolyDP(c, eps, True)
        if ap is None or len(ap) < 3:
            continue

        pts = ap.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / max(1, width), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / max(1, height), 0.0, 1.0)
        flat = " ".join(f"{v:.6f}" for v in pts.reshape(-1))
        out.append(f"{class_id} {flat}")
    return out


def connected_components(mask: np.ndarray) -> list[dict[str, Any]]:
    """Return connected components with geometry stats.

    Output element fields:
      mask(bool), area(int), x,y,w,h(int), aspect(float), bbox_area(int), centroid(tuple)
    """
    if mask is None:
        return []
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if m.max() == 0:
        return []

    num, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps: list[dict[str, Any]] = []
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        aspect = float(max(w, h) / max(1, min(w, h)))
        comp_mask = labels == cid
        comps.append(
            {
                "mask": comp_mask,
                "area": area,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "aspect": aspect,
                "bbox_area": int(w * h),
                "centroid": (float(cents[cid, 0]), float(cents[cid, 1])),
            }
        )

    comps.sort(key=lambda x: int(x["area"]), reverse=True)
    return comps


def largest_cc_ramp_stats(
    mask: np.ndarray,
    ramp_cc_min_ratio: float,
    ramp_bottom_y_ratio: float,
    ramp_top_y_ratio: float,
) -> dict[str, Any]:
    """Return ramp-like connectivity stats for the largest CC."""
    h, w = mask.shape[:2]
    total = float(max(1, h * w))
    comps = connected_components(mask)
    if not comps:
        return {
            "is_ramp_like": False,
            "area_ratio": 0.0,
            "touches_bottom": False,
            "reaches_top_half": False,
            "components": 0,
        }

    c = comps[0]
    ys = np.where(c["mask"])[0]
    if ys.size == 0:
        return {
            "is_ramp_like": False,
            "area_ratio": 0.0,
            "touches_bottom": False,
            "reaches_top_half": False,
            "components": len(comps),
        }

    y_min = float(ys.min())
    y_max = float(ys.max())
    area_ratio = float(c["area"] / total)
    touches_bottom = bool(y_max >= float(ramp_bottom_y_ratio) * max(1, h - 1))
    reaches_top_half = bool(y_min <= float(ramp_top_y_ratio) * max(1, h - 1))
    is_ramp_like = bool(area_ratio >= float(ramp_cc_min_ratio) and touches_bottom and reaches_top_half)

    return {
        "is_ramp_like": is_ramp_like,
        "area_ratio": area_ratio,
        "touches_bottom": touches_bottom,
        "reaches_top_half": reaches_top_half,
        "components": len(comps),
    }


def compose_by_priority(
    masks: dict[int, np.ndarray],
    priority: list[int],
    class_ids: list[int] | None = None,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Resolve overlaps by priority (high -> low)."""
    if not masks:
        raise ValueError("masks cannot be empty")

    any_mask = next(iter(masks.values()))
    h, w = any_mask.shape[:2]
    canvas = np.full((h, w), -1, dtype=np.int16)

    order = [cid for cid in priority if cid in masks]
    for cid in masks:
        if cid not in order:
            order.append(cid)

    for cid in order:
        m = masks[cid].astype(bool)
        take = m & (canvas == -1)
        canvas[take] = int(cid)

    if class_ids is None:
        class_ids = sorted(masks.keys())
    out = {cid: (canvas == int(cid)) for cid in class_ids}
    return out, canvas
