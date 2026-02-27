#!/usr/bin/env python3
"""Visualization helpers for deployment results."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

try:
    from .postprocess import SegInstance
except ImportError:  # pragma: no cover
    from postprocess import SegInstance


PALETTE = [
    (40, 180, 99),
    (255, 140, 0),
    (255, 99, 71),
    (86, 180, 233),
    (204, 121, 167),
    (0, 158, 115),
    (213, 94, 0),
    (230, 159, 0),
]


def class_color(class_id: int) -> tuple[int, int, int]:
    return PALETTE[class_id % len(PALETTE)]


def draw_instances(
    image_bgr: np.ndarray,
    instances: Iterable[SegInstance],
    alpha: float = 0.35,
) -> np.ndarray:
    out = image_bgr.copy()
    overlay = image_bgr.copy()

    for inst in instances:
        color = class_color(inst.class_id)
        if inst.polygon_xy and len(inst.polygon_xy) >= 3:
            poly = np.array(inst.polygon_xy, dtype=np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(out, [poly], isClosed=True, color=color, thickness=2)

        x1, y1, x2, y2 = [int(round(v)) for v in inst.bbox_xyxy]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{inst.class_name}:{inst.score:.2f}"
        cv2.putText(out, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0, out)
    return out
