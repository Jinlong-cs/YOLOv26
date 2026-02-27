#!/usr/bin/env python3
"""ROI helpers for risk metrics."""

from __future__ import annotations

import numpy as np


def roi_rect(preset: str, width: int, height: int) -> tuple[int, int, int, int]:
    if preset != "lower_center":
        raise ValueError(f"Unsupported ROI preset: {preset}")

    x1 = int(round(width * 0.20))
    x2 = int(round(width * 0.80))
    y1 = int(round(height * 0.60))
    y2 = int(height)
    x1 = max(0, min(width - 1, x1))
    x2 = max(1, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(1, min(height, y2))
    return x1, y1, x2, y2


def roi_mask(preset: str, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = roi_rect(preset, width, height)
    m = np.zeros((height, width), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m
