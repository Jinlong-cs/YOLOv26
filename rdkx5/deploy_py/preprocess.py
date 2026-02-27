#!/usr/bin/env python3
"""Preprocess helpers for RDK X5 deployment demos."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.preprocess import PreprocessMeta, preprocess_bgr_to_tensor


def preprocess_for_tensor(
    img_bgr: np.ndarray,
    img_w: int = 640,
    img_h: int = 352,
    letterbox: bool = False,
) -> tuple[np.ndarray, PreprocessMeta]:
    """Return float32 RGB NCHW tensor using shared project contract."""
    return preprocess_bgr_to_tensor(
        img_bgr,
        w=img_w,
        h=img_h,
        letterbox=letterbox,
        bgr_to_rgb=True,
    )


def bgr_to_nv12(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert BGR image to NV12 split planes (Y and UV).

    This is provided for compiled-runtime integration when NV12 input is required.
    """
    h, w = img_bgr.shape[:2]
    yuv_i420 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV_I420)
    flat = yuv_i420.reshape(-1)

    y_size = h * w
    uv_size = y_size // 4

    y = flat[:y_size].reshape(h, w, 1)
    u = flat[y_size : y_size + uv_size].reshape(h // 2, w // 2)
    v = flat[y_size + uv_size : y_size + 2 * uv_size].reshape(h // 2, w // 2)

    uv = np.empty((h // 2, w // 2, 2), dtype=np.uint8)
    uv[..., 0] = u
    uv[..., 1] = v
    return y, uv
