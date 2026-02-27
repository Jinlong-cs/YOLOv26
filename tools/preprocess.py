#!/usr/bin/env python3
"""Shared preprocessing utilities for export, PTQ calibration, and deployment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


@dataclass
class PreprocessMeta:
    src_h: int
    src_w: int
    dst_h: int
    dst_w: int
    letterbox: bool
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int


def _letterbox_bgr(img_bgr: np.ndarray, w: int, h: int) -> tuple[np.ndarray, PreprocessMeta]:
    src_h, src_w = img_bgr.shape[:2]
    scale = min(w / src_w, h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    pad_x = (w - new_w) // 2
    pad_y = (h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    meta = PreprocessMeta(
        src_h=src_h,
        src_w=src_w,
        dst_h=h,
        dst_w=w,
        letterbox=True,
        scale_x=scale,
        scale_y=scale,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return canvas, meta


def _resize_bgr(img_bgr: np.ndarray, w: int, h: int) -> tuple[np.ndarray, PreprocessMeta]:
    src_h, src_w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    meta = PreprocessMeta(
        src_h=src_h,
        src_w=src_w,
        dst_h=h,
        dst_w=w,
        letterbox=False,
        scale_x=w / float(src_w),
        scale_y=h / float(src_h),
        pad_x=0,
        pad_y=0,
    )
    return resized, meta


def preprocess_bgr_to_tensor(
    img_bgr: np.ndarray,
    w: int = 640,
    h: int = 352,
    letterbox: bool = False,
    bgr_to_rgb: bool = True,
) -> tuple[np.ndarray, PreprocessMeta]:
    """Preprocess BGR uint8 image to NCHW float32 tensor.

    Default contract is direct resize to 640x352 without letterbox.

    Args:
        img_bgr: Input BGR image (HWC, uint8).
        w: Target width.
        h: Target height.
        letterbox: If True, keep aspect ratio with padding (debug only).
        bgr_to_rgb: If True, convert BGR to RGB before tensor conversion.

    Returns:
        tensor: Float32 NCHW tensor with shape (1, 3, h, w), normalized to [0, 1].
        meta: Preprocess metadata.
    """
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must be a valid HWC BGR image")

    if letterbox:
        proc, meta = _letterbox_bgr(img_bgr, w=w, h=h)
    else:
        proc, meta = _resize_bgr(img_bgr, w=w, h=h)

    if bgr_to_rgb:
        proc = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)

    tensor = proc.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    return tensor, meta


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Preprocess utility preview")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--img_w", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=352)
    parser.add_argument("--letterbox", action="store_true")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    tensor, meta = preprocess_bgr_to_tensor(
        img, w=args.img_w, h=args.img_h, letterbox=args.letterbox
    )
    print("tensor shape:", tensor.shape, "dtype:", tensor.dtype)
    print("meta:", meta)

    if args.out:
        vis = (np.transpose(tensor[0], (1, 2, 0)) * 255.0).astype(np.uint8)
        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, vis)
