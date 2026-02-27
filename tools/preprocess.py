#!/usr/bin/env python3
"""Authoritative preprocessing contract for export/PTQ/deploy.

This module keeps backward compatibility with older callers while exposing the
new contract helpers used by ONNX sanity/demo scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch


TensorType = Literal["torch", "numpy"]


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
    """Legacy-compatible preprocessing API returning (tensor, meta).

    Contract default:
    - direct resize to 640x352 (no letterbox)
    - BGR->RGB
    - float32 / 255
    - NCHW with batch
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


def preprocess_bgr(
    img_bgr: np.ndarray,
    w: int = 640,
    h: int = 352,
    to_tensor: TensorType = "torch",
    device: str | None = None,
    add_batch: bool = True,
) -> np.ndarray | torch.Tensor:
    """Authoritative preprocessing helper used by current ONNX scripts.

    - resize directly to 640x352 with cv2.INTER_LINEAR
    - BGR -> RGB
    - float32 / 255
    - output CHW or NCHW (add_batch=True by default)
    """
    if img_bgr is None:
        raise ValueError("img_bgr is None")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"img_bgr must be HWC BGR image, got shape={img_bgr.shape}")

    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    if add_batch:
        arr = np.expand_dims(arr, axis=0)

    if to_tensor == "numpy":
        return arr
    if to_tensor == "torch":
        t = torch.from_numpy(arr)
        if device:
            t = t.to(device)
        return t
    raise ValueError(f"Unsupported to_tensor={to_tensor}, expected 'torch' or 'numpy'")


def preprocess_path(
    image_path: str | Path,
    w: int = 640,
    h: int = 352,
    to_tensor: TensorType = "torch",
    device: str | None = None,
    add_batch: bool = True,
) -> np.ndarray | torch.Tensor:
    """Load image via OpenCV then apply preprocess_bgr."""
    img_path = Path(image_path)
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    return preprocess_bgr(img, w=w, h=h, to_tensor=to_tensor, device=device, add_batch=add_batch)


def save_debug_preprocess(
    image_path: str | Path,
    out_path: str | Path,
    w: int = 640,
    h: int = 352,
) -> Path:
    """Save resized RGB debug image for visual contract inspection."""
    img_path = Path(image_path)
    out = Path(out_path)
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess utility preview")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--img_w", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=352)
    parser.add_argument("--letterbox", action="store_true")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    tensor, meta = preprocess_bgr_to_tensor(
        img,
        w=args.img_w,
        h=args.img_h,
        letterbox=args.letterbox,
    )
    print("tensor shape:", tensor.shape, "dtype:", tensor.dtype)
    print("meta:", meta)

    if args.out:
        vis = (np.transpose(tensor[0], (1, 2, 0)) * 255.0).astype(np.uint8)
        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out, vis)
