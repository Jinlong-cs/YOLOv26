#!/usr/bin/env python3
"""Authoritative preprocessing contract for train/export/calib/deploy."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch


TensorType = Literal["torch", "numpy"]


def preprocess_bgr(
    img_bgr: np.ndarray,
    w: int = 640,
    h: int = 352,
    to_tensor: TensorType = "torch",
    device: str | None = None,
    add_batch: bool = True,
) -> np.ndarray | torch.Tensor:
    """Preprocess BGR uint8 image to RGB float32 NCHW.

    Contract:
    - resize directly to 640x352 using cv2.INTER_LINEAR (no letterbox)
    - color conversion BGR -> RGB
    - normalize to [0, 1] float32
    - output NCHW (with optional batch dimension)
    """
    if img_bgr is None:
        raise ValueError("img_bgr is None")
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"img_bgr must be HWC BGR image, got shape={img_bgr.shape}")

    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    if add_batch:
        arr = np.expand_dims(arr, axis=0)  # NCHW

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
    """Load image path via OpenCV and apply preprocess_bgr."""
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
