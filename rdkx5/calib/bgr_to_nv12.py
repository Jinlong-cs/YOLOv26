#!/usr/bin/env python3
"""BGR <-> NV12 conversion utilities for calibration data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def bgr_to_nv12_bytes(img_bgr: np.ndarray) -> bytes:
    """Convert BGR image (HWC uint8) to NV12 byte stream."""
    if img_bgr is None or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError("img_bgr must be HWC BGR image")
    h, w = img_bgr.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError("NV12 requires even width and height")

    yuv_i420 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV_I420)
    flat = yuv_i420.reshape(-1)

    y_size = h * w
    uv_size = y_size // 4
    y = flat[:y_size]
    u = flat[y_size : y_size + uv_size]
    v = flat[y_size + uv_size : y_size + 2 * uv_size]

    uv = np.empty((uv_size * 2,), dtype=np.uint8)
    uv[0::2] = u
    uv[1::2] = v
    nv12 = np.concatenate([y, uv], axis=0)
    return nv12.tobytes()


def nv12_to_bgr(nv12_bytes: bytes, width: int, height: int) -> np.ndarray:
    """Convert NV12 byte stream back to BGR image."""
    expected = width * height * 3 // 2
    arr = np.frombuffer(nv12_bytes, dtype=np.uint8)
    if arr.size != expected:
        raise ValueError(f"NV12 length mismatch: got {arr.size}, expected {expected}")

    y = arr[: width * height].reshape(height, width)
    uv = arr[width * height :].reshape(height // 2, width)
    yuv = np.vstack([y, uv])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert one resized BGR image to NV12")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument("--out_nv12", required=True, help="Output .nv12 path")
    parser.add_argument("--out_preview", default="", help="Optional reconstructed preview image")
    parser.add_argument("--width", type=int, default=640, help="Target width")
    parser.add_argument("--height", type=int, default=352, help="Target height")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    img_path = Path(args.image)
    out_nv12 = Path(args.out_nv12)
    out_preview = Path(args.out_preview) if args.out_preview else None

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] Failed to read image: {img_path}")
        return 2

    resized = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
    nv12_bytes = bgr_to_nv12_bytes(resized)

    out_nv12.parent.mkdir(parents=True, exist_ok=True)
    out_nv12.write_bytes(nv12_bytes)
    print(f"[INFO] Wrote NV12: {out_nv12} ({len(nv12_bytes)} bytes)")

    if out_preview is not None:
        bgr = nv12_to_bgr(nv12_bytes, args.width, args.height)
        out_preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_preview), bgr)
        print(f"[INFO] Wrote preview: {out_preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
