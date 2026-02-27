#!/usr/bin/env python3
"""Validate and fingerprint preprocessing contract outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.preprocess import preprocess_path, save_debug_preprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check preprocessing contract and save report")
    parser.add_argument("--image", required=True, help="Input image path")
    parser.add_argument(
        "--out",
        default="artifacts/preprocess/preprocess_contract.json",
        help="Output JSON report path",
    )
    parser.add_argument(
        "--debug_out",
        default="artifacts/preprocess/preprocess_example.png",
        help="Optional debug image output path",
    )
    parser.add_argument("--img_w", type=int, default=640, help="Resize width")
    parser.add_argument("--img_h", type=int, default=352, help="Resize height")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = Path(args.image)
    out_path = Path(args.out)
    debug_out = Path(args.debug_out)

    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return 2

    arr = preprocess_path(
        image_path,
        w=args.img_w,
        h=args.img_h,
        to_tensor="numpy",
        add_batch=True,
    )
    if not isinstance(arr, np.ndarray):
        print("[ERROR] Expected numpy output from preprocess_path")
        return 1

    arr_bytes = arr.tobytes(order="C")
    digest = hashlib.sha256(arr_bytes).hexdigest()
    stats = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }
    report = {
        "image": str(image_path),
        "contract": {
            "resize": {"width": args.img_w, "height": args.img_h, "interpolation": "cv2.INTER_LINEAR"},
            "color_order": "BGR->RGB",
            "normalization": "float32 / 255.0",
            "layout": "NCHW with batch",
            "expected_shape": [1, 3, args.img_h, args.img_w],
        },
        "output": stats,
        "sha256": digest,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_debug_preprocess(image_path, debug_out, w=args.img_w, h=args.img_h)

    print("[INFO] Preprocess contract report")
    print(f"       shape={stats['shape']} dtype={stats['dtype']}")
    print("       color_order=BGR->RGB normalization=float32/255.0 layout=NCHW")
    print(f"       min={stats['min']:.6f} max={stats['max']:.6f} mean={stats['mean']:.6f} std={stats['std']:.6f}")
    print(f"       sha256={digest}")
    print(f"[INFO] Wrote JSON: {out_path}")
    print(f"[INFO] Wrote debug image: {debug_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
