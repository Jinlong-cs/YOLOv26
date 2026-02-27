#!/usr/bin/env python3
"""Compare PyTorch and ONNXRuntime outputs on sample images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.preprocess import preprocess_bgr_to_tensor


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check ONNX export against PyTorch")
    parser.add_argument("--pt", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--images", required=True, help="Directory of images")
    parser.add_argument("--max_n", type=int, default=3)
    parser.add_argument("--img_w", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=352)
    parser.add_argument("--letterbox", action="store_true", help="Debug only, default false")
    parser.add_argument("--out", default="artifacts/export/onnx_check.json")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _flatten_outputs(x: Any) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    if isinstance(x, torch.Tensor):
        out.append(x.detach().cpu().numpy())
        return out
    if isinstance(x, np.ndarray):
        out.append(x)
        return out
    if isinstance(x, (list, tuple)):
        for t in x:
            out.extend(_flatten_outputs(t))
        return out
    if isinstance(x, dict):
        for v in x.values():
            out.extend(_flatten_outputs(v))
        return out
    return out


def _tensor_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr)
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "finite": bool(np.isfinite(a).all()),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def _load_images(images_dir: Path, max_n: int) -> list[Path]:
    imgs = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    return imgs[:max_n]


def main() -> int:
    args = parse_args()

    pt_path = Path(args.pt)
    onnx_path = Path(args.onnx)
    images_dir = Path(args.images)
    out_path = Path(args.out)

    if not pt_path.exists() or not onnx_path.exists() or not images_dir.exists():
        print("[ERROR] Missing input path(s)")
        return 2

    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] onnxruntime is required: {type(exc).__name__}: {exc}")
        return 2

    images = _load_images(images_dir, args.max_n)
    if not images:
        print(f"[ERROR] No images found in {images_dir}")
        return 2

    yolo = YOLO(str(pt_path))
    nn_model = yolo.model.eval().to(args.device)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_input_name = sess.get_inputs()[0].name
    onnx_output_names = [o.name for o in sess.get_outputs()]

    report: dict[str, Any] = {
        "pt": str(pt_path),
        "onnx": str(onnx_path),
        "preprocess": {
            "img_w": args.img_w,
            "img_h": args.img_h,
            "letterbox": bool(args.letterbox),
            "bgr_to_rgb": True,
            "normalize": "x/255",
        },
        "onnx_input_name": onnx_input_name,
        "onnx_output_names": onnx_output_names,
        "images": [],
    }

    print(f"[INFO] ONNX output tensors: {onnx_output_names}")

    with torch.no_grad():
        for img_path in images:
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue

            tensor, meta = preprocess_bgr_to_tensor(
                img,
                w=args.img_w,
                h=args.img_h,
                letterbox=args.letterbox,
                bgr_to_rgb=True,
            )

            pt_in = torch.from_numpy(tensor).to(args.device)
            pt_raw = nn_model(pt_in)
            pt_outs = _flatten_outputs(pt_raw)

            onnx_outs = sess.run(None, {onnx_input_name: tensor.astype(np.float32)})

            pt_stats = [_tensor_stats(o) for o in pt_outs]
            onnx_stats = [_tensor_stats(o) for o in onnx_outs]

            compare: list[dict[str, Any]] = []
            n_cmp = min(len(pt_outs), len(onnx_outs))
            for i in range(n_cmp):
                same_shape = list(pt_outs[i].shape) == list(onnx_outs[i].shape)
                mad = None
                if same_shape:
                    mad = float(np.mean(np.abs(pt_outs[i].astype(np.float32) - onnx_outs[i].astype(np.float32))))
                compare.append(
                    {
                        "index": i,
                        "same_shape": same_shape,
                        "mean_abs_diff": mad,
                    }
                )

            print(f"[INFO] {img_path.name}")
            print(f"       PT outputs: {[s['shape'] for s in pt_stats]}")
            print(f"       ONNX outputs: {[s['shape'] for s in onnx_stats]}")

            report["images"].append(
                {
                    "image": str(img_path),
                    "meta": meta.__dict__,
                    "pt_output_count": len(pt_outs),
                    "onnx_output_count": len(onnx_outs),
                    "pt_stats": pt_stats,
                    "onnx_stats": onnx_stats,
                    "compare": compare,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[INFO] Wrote report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
