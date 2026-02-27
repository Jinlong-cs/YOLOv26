#!/usr/bin/env python3
"""Sanity check ONNXRuntime outputs against PyTorch outputs on sample images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PT and ONNXRuntime outputs")
    parser.add_argument("--pt", required=True, help="Path to best.pt")
    parser.add_argument("--onnx", required=True, help="Path to exported ONNX")
    parser.add_argument("--images", required=True, help="Directory of validation images")
    parser.add_argument("--max_n", type=int, default=3, help="Max number of images")
    parser.add_argument("--img_w", type=int, default=640, help="Input width")
    parser.add_argument("--img_h", type=int, default=352, help="Input height")
    parser.add_argument("--device", default="cpu", help="PT device")
    parser.add_argument("--out", default="artifacts/export/onnx_check.json", help="Output JSON path")
    return parser.parse_args()


def _collect_images(images_dir: Path, max_n: int) -> list[Path]:
    images = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    return images[:max_n]


def _preprocess_bgr(img_bgr: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    resized = cv2.resize(img_bgr, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def _flatten_tensor_outputs(x: Any) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    if isinstance(x, torch.Tensor):
        out.append(x.detach().cpu().numpy())
        return out
    if isinstance(x, np.ndarray):
        out.append(x)
        return out
    if isinstance(x, (tuple, list)):
        for item in x:
            out.extend(_flatten_tensor_outputs(item))
        return out
    if isinstance(x, dict):
        for value in x.values():
            out.extend(_flatten_tensor_outputs(value))
        return out
    return out


def _stats(arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr)
    return {
        "shape": list(arr.shape),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _all_finite(arrs: list[np.ndarray]) -> bool:
    if not arrs:
        return False
    return all(bool(np.isfinite(a).all()) for a in arrs)


def _shape_stable(images_reports: list[dict[str, Any]], key: str) -> bool:
    if not images_reports:
        return False
    first = [x["shape"] for x in images_reports[0][key]]
    for rep in images_reports[1:]:
        cur = [x["shape"] for x in rep[key]]
        if cur != first:
            return False
    return True


def _pick_ort_providers() -> list[str]:
    avail = ort.get_available_providers()
    preferred = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return [p for p in preferred if p in avail] or ["CPUExecutionProvider"]


def main() -> int:
    args = parse_args()
    pt_path = Path(args.pt)
    onnx_path = Path(args.onnx)
    images_dir = Path(args.images)
    out_path = Path(args.out)

    if not pt_path.exists() or not onnx_path.exists() or not images_dir.exists():
        print("[ERROR] Missing required path(s)")
        return 2

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable, using cpu")
        device = "cpu"

    val_images = _collect_images(images_dir, args.max_n)
    if not val_images:
        print(f"[ERROR] No images found in {images_dir}")
        return 2

    yolo = YOLO(str(pt_path))
    pt_model = yolo.model.eval().to(device)

    providers = _pick_ort_providers()
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    onnx_input = sess.get_inputs()[0].name
    onnx_out_names = [o.name for o in sess.get_outputs()]
    print(f"[INFO] ONNX providers: {providers}")
    print(f"[INFO] ONNX outputs: {onnx_out_names}")

    image_reports: list[dict[str, Any]] = []

    with torch.no_grad():
        for img_path in val_images:
            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                print(f"[WARN] Failed to read image: {img_path}")
                continue
            inp = _preprocess_bgr(img_bgr, args.img_w, args.img_h).astype(np.float32)

            pt_inp = torch.from_numpy(inp).to(device)
            pt_raw = pt_model(pt_inp)
            pt_out = _flatten_tensor_outputs(pt_raw)
            onnx_out = sess.run(None, {onnx_input: inp})

            pt_outputs = []
            for idx, arr in enumerate(pt_out):
                name = f"pt_output_{idx}"
                st = _stats(arr)
                st["name"] = name
                pt_outputs.append(st)

            onnx_outputs = []
            for idx, arr in enumerate(onnx_out):
                name = onnx_out_names[idx] if idx < len(onnx_out_names) else f"onnx_output_{idx}"
                st = _stats(arr)
                st["name"] = name
                onnx_outputs.append(st)

            print(f"[INFO] {img_path.name}")
            print(f"       PT output shapes: {[x['shape'] for x in pt_outputs]}")
            print(f"       ONNX output shapes: {[x['shape'] for x in onnx_outputs]}")

            note = ""
            compare = []
            n_cmp = min(len(pt_out), len(onnx_out))
            for i in range(n_cmp):
                same_shape = list(pt_out[i].shape) == list(onnx_out[i].shape)
                mad = None
                if same_shape:
                    mad = float(np.mean(np.abs(pt_out[i].astype(np.float32) - onnx_out[i].astype(np.float32))))
                compare.append(
                    {"index": i, "same_shape": bool(same_shape), "mean_abs_diff": mad}
                )
            if not compare:
                note = "No direct output alignment available; stats-only validation used."

            image_reports.append(
                {
                    "image": str(img_path),
                    "pt_outputs": pt_outputs,
                    "onnx_outputs": onnx_outputs,
                    "finite_check": bool(_all_finite(pt_out) and _all_finite(onnx_out)),
                    "compare": compare,
                    "notes": note,
                }
            )

    if not image_reports:
        print("[ERROR] No valid image reports were generated")
        return 1

    overall_finite = all(rep["finite_check"] for rep in image_reports)
    onnx_shape_stable = _shape_stable(image_reports, "onnx_outputs")
    pt_shape_stable = _shape_stable(image_reports, "pt_outputs")
    onnx_output_count_nonzero = all(len(rep["onnx_outputs"]) > 0 for rep in image_reports)

    report = {
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path),
        "providers": providers,
        "onnx_output_names": onnx_out_names,
        "images_checked": len(image_reports),
        "overall": {
            "finite_check": bool(overall_finite),
            "onnx_output_count_nonzero": bool(onnx_output_count_nonzero),
            "onnx_shape_stable_across_images": bool(onnx_shape_stable),
            "pt_shape_stable_across_images": bool(pt_shape_stable),
        },
        "results": image_reports,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[INFO] Wrote report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
