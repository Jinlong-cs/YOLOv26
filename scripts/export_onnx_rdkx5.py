#!/usr/bin/env python3
"""Export YOLO26 segmentation .pt to static ONNX opset11 for RDK X5."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export static ONNX for RDK X5")
    parser.add_argument("--pt", required=True, help="Path to source .pt")
    parser.add_argument("--out", required=True, help="Output onnx path")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset (must be 11)")
    parser.add_argument("--img_w", type=int, default=640, help="Input width")
    parser.add_argument("--img_h", type=int, default=352, help="Input height")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    parser.add_argument("--copy_pt", default="artifacts/export/best.pt", help="Copied pt output path")
    return parser.parse_args()


def _flatten_outputs(x: Any) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    if isinstance(x, torch.Tensor):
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


def _try_ultralytics_export(model: YOLO, out: Path, opset: int, img_w: int, img_h: int, device: str) -> bool:
    exported = model.export(
        format="onnx",
        imgsz=(img_h, img_w),
        dynamic=False,
        simplify=False,
        opset=opset,
        device=device,
    )
    exported_path = Path(exported)
    out.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != out.resolve():
        shutil.move(str(exported_path), str(out))
    return out.exists()


def _fallback_torch_onnx_export(model: YOLO, out: Path, opset: int, img_w: int, img_h: int, device: str) -> bool:
    nn_model = model.model.eval()
    dev = torch.device(device)
    nn_model.to(dev)

    dummy = torch.randn(1, 3, img_h, img_w, device=dev, dtype=torch.float32)
    with torch.no_grad():
        raw = nn_model(dummy)
        tensors = _flatten_outputs(raw)

    if not tensors:
        raise RuntimeError("Fallback exporter could not obtain tensor outputs from model")

    class Wrapper(torch.nn.Module):
        def __init__(self, base: torch.nn.Module):
            super().__init__()
            self.base = base

        def forward(self, x):
            y = self.base(x)
            flat = _flatten_outputs(y)
            return tuple(flat)

    wrapped = Wrapper(nn_model).eval()
    output_names = [f"output_{i}" for i in range(len(tensors))]

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        str(out),
        input_names=["images"],
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
        dynamic_axes=None,
    )
    return out.exists()


def _verify_static_shape(onnx_path: Path, img_h: int, img_w: int) -> None:
    try:
        import onnx
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] onnx package unavailable, skipping static-shape verification: {exc}")
        return

    m = onnx.load(str(onnx_path))
    if not m.graph.input:
        raise RuntimeError("ONNX graph has no inputs")
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    expected = [1, 3, img_h, img_w]
    if dims != expected:
        raise RuntimeError(f"ONNX static input shape mismatch: got {dims}, expected {expected}")


def main() -> int:
    args = parse_args()
    if args.opset != 11:
        print(f"[ERROR] opset must be 11 for RDK X5 constraint, got {args.opset}")
        return 2

    pt_path = Path(args.pt)
    out_path = Path(args.out)
    copy_pt = Path(args.copy_pt)

    if not pt_path.exists():
        print(f"[ERROR] .pt file not found: {pt_path}")
        return 2

    model = YOLO(str(pt_path))
    ok = False
    try:
        print("[INFO] Trying Ultralytics exporter...")
        ok = _try_ultralytics_export(model, out_path, args.opset, args.img_w, args.img_h, args.device)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Ultralytics export failed: {type(exc).__name__}: {exc}")

    if not ok:
        print("[INFO] Falling back to torch.onnx.export...")
        try:
            ok = _fallback_torch_onnx_export(model, out_path, args.opset, args.img_w, args.img_h, args.device)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Fallback export failed: {type(exc).__name__}: {exc}")
            return 1

    if not ok or not out_path.exists():
        print("[ERROR] ONNX export did not produce output file")
        return 1

    try:
        _verify_static_shape(out_path, args.img_h, args.img_w)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] ONNX verification failed: {type(exc).__name__}: {exc}")
        return 1

    copy_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pt_path, copy_pt)

    print(f"[INFO] Exported ONNX: {out_path}")
    print(f"[INFO] Copied PT: {copy_pt}")
    print(f"[INFO] Static input shape expected: (1, 3, {args.img_h}, {args.img_w})")
    print("[INFO] Opset: 11")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
