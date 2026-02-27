#!/usr/bin/env python3
"""Export YOLO26 segmentation checkpoint to static ONNX opset=11 for RDK X5."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

import onnx
import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export static ONNX (1x3x352x640, opset=11)")
    parser.add_argument("--pt", required=True, help="Path to trained best.pt")
    parser.add_argument("--out", required=True, help="Output ONNX path")
    parser.add_argument("--opset", type=int, default=11, help="Must be 11 for RDK X5")
    parser.add_argument("--img_w", type=int, default=640, help="Input width")
    parser.add_argument("--img_h", type=int, default=352, help="Input height")
    parser.add_argument("--device", default="cuda:0", help="Export device, e.g. cuda:0 or cpu")
    return parser.parse_args()


def _flatten_outputs(x: Any) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    if isinstance(x, torch.Tensor):
        outputs.append(x)
        return outputs
    if isinstance(x, (tuple, list)):
        for item in x:
            outputs.extend(_flatten_outputs(item))
        return outputs
    if isinstance(x, dict):
        for value in x.values():
            outputs.extend(_flatten_outputs(value))
        return outputs
    return outputs


def _choose_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable, falling back to cpu")
        return "cpu"
    return device


def _export_with_ultralytics(
    model: YOLO,
    out_path: Path,
    opset: int,
    img_w: int,
    img_h: int,
    device: str,
) -> bool:
    result = model.export(
        format="onnx",
        imgsz=(img_h, img_w),
        dynamic=False,
        simplify=False,
        opset=opset,
        device=device,
    )
    exported = Path(result)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != out_path.resolve():
        shutil.move(str(exported), str(out_path))
    return out_path.exists()


def _export_with_torch(
    model: YOLO,
    out_path: Path,
    opset: int,
    img_w: int,
    img_h: int,
    device: str,
) -> bool:
    module = model.model.eval().to(device)
    dummy = torch.randn(1, 3, img_h, img_w, dtype=torch.float32, device=device)

    class Wrapped(torch.nn.Module):
        def __init__(self, base: torch.nn.Module):
            super().__init__()
            self.base = base

        def forward(self, x: torch.Tensor):
            raw = self.base(x)
            flat = _flatten_outputs(raw)
            return tuple(flat)

    wrapped = Wrapped(module).eval()
    with torch.no_grad():
        raw = wrapped(dummy)
    n_out = len(raw)
    if n_out == 0:
        raise RuntimeError("No tensor outputs found from model forward")
    out_names = [f"output_{i}" for i in range(n_out)]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapped,
        dummy,
        str(out_path),
        input_names=["images"],
        output_names=out_names,
        dynamic_axes=None,
        opset_version=opset,
        do_constant_folding=True,
    )
    return out_path.exists()


def _shape_list_from_value_info(value_info: onnx.ValueInfoProto) -> list[str]:
    dims: list[str] = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(str(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return dims


def _verify_static_shape(onnx_path: Path, img_w: int, img_h: int) -> tuple[list[str], list[list[str]]]:
    model = onnx.load(str(onnx_path))
    if not model.graph.input:
        raise RuntimeError("ONNX graph has no input")

    in_shapes = []
    for inp in model.graph.input:
        shape = _shape_list_from_value_info(inp)
        in_shapes.append(shape)

    first = in_shapes[0]
    expected = ["1", "3", str(img_h), str(img_w)]
    if first != expected:
        raise RuntimeError(f"Static input mismatch: got {first}, expected {expected}")

    for dim in first:
        if not dim.isdigit():
            raise RuntimeError(f"Dynamic dimension found in input: {first}")

    out_shapes = [_shape_list_from_value_info(out) for out in model.graph.output]
    out_names = [out.name for out in model.graph.output]
    return out_names, out_shapes


def _write_onnx_io(onnx_path: Path, txt_path: Path) -> None:
    m = onnx.load(str(onnx_path))
    lines = []
    lines.append(f"file: {onnx_path}")
    lines.append("inputs:")
    for inp in m.graph.input:
        shape = _shape_list_from_value_info(inp)
        lines.append(f"  - {inp.name}: {shape}")
    lines.append("outputs:")
    for out in m.graph.output:
        shape = _shape_list_from_value_info(out)
        lines.append(f"  - {out.name}: {shape}")
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.opset != 11:
        print(f"[ERROR] opset must be 11, got {args.opset}")
        return 2

    device = _choose_device(args.device)
    pt_path = Path(args.pt)
    out_path = Path(args.out)
    onnx_io_txt = out_path.parent / "onnx_io.txt"
    copied_pt = out_path.parent / "best.pt"

    if not pt_path.exists():
        print(f"[ERROR] Missing PT file: {pt_path}")
        return 2

    model = YOLO(str(pt_path))
    exported = False
    try:
        print("[INFO] Trying Ultralytics ONNX exporter")
        exported = _export_with_ultralytics(model, out_path, args.opset, args.img_w, args.img_h, device)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Ultralytics export failed: {type(exc).__name__}: {exc}")

    if not exported:
        print("[INFO] Falling back to torch.onnx.export")
        try:
            exported = _export_with_torch(model, out_path, args.opset, args.img_w, args.img_h, device)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Torch export failed: {type(exc).__name__}: {exc}")
            return 1

    if not exported or not out_path.exists():
        print("[ERROR] ONNX file was not produced")
        return 1

    try:
        out_names, out_shapes = _verify_static_shape(out_path, args.img_w, args.img_h)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] ONNX static shape validation failed: {type(exc).__name__}: {exc}")
        return 1

    _write_onnx_io(out_path, onnx_io_txt)
    copied_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pt_path, copied_pt)

    print(f"[INFO] Exported ONNX: {out_path}")
    print(f"[INFO] Copied PT: {copied_pt}")
    print(f"[INFO] ONNX IO summary: {onnx_io_txt}")
    print(f"[INFO] Output names: {out_names}")
    print(f"[INFO] Output shapes: {out_shapes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
