#!/usr/bin/env python3
"""End-to-end verification for PT -> ONNX -> compiled deployment path."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rdkx5.deploy_py.postprocess import (  # noqa: E402
    SegInstance,
    instances_from_compiled_outputs,
    instances_from_ultralytics_result,
    load_class_names,
)
from rdkx5.deploy_py.utils_vis import draw_instances  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E2E verify PT vs ONNX vs compiled outputs")
    parser.add_argument("--pt", default="artifacts/export/best.pt")
    parser.add_argument("--onnx", default="artifacts/export/best_op11_640x352.onnx")
    parser.add_argument("--compiled", default="", help="Compiled model path (.bin/.hbm); auto-detect if empty")
    parser.add_argument("--images_dir", default="data/datasets_ultra/unified_4class/images/val")
    parser.add_argument("--max_n", type=int, default=3)
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument("--out_dir", default="artifacts/deploy_test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.7)
    parser.add_argument("--img_w", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=352)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def list_images(images_dir: Path, max_n: int) -> list[Path]:
    images = sorted([p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    return images[:max_n]


def _class_masks_from_ultralytics(result: Any, n_classes: int, out_h: int, out_w: int) -> dict[int, np.ndarray]:
    masks_by_class = {i: np.zeros((out_h, out_w), dtype=bool) for i in range(n_classes)}
    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)
    if boxes is None or masks is None or len(boxes) == 0:
        return masks_by_class

    cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
    m_arr = masks.data.detach().cpu().numpy().astype(bool)
    n = min(len(cls_arr), len(m_arr))
    for i in range(n):
        cid = int(cls_arr[i])
        if not (0 <= cid < n_classes):
            continue
        m = m_arr[i]
        if m.shape[0] != out_h or m.shape[1] != out_w:
            m = cv2.resize(m.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        masks_by_class[cid] |= m
    return masks_by_class


def _class_masks_from_compiled(
    cls_arr: np.ndarray,
    masks_arr: np.ndarray,
    n_classes: int,
    out_h: int,
    out_w: int,
) -> dict[int, np.ndarray]:
    masks_by_class = {i: np.zeros((out_h, out_w), dtype=bool) for i in range(n_classes)}
    if len(cls_arr) == 0 or len(masks_arr) == 0:
        return masks_by_class
    n = min(len(cls_arr), len(masks_arr))
    for i in range(n):
        cid = int(cls_arr[i])
        if not (0 <= cid < n_classes):
            continue
        m = np.asarray(masks_arr[i]).astype(bool)
        if m.shape[0] != out_h or m.shape[1] != out_w:
            m = cv2.resize(m.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        masks_by_class[cid] |= m
    return masks_by_class


def _iou(a: np.ndarray, b: np.ndarray) -> float | None:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return None
    return inter / union


def _counts_from_instances(instances: list[SegInstance], n_classes: int) -> dict[int, int]:
    counts = {i: 0 for i in range(n_classes)}
    for inst in instances:
        if 0 <= inst.class_id < n_classes:
            counts[inst.class_id] += 1
    return counts


def _areas_from_masks(masks_by_class: dict[int, np.ndarray]) -> dict[int, int]:
    return {k: int(v.sum()) for k, v in masks_by_class.items()}


def _detect_compiled_model(compiled_arg: str) -> Path | None:
    if compiled_arg:
        p = Path(compiled_arg)
        return p if p.exists() else None
    for p in sorted(Path("artifacts/ptq/compiled").glob("*.bin")):
        return p
    for p in sorted(Path("artifacts/ptq/compiled").glob("*.hbm")):
        return p
    return None


def _load_compiled_runner(model_path: Path, classes_num: int, conf: float, nms: float) -> tuple[Any | None, str]:
    sample_runtime = ROOT / "thirdparty/rdk_model_zoo/samples/vision/ultralytics_yolo26/runtime/python"
    if not sample_runtime.exists():
        return None, f"sample runtime path missing: {sample_runtime}"
    if str(sample_runtime) not in sys.path:
        sys.path.insert(0, str(sample_runtime))

    try:
        from yolo26_seg import YOLO26Seg, YOLO26SegConfig
    except Exception as exc:  # noqa: BLE001
        return None, f"failed to import yolo26_seg runtime: {type(exc).__name__}: {exc}"

    try:
        cfg = YOLO26SegConfig(
            model_path=str(model_path),
            classes_num=classes_num,
            score_thres=conf,
            nms_thres=nms,
            resize_type=0,
        )
        model = YOLO26Seg(cfg)
    except Exception as exc:  # noqa: BLE001
        return None, f"failed to load compiled model runtime: {type(exc).__name__}: {exc}"
    return model, ""


def main() -> int:
    args = parse_args()
    pt_path = Path(args.pt)
    onnx_path = Path(args.onnx)
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    overlays_dir = out_dir / "e2e_overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    if not pt_path.exists() or not onnx_path.exists() or not images_dir.exists():
        print("[ERROR] Missing required input path(s)")
        return 2

    class_names = load_class_names(args.classes)
    n_classes = len(class_names)

    images = list_images(images_dir, args.max_n)
    if not images:
        print(f"[ERROR] No images found in {images_dir}")
        return 2

    pt_model = YOLO(str(pt_path), task="segment")
    onnx_model = YOLO(str(onnx_path), task="segment")

    compiled_path = _detect_compiled_model(args.compiled)
    compiled_runner = None
    compiled_status = "not_requested"
    compiled_reason = ""
    if compiled_path is None:
        compiled_status = "fallback_onnx"
        compiled_reason = "compiled artifact not found; using ONNX fallback"
    else:
        compiled_runner, err = _load_compiled_runner(compiled_path, n_classes, args.conf, args.nms)
        if compiled_runner is None:
            compiled_status = "fallback_onnx"
            compiled_reason = err
        else:
            compiled_status = "compiled_runtime"

    report_images = []

    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] failed to read image: {img_path}")
            continue
        h, w = img.shape[:2]

        pt_res = pt_model.predict(
            source=img,
            conf=args.conf,
            device=args.device,
            imgsz=(args.img_h, args.img_w),
            retina_masks=True,
            verbose=False,
        )[0]
        onnx_res = onnx_model.predict(
            source=img,
            conf=args.conf,
            device=args.device,
            imgsz=(args.img_h, args.img_w),
            retina_masks=True,
            verbose=False,
        )[0]

        pt_instances = instances_from_ultralytics_result(pt_res, class_names)
        onnx_instances = instances_from_ultralytics_result(onnx_res, class_names)
        pt_masks_by_cls = _class_masks_from_ultralytics(pt_res, n_classes, h, w)
        onnx_masks_by_cls = _class_masks_from_ultralytics(onnx_res, n_classes, h, w)

        if compiled_runner is not None:
            xyxy, score, cls, masks = compiled_runner.predict(
                img, resize_type=0, score_thres=args.conf, nms_thres=args.nms
            )
            comp_instances = instances_from_compiled_outputs(xyxy, score, cls, masks, class_names)
            comp_masks_by_cls = _class_masks_from_compiled(cls, masks, n_classes, h, w)
            compiled_backend = "compiled_runtime"
        else:
            comp_instances = onnx_instances
            comp_masks_by_cls = onnx_masks_by_cls
            compiled_backend = "onnx_fallback"

        iou_onnx_vs_pt = {}
        iou_comp_vs_pt = {}
        for cid in range(n_classes):
            i1 = _iou(onnx_masks_by_cls[cid], pt_masks_by_cls[cid])
            i2 = _iou(comp_masks_by_cls[cid], pt_masks_by_cls[cid])
            iou_onnx_vs_pt[class_names[cid]] = i1
            iou_comp_vs_pt[class_names[cid]] = i2

        pt_vis = draw_instances(img, pt_instances)
        onnx_vis = draw_instances(img, onnx_instances)
        comp_vis = draw_instances(img, comp_instances)
        side = cv2.hconcat([pt_vis, onnx_vis, comp_vis])
        cv2.putText(
            side,
            "PT | ONNX | COMPILED",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        side_path = overlays_dir / f"{img_path.stem}_pt_onnx_compiled.jpg"
        cv2.imwrite(str(side_path), side)

        image_report = {
            "image": str(img_path),
            "overlay_side_by_side": str(side_path),
            "compiled_backend": compiled_backend,
            "pt_counts": _counts_from_instances(pt_instances, n_classes),
            "onnx_counts": _counts_from_instances(onnx_instances, n_classes),
            "compiled_counts": _counts_from_instances(comp_instances, n_classes),
            "pt_area_by_class": _areas_from_masks(pt_masks_by_cls),
            "onnx_area_by_class": _areas_from_masks(onnx_masks_by_cls),
            "compiled_area_by_class": _areas_from_masks(comp_masks_by_cls),
            "iou_onnx_vs_pt": iou_onnx_vs_pt,
            "iou_compiled_vs_pt": iou_comp_vs_pt,
            "pt_instances": [asdict(x) for x in pt_instances],
            "onnx_instances": [asdict(x) for x in onnx_instances],
            "compiled_instances": [asdict(x) for x in comp_instances],
        }
        report_images.append(image_report)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "paths": {
            "pt": str(pt_path),
            "onnx": str(onnx_path),
            "compiled": str(compiled_path) if compiled_path else "",
            "images_dir": str(images_dir),
        },
        "preprocess_contract": {
            "img_w": args.img_w,
            "img_h": args.img_h,
            "letterbox": False,
            "color_order": "BGR->RGB",
            "normalize": "float32/255.0",
        },
        "classes": {i: n for i, n in enumerate(class_names)},
        "compiled_status": compiled_status,
        "compiled_reason": compiled_reason,
        "commands": {
            "pt_infer": f"ultralytics YOLO(task=segment) {pt_path} imgsz=({args.img_h},{args.img_w})",
            "onnx_infer": f"ultralytics YOLO(task=segment) {onnx_path} imgsz=({args.img_h},{args.img_w})",
            "compiled_infer": "yolo26_seg runtime predict(img, resize_type=0) when available; ONNX fallback otherwise",
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": __import__("ultralytics").__version__,
        },
        "images": report_images,
    }

    json_path = out_dir / "e2e_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# E2E Verify Report",
        "",
        f"- UTC: {report['timestamp_utc']}",
        f"- PT: `{pt_path}`",
        f"- ONNX: `{onnx_path}`",
        f"- Compiled: `{compiled_path}`" if compiled_path else "- Compiled: not found",
        f"- Compiled status: `{compiled_status}`",
        f"- Compiled note: `{compiled_reason}`" if compiled_reason else "- Compiled note: none",
        "- Preprocess: resize 640x352, no letterbox, BGR->RGB, /255",
        "",
        "## Per-Image Summary",
        "",
    ]
    for item in report_images:
        md_lines.append(f"### {Path(item['image']).name}")
        md_lines.append(f"- Overlay: `{item['overlay_side_by_side']}`")
        md_lines.append(f"- PT counts: `{item['pt_counts']}`")
        md_lines.append(f"- ONNX counts: `{item['onnx_counts']}`")
        md_lines.append(f"- Compiled counts: `{item['compiled_counts']}`")
        md_lines.append(f"- IoU ONNX vs PT: `{item['iou_onnx_vs_pt']}`")
        md_lines.append(f"- IoU Compiled vs PT: `{item['iou_compiled_vs_pt']}`")
        md_lines.append("")
    md_path = out_dir / "e2e_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[INFO] Wrote JSON: {json_path}")
    print(f"[INFO] Wrote Markdown: {md_path}")
    print(f"[INFO] Overlay dir: {overlays_dir}")
    print(f"[INFO] Compiled status: {compiled_status}")
    if compiled_reason:
        print(f"[INFO] Compiled note: {compiled_reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
