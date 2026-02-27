#!/usr/bin/env python3
"""ONNX inference + auto-postprocess + visualization demo (no Horizon toolchain)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.onnx_postprocess import (
    decode_detections,
    extract_det_and_proto,
    infer_schema,
    load_class_names,
    nms_by_class,
)
from tools.preprocess import preprocess_bgr
from tools.roi import roi_mask, roi_rect


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
COLORS = [
    (44, 160, 44),    # drivable_area
    (255, 127, 14),   # stairs
    (214, 39, 40),    # guardrail
    (31, 119, 180),   # other_obstacle
]


def str2bool(v: str) -> bool:
    x = v.strip().lower()
    if x in {"1", "true", "yes", "y"}:
        return True
    if x in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ONNX segmentation inference + visualization demo")
    parser.add_argument("--onnx", default="artifacts/export/best_op11_640x352.onnx")
    parser.add_argument("--input", required=True, help="Input image path or directory")
    parser.add_argument("--out_dir", default="artifacts/onnx_demo")
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--mask_thr", type=float, default=0.5)
    parser.add_argument("--max_n", type=int, default=50)
    parser.add_argument("--save_proto_debug", action="store_true")
    parser.add_argument("--dump_schema", action="store_true")
    parser.add_argument("--roi_preset", default="lower_center")
    parser.add_argument("--risk_thr", type=float, default=0.02)
    parser.add_argument("--nms_iou", type=float, default=-1.0, help="Optional NMS IoU > 0 to enable")
    parser.add_argument("--provider", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--risk", dest="risk", action="store_true", help="Enable stairs risk computation")
    parser.add_argument("--no-risk", dest="risk", action="store_false", help="Disable stairs risk computation")
    parser.set_defaults(risk=True)
    return parser.parse_args()


def list_images(input_path: Path, max_n: int) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    images = sorted([p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if max_n > 0:
        images = images[:max_n]
    return images


def choose_providers(mode: str) -> list[str]:
    available = ort.get_available_providers()
    if mode == "cpu":
        return ["CPUExecutionProvider"]
    if mode == "cuda":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        print("[WARN] CUDAExecutionProvider unavailable, falling back to CPUExecutionProvider")
        return ["CPUExecutionProvider"]
    # auto
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _save_proto_debug_image(proto: np.ndarray, out_path: Path) -> None:
    mean_map = proto.mean(axis=0)
    mean_map = (mean_map - mean_map.min()) / (mean_map.max() - mean_map.min() + 1e-6)
    img = (mean_map * 255.0).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def _draw_overlay(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    alpha: float = 0.35,
) -> np.ndarray:
    vis = image_bgr.copy()
    mask_layer = image_bgr.copy()

    for det in detections:
        cid = int(det["class_id"])
        color = COLORS[cid % len(COLORS)]
        mask = det.get("mask_bin")
        if isinstance(mask, np.ndarray) and mask.dtype == bool and mask.any():
            mask_layer[mask] = color

    vis = cv2.addWeighted(mask_layer, alpha, vis, 1.0 - alpha, 0.0)

    for det in detections:
        cid = int(det["class_id"])
        color = COLORS[cid % len(COLORS)]
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']}:{det['conf']:.2f}"
        cv2.putText(
            vis,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return vis


def _risk_from_detections(
    detections: list[dict[str, Any]],
    width: int,
    height: int,
    roi_preset: str,
) -> dict[str, Any]:
    roi = roi_mask(roi_preset, width, height)
    stairs_union = np.zeros((height, width), dtype=bool)
    for det in detections:
        if int(det["class_id"]) == 1:
            m = det.get("mask_bin")
            if isinstance(m, np.ndarray) and m.shape == stairs_union.shape:
                stairs_union |= m.astype(bool)

    inter = np.logical_and(stairs_union, roi)
    roi_area = int(roi.sum())
    stairs_roi_area = int(inter.sum())
    ratio = float(stairs_roi_area / max(1, roi_area))
    x1, y1, x2, y2 = roi_rect(roi_preset, width, height)
    return {
        "roi_preset": roi_preset,
        "roi_xyxy": [x1, y1, x2, y2],
        "roi_area": roi_area,
        "stairs_roi_area": stairs_roi_area,
        "stairs_mask_area_ratio": ratio,
    }


def main() -> int:
    args = parse_args()
    onnx_path = Path(args.onnx)
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    overlays_dir = out_dir / "overlays"
    json_dir = out_dir / "json"
    risk_dir = out_dir / "risk"
    proto_dir = out_dir / "proto_debug"

    if not onnx_path.exists():
        print(f"[ERROR] ONNX not found: {onnx_path}")
        return 2
    if not input_path.exists():
        print(f"[ERROR] Input path not found: {input_path}")
        return 2

    class_names = load_class_names(args.classes)
    nc = len(class_names)

    images = list_images(input_path, args.max_n)
    if not images:
        print(f"[ERROR] No images found for input={input_path}")
        return 2

    providers = choose_providers(args.provider)
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    input_meta = sess.get_inputs()[0]
    input_name = input_meta.name
    output_names = [o.name for o in sess.get_outputs()]
    print(f"[INFO] ONNX providers: {providers}")
    print(f"[INFO] ONNX input: {input_name}, shape={input_meta.shape}")
    print(f"[INFO] ONNX outputs: {output_names}")

    overlays_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    if args.risk:
        risk_dir.mkdir(parents=True, exist_ok=True)
    if args.save_proto_debug:
        proto_dir.mkdir(parents=True, exist_ok=True)

    # Infer schema from first image.
    first_img = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
    if first_img is None:
        print(f"[ERROR] Failed to read first image: {images[0]}")
        return 2
    first_inp = preprocess_bgr(first_img, w=640, h=352, to_tensor="numpy", add_batch=True).astype(np.float32)
    first_outs = sess.run(None, {input_name: first_inp})
    det_rows, proto, out_meta = extract_det_and_proto(output_names, first_outs)
    schema, schema_reports = infer_schema(det_rows, proto, nc=nc, img_w=640, img_h=352)

    if args.dump_schema:
        print("[INFO] Chosen schema:")
        print(json.dumps(schema.to_dict(), indent=2, ensure_ascii=False))
        print("[INFO] Candidate schema reports:")
        print(json.dumps(schema_reports, indent=2, ensure_ascii=False))
        print("[INFO] Output selection:")
        print(json.dumps(out_meta, indent=2, ensure_ascii=False))

    if args.save_proto_debug and proto is not None:
        _save_proto_debug_image(proto, proto_dir / f"{images[0].stem}_proto_mean.png")

    risk_exceed = 0
    processed = 0
    total_det = 0
    for idx, img_path in enumerate(images):
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f"[WARN] Failed to read: {img_path}")
            continue

        inp = preprocess_bgr(img_bgr, w=640, h=352, to_tensor="numpy", add_batch=True).astype(np.float32)
        outputs = sess.run(None, {input_name: inp})
        det_rows, proto, _ = extract_det_and_proto(output_names, outputs)

        if args.save_proto_debug and proto is not None:
            _save_proto_debug_image(proto, proto_dir / f"{img_path.stem}_proto_mean.png")

        detections = decode_detections(
            det_rows=det_rows,
            proto=proto,
            schema=schema,
            class_names=class_names,
            conf_thr=args.conf,
            mask_thr=args.mask_thr,
            img_w=640,
            img_h=352,
            min_box_area=4.0,
        )
        if args.nms_iou > 0:
            detections = nms_by_class(detections, iou_thr=args.nms_iou)

        total_det += len(detections)
        processed += 1

        vis_base = cv2.resize(img_bgr, (640, 352), interpolation=cv2.INTER_LINEAR)
        vis = _draw_overlay(vis_base, detections)

        risk_info = None
        if args.risk:
            risk_info = _risk_from_detections(detections, 640, 352, args.roi_preset)
            if risk_info["stairs_mask_area_ratio"] >= args.risk_thr:
                risk_exceed += 1
            x1, y1, x2, y2 = risk_info["roi_xyxy"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                vis,
                f"stairs_roi_ratio={risk_info['stairs_mask_area_ratio']:.4f}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        out_overlay = overlays_dir / f"{img_path.stem}.jpg"
        cv2.imwrite(str(out_overlay), vis)

        det_json = []
        for d in detections:
            det_json.append(
                {
                    "class_id": int(d["class_id"]),
                    "class_name": d["class_name"],
                    "conf": float(d["conf"]),
                    "bbox_xyxy": [float(v) for v in d["bbox_xyxy"]],
                    "mask_area": int(d["mask_area"]),
                    "bbox_area": float(d["bbox_area"]),
                }
            )
        out_json = {
            "image": str(img_path),
            "onnx": str(onnx_path),
            "schema": schema.to_dict(),
            "num_detections": len(det_json),
            "detections": det_json,
        }
        (json_dir / f"{img_path.stem}.json").write_text(
            json.dumps(out_json, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if args.risk and risk_info is not None:
            risk_payload = {
                "image": str(img_path),
                "stairs_mask_area_ratio": float(risk_info["stairs_mask_area_ratio"]),
                "risk_threshold": float(args.risk_thr),
                "risk_exceeded": bool(risk_info["stairs_mask_area_ratio"] >= args.risk_thr),
                "roi": risk_info,
            }
            (risk_dir / f"{img_path.stem}.json").write_text(
                json.dumps(risk_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(
                f"[INFO] {idx+1:04d}/{len(images):04d} {img_path.name} det={len(det_json)} "
                f"stairs_ratio={risk_info['stairs_mask_area_ratio']:.4f}"
            )
        else:
            print(f"[INFO] {idx+1:04d}/{len(images):04d} {img_path.name} det={len(det_json)}")

    summary = {
        "onnx": str(onnx_path),
        "input": str(input_path),
        "images_requested": len(images),
        "images_processed": processed,
        "total_detections": total_det,
        "avg_det_per_image": (float(total_det) / processed) if processed > 0 else 0.0,
        "risk_enabled": bool(args.risk),
        "risk_threshold": float(args.risk_thr),
        "risk_exceed_count": int(risk_exceed),
        "schema": schema.to_dict(),
        "output_selection": out_meta,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[INFO] ---- ONNX demo summary ----")
    print(f"[INFO] processed={processed}, total_det={total_det}, avg_det={summary['avg_det_per_image']:.2f}")
    if args.risk:
        print(f"[INFO] stairs risk exceeded {risk_exceed}/{processed} images (thr={args.risk_thr})")
    print(f"[INFO] overlays: {overlays_dir}")
    print(f"[INFO] json: {json_dir}")
    if args.risk:
        print(f"[INFO] risk json: {risk_dir}")
    print(f"[INFO] summary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
