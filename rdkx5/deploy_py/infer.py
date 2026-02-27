#!/usr/bin/env python3
"""RDK X5 deployment inference demo (single image or directory)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from postprocess import (
    SegInstance,
    instances_from_compiled_outputs,
    instances_from_ultralytics_result,
    load_class_names,
)
from utils_vis import draw_instances


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RDK X5 deploy inference demo")
    parser.add_argument("--model", required=True, help="Compiled artifact (.bin/.hbm) or .onnx/.pt fallback")
    parser.add_argument("--input", required=True, help="Image path or directory")
    parser.add_argument("--out_dir", default="artifacts/deploy_test/py")
    parser.add_argument("--classes", default="configs/classes.yaml")
    parser.add_argument("--max_n", type=int, default=0, help="Max images to run (0=all)")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--img_w", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=352)
    parser.add_argument(
        "--fallback_model",
        default="artifacts/export/best_op11_640x352.onnx",
        help="Used when compiled runtime libs are unavailable",
    )
    return parser.parse_args()


def list_images(input_path: Path, max_n: int) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    images = sorted([p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if max_n > 0:
        images = images[:max_n]
    return images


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


def _run_ultralytics(
    model_path: Path,
    images: list[Path],
    class_names: list[str],
    out_dir: Path,
    conf: float,
    device: str,
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    overlays_dir = out_dir / "overlays"
    json_dir = out_dir / "results"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path), task="segment")
    image_reports = []
    total_infer_s = 0.0

    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Failed to read: {img_path}")
            continue

        t0 = time.perf_counter()
        res = model.predict(
            source=img,
            conf=conf,
            device=device,
            imgsz=(img_h, img_w),
            retina_masks=True,
            verbose=False,
        )[0]
        dt = time.perf_counter() - t0
        total_infer_s += dt

        instances = instances_from_ultralytics_result(res, class_names)
        vis = draw_instances(img, instances)

        out_img = overlays_dir / img_path.name
        cv2.imwrite(str(out_img), vis)

        per_image = {
            "image": str(img_path),
            "overlay": str(out_img),
            "num_instances": len(instances),
            "instances": [x.to_dict() for x in instances],
            "infer_ms": dt * 1000.0,
        }
        out_json = json_dir / f"{img_path.stem}.json"
        out_json.write_text(json.dumps(per_image, indent=2), encoding="utf-8")
        image_reports.append(per_image)

    n = len(image_reports)
    fps = (n / total_infer_s) if total_infer_s > 0 and n > 0 else 0.0
    return {
        "backend": "ultralytics",
        "model": str(model_path),
        "images_processed": n,
        "avg_infer_ms": (total_infer_s / n * 1000.0) if n > 0 else 0.0,
        "fps": fps,
        "reports": image_reports,
    }


def _run_compiled(
    compiled_model: Any,
    model_path: Path,
    images: list[Path],
    class_names: list[str],
    out_dir: Path,
    conf: float,
    nms: float,
) -> dict[str, Any]:
    overlays_dir = out_dir / "overlays"
    json_dir = out_dir / "results"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    image_reports = []
    total_infer_s = 0.0

    for img_path in images:
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Failed to read: {img_path}")
            continue

        t0 = time.perf_counter()
        xyxy, score, cls, masks = compiled_model.predict(img, resize_type=0, score_thres=conf, nms_thres=nms)
        dt = time.perf_counter() - t0
        total_infer_s += dt

        instances: list[SegInstance] = instances_from_compiled_outputs(xyxy, score, cls, masks, class_names)
        vis = draw_instances(img, instances)

        out_img = overlays_dir / img_path.name
        cv2.imwrite(str(out_img), vis)

        per_image = {
            "image": str(img_path),
            "overlay": str(out_img),
            "num_instances": len(instances),
            "instances": [x.to_dict() for x in instances],
            "infer_ms": dt * 1000.0,
        }
        out_json = json_dir / f"{img_path.stem}.json"
        out_json.write_text(json.dumps(per_image, indent=2), encoding="utf-8")
        image_reports.append(per_image)

    n = len(image_reports)
    fps = (n / total_infer_s) if total_infer_s > 0 and n > 0 else 0.0
    return {
        "backend": "rdk_compiled",
        "model": str(model_path),
        "images_processed": n,
        "avg_infer_ms": (total_infer_s / n * 1000.0) if n > 0 else 0.0,
        "fps": fps,
        "reports": image_reports,
    }


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    input_path = Path(args.input)
    out_dir = Path(args.out_dir)

    if not input_path.exists():
        print(f"[ERROR] Input path not found: {input_path}")
        return 2

    class_names = load_class_names(args.classes)
    images = list_images(input_path, args.max_n)
    if not images:
        print(f"[ERROR] No images found from: {input_path}")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    ext = model_path.suffix.lower()
    fallback_reason = ""

    if ext in {".bin", ".hbm"}:
        compiled_runner, err = _load_compiled_runner(model_path, len(class_names), args.conf, args.nms)
        if compiled_runner is not None:
            summary = _run_compiled(compiled_runner, model_path, images, class_names, out_dir, args.conf, args.nms)
        else:
            fallback_reason = err
            fb = Path(args.fallback_model)
            if not fb.exists():
                print(f"[ERROR] compiled backend unavailable: {fallback_reason}")
                print(f"[ERROR] fallback model not found: {fb}")
                return 2
            print(f"[WARN] compiled backend unavailable: {fallback_reason}")
            print(f"[INFO] falling back to ultralytics backend with: {fb}")
            summary = _run_ultralytics(fb, images, class_names, out_dir, args.conf, args.device, args.img_w, args.img_h)
            summary["backend"] = "ultralytics_fallback"
            summary["compiled_model_requested"] = str(model_path)
            summary["fallback_reason"] = fallback_reason
    else:
        if not model_path.exists():
            print(f"[ERROR] model file not found: {model_path}")
            return 2
        summary = _run_ultralytics(model_path, images, class_names, out_dir, args.conf, args.device, args.img_w, args.img_h)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[INFO] Backend: {summary['backend']}")
    print(f"[INFO] Images processed: {summary['images_processed']}")
    print(f"[INFO] Avg infer ms: {summary['avg_infer_ms']:.2f}")
    print(f"[INFO] FPS: {summary['fps']:.2f}")
    print(f"[INFO] Output dir: {out_dir}")
    print(f"[INFO] Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
