#!/usr/bin/env python3
"""Run segmentation predictions and log overlay images to Weights & Biases."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Log prediction overlays to W&B.")
    parser.add_argument("--model", required=True, help="Model weights path (.pt)")
    parser.add_argument("--data", required=True, help="Dataset yaml path")
    parser.add_argument("--project", default="wheelchair_stairs_seg", help="W&B project")
    parser.add_argument("--name", default="yolo26nseg_unified4class_predviz", help="W&B run name")
    parser.add_argument("--max_images", type=int, default=50, help="Number of val images to log")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Inference confidence")
    parser.add_argument("--device", default="0", help="Inference device")
    parser.add_argument("--out_dir", default="wheelchair_stairs_seg/prediction_overlays", help="Overlay output dir")
    return parser.parse_args()


def resolve_val_images(data_yaml_path: Path) -> list[Path]:
    data = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    root = Path(data.get("path", "."))
    val_rel = str(data.get("val", "images/val"))
    val_dir = root / val_rel
    if not val_dir.exists():
        return []
    imgs = sorted([p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    return imgs


def main() -> int:
    args = parse_args()

    model_path = Path(args.model)
    data_path = Path(args.data)
    out_dir = Path(args.out_dir)
    if not model_path.exists():
        print(f"[ERROR] model not found: {model_path}")
        return 2
    if not data_path.exists():
        print(f"[ERROR] dataset yaml not found: {data_path}")
        return 2

    try:
        import wandb
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] wandb import failed: {type(exc).__name__}: {exc}")
        return 2

    if not os.environ.get("WANDB_API_KEY") and not os.environ.get("WANDB_MODE"):
        os.environ["WANDB_MODE"] = "offline"
        print("[WARN] WANDB_API_KEY not set; forcing offline mode for prediction logging.")

    val_images = resolve_val_images(data_path)
    if not val_images:
        print("[ERROR] No validation images found from dataset.yaml")
        return 2
    val_images = val_images[: max(1, int(args.max_images))]

    run = wandb.init(project=args.project, name=args.name, job_type="prediction_viz")
    model = YOLO(str(model_path))
    out_dir.mkdir(parents=True, exist_ok=True)

    wb_images = []
    for i, img_path in enumerate(val_images, start=1):
        results = model.predict(
            source=str(img_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )
        if not results:
            continue
        plotted = results[0].plot()  # BGR uint8
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), plotted)
        wb_images.append(
            wandb.Image(
                cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB),
                caption=f"{i:03d} {img_path.name}",
            )
        )

    if wb_images:
        run.log({"prediction_overlays": wb_images})
        print(f"[INFO] Logged {len(wb_images)} overlays to W&B")
    else:
        print("[WARN] No overlays logged")

    run_url = getattr(run, "url", "")
    if run_url:
        print(f"[INFO] W&B run URL: {run_url}")
    else:
        print("[INFO] W&B run URL unavailable (offline mode or no cloud login).")

    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
