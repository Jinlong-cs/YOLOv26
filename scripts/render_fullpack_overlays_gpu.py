#!/usr/bin/env python3
"""Render fullpack overlays with mandatory GPU inference.

Output image: left=GT labels, right=Pred masks.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PALETTE = {
    0: (60, 180, 75),
    1: (75, 25, 230),
    2: (0, 130, 200),
    3: (245, 130, 48),
}
CLASS_NAMES = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "wall_or_solid_obstacle",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render GPU overlays for dataset_v4_fullpack")
    p.add_argument("--fullpack_dir", default="data/self_data/dataset_v4_fullpack")
    p.add_argument("--pt", default="")
    p.add_argument("--onnx", default="")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max_n", type=int, default=0, help="0 = all")
    p.add_argument("--mask_alpha", type=float, default=0.5)
    p.add_argument("--pred_stairs_thr", type=float, default=0.002)
    return p.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def parse_label_instances(label_path: Path) -> list[tuple[int, np.ndarray]]:
    out: list[tuple[int, np.ndarray]] = []
    if not label_path.exists():
        return out
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) < 7:
            continue
        try:
            cid = int(float(toks[0]))
            coords = np.array([float(x) for x in toks[1:]], dtype=np.float32)
        except Exception:  # noqa: BLE001
            continue
        if cid not in CLASS_NAMES or coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        if len(pts) < 3:
            continue
        out.append((cid, pts))
    return out


def instances_to_masks(instances: list[tuple[int, np.ndarray]], h: int, w: int) -> dict[int, np.ndarray]:
    masks = {cid: np.zeros((h, w), dtype=np.uint8) for cid in CLASS_NAMES}
    for cid, pts_norm in instances:
        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(masks[cid], [pts], 1)
    return masks


def pred_to_masks(result: Any, h: int, w: int) -> dict[int, np.ndarray]:
    masks = {cid: np.zeros((h, w), dtype=np.uint8) for cid in CLASS_NAMES}
    if result is None:
        return masks
    boxes = getattr(result, "boxes", None)
    segs = getattr(result, "masks", None)
    if boxes is None or segs is None or getattr(segs, "data", None) is None:
        return masks

    cls = boxes.cls
    data = segs.data
    if cls is None or data is None:
        return masks

    cls_np = cls.detach().cpu().numpy().astype(np.int32)
    data_np = data.detach().cpu().numpy()
    n = min(len(cls_np), len(data_np))
    for i in range(n):
        cid = int(cls_np[i])
        if cid not in masks:
            continue
        m = data_np[i] > 0.5
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        masks[cid] = np.logical_or(masks[cid] > 0, m).astype(np.uint8)
    return masks


def draw_mask_overlay(img: np.ndarray, masks: dict[int, np.ndarray], alpha: float) -> np.ndarray:
    out = img.copy()
    a = float(np.clip(alpha, 0.0, 1.0))
    for cid, mask in masks.items():
        color = np.array(PALETTE[cid], dtype=np.float32)
        idx = mask > 0
        if np.any(idx):
            out[idx] = ((1.0 - a) * out[idx].astype(np.float32) + a * color).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 20:
                continue
            cv2.drawContours(out, [c], -1, PALETTE[cid], 1, cv2.LINE_AA)
    return out


def ratios(masks: dict[int, np.ndarray]) -> dict[int, float]:
    h, w = next(iter(masks.values())).shape
    total = float(max(1, h * w))
    return {cid: float(mask.sum() / total) for cid, mask in masks.items()}


def load_review_table(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            name = (row.get("image_name", "") or "").strip()
            if name:
                out[name] = row
    return out


def find_default_onnx() -> Path | None:
    root = Path("artifacts/export")
    if not root.exists():
        return None
    cands = sorted(root.glob("*op11_640x352.onnx"))
    if cands:
        return cands[-1]
    cands = sorted(root.glob("*.onnx"))
    return cands[-1] if cands else None


def find_default_pt() -> Path | None:
    run_best = sorted(Path("runs/segment").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime if p.exists() else 0)
    if run_best:
        return run_best[-1]
    art = Path("artifacts/export/best.pt")
    if art.exists():
        return art
    model = Path("yolo26n-seg.pt")
    return model if model.exists() else None


def select_backend(args: argparse.Namespace) -> tuple[str, Path, Any]:
    from ultralytics import YOLO

    onnx_path = Path(args.onnx) if args.onnx else find_default_onnx()

    ort_cuda_available = False
    ort_providers: list[str] = []
    try:
        import onnxruntime as ort  # type: ignore

        ort_providers = list(ort.get_available_providers())
        ort_cuda_available = "CUDAExecutionProvider" in ort_providers
    except Exception:  # noqa: BLE001
        ort_cuda_available = False

    if onnx_path and onnx_path.exists() and ort_cuda_available:
        model = YOLO(str(onnx_path), task="segment")
        print(f"[INFO] backend selected: onnxruntime-gpu")
        print(f"[INFO] onnx model: {onnx_path}")
        print(f"[INFO] ort providers: {ort_providers}")
        return "onnxruntime-gpu", onnx_path, model

    try:
        import torch  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"torch import failed and onnxruntime-gpu unavailable: {exc}") from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU unavailable: neither onnxruntime-gpu nor torch CUDA path is available. "
            "CPU inference is forbidden for overlays."
        )

    pt_path = Path(args.pt) if args.pt else find_default_pt()
    if pt_path is None or not pt_path.exists():
        raise FileNotFoundError("No PT model found for torch CUDA fallback")

    model = YOLO(str(pt_path), task="segment")
    print("[INFO] backend selected: torch-cuda")
    print(f"[INFO] pt model: {pt_path}")
    return "torch-cuda", pt_path, model


def main() -> int:
    args = parse_args()

    fullpack = Path(args.fullpack_dir)
    images_dir = fullpack / "images_all"
    labels_dir = fullpack / "labels_all"
    overlays_dir = fullpack / "overlays_all"
    table_csv = fullpack / "tables" / "review_table.csv"

    for p in [images_dir, labels_dir]:
        if not p.exists():
            print(f"[ERROR] path not found: {p}")
            return 2
    overlays_dir.mkdir(parents=True, exist_ok=True)

    try:
        backend, model_path, model = select_backend(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] backend selection failed: {exc}")
        return 2

    rows = load_review_table(table_csv)
    images = list_images(images_dir)
    if args.max_n > 0:
        images = images[: args.max_n]
    if not images:
        print("[ERROR] no images found")
        return 2

    written = 0
    for start in range(0, len(images), max(1, int(args.batch))):
        batch = images[start : start + max(1, int(args.batch))]
        srcs = [str(p) for p in batch]

        # GPU-only inference path.
        preds = model.predict(
            source=srcs,
            conf=float(args.conf),
            imgsz=int(args.imgsz),
            device=0,
            batch=max(1, int(args.batch)),
            verbose=False,
            stream=False,
            retina_masks=True,
        )

        for img_path, pred in zip(batch, preds, strict=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]

            gt_label = labels_dir / f"{img_path.stem}.txt"
            gt_masks = instances_to_masks(parse_label_instances(gt_label), h, w)
            pd_masks = pred_to_masks(pred, h, w)

            gt_vis = draw_mask_overlay(img, gt_masks, alpha=args.mask_alpha)
            pd_vis = draw_mask_overlay(img, pd_masks, alpha=args.mask_alpha)

            gt_r = ratios(gt_masks)
            pd_r = ratios(pd_masks)

            panel = np.concatenate([gt_vis, pd_vis], axis=1)
            cv2.putText(panel, "GT", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(panel, "PRED", (w + 10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

            row = rows.get(img_path.name, {})
            split = row.get("split", "")
            risk = row.get("risk_score", "")
            trig = row.get("triggers", "")
            trig_disp = trig if len(trig) <= 90 else trig[:87] + "..."
            ramp = row.get("ramp_exempted", "")

            pred_stairs_det = int(pd_r.get(1, 0.0) > float(args.pred_stairs_thr))
            pred_risk_ratio = float(pd_r.get(1, 0.0) / max(1e-6, gt_r.get(1, 0.0)))

            lines = [
                f"name={img_path.name} split={split} risk={risk} ramp_exempted={ramp}",
                f"triggers={trig_disp if trig_disp else 'none'}",
                (
                    "GT px ratio: "
                    f"dri={gt_r[0]:.3f} stairs={gt_r[1]:.3f} guard={gt_r[2]:.3f} wall={gt_r[3]:.3f}"
                ),
                (
                    "PRED px ratio: "
                    f"dri={pd_r[0]:.3f} stairs={pd_r[1]:.3f} guard={pd_r[2]:.3f} wall={pd_r[3]:.3f}"
                ),
                f"pred_stairs_det={pred_stairs_det} pred_stairs_to_gt_ratio={pred_risk_ratio:.3f}",
                f"backend={backend}",
            ]

            y = 48
            for line in lines:
                cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
                y += 24

            out_path = overlays_dir / f"{img_path.stem}.jpg"
            if cv2.imwrite(str(out_path), panel):
                written += 1

        done = min(len(images), start + len(batch))
        if done % 100 == 0 or done == len(images):
            print(f"[INFO] rendered {done}/{len(images)}")

    print(f"[INFO] overlays written: {written}/{len(images)}")
    print(f"[INFO] backend: {backend}")
    print(f"[INFO] model: {model_path}")
    print(f"[INFO] overlays_dir: {overlays_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
