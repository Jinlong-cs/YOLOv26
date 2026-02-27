#!/usr/bin/env python3
"""Postprocess helpers for YOLO26 segmentation deployment demos."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass
class SegInstance:
    class_id: int
    class_name: str
    score: float
    bbox_xyxy: list[float]
    polygon_xy: list[list[float]]
    mask_area: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_class_names(classes_yaml: str | Path) -> list[str]:
    data = yaml.safe_load(Path(classes_yaml).read_text(encoding="utf-8"))
    names = data.get("names", {})
    if isinstance(names, dict):
        out = [""] * (max(int(k) for k in names.keys()) + 1)
        for k, v in names.items():
            out[int(k)] = str(v)
        return out
    if isinstance(names, list):
        return [str(x) for x in names]
    raise ValueError(f"Invalid names format in {classes_yaml}")


def mask_to_polygon(mask_u8: np.ndarray, epsilon_ratio: float = 0.002) -> list[list[float]]:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if contour.shape[0] < 3:
        return []
    eps = epsilon_ratio * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps, True)
    if approx.shape[0] < 3:
        return []
    return [[float(x), float(y)] for [[x, y]] in approx]


def instances_from_ultralytics_result(result: Any, class_names: list[str]) -> list[SegInstance]:
    instances: list[SegInstance] = []
    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)

    if boxes is None or len(boxes) == 0:
        return instances

    n = len(boxes)
    polys = []
    if masks is not None and hasattr(masks, "xy"):
        polys = masks.xy

    for i in range(n):
        cls_id = int(boxes.cls[i].item()) if hasattr(boxes, "cls") else -1
        score = float(boxes.conf[i].item()) if hasattr(boxes, "conf") else 0.0
        bbox = [float(v) for v in boxes.xyxy[i].tolist()] if hasattr(boxes, "xyxy") else [0, 0, 0, 0]
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"

        polygon_xy: list[list[float]] = []
        if i < len(polys):
            polygon_xy = [[float(x), float(y)] for x, y in polys[i]]

        mask_area = 0
        if polygon_xy:
            p = np.array(polygon_xy, dtype=np.int32).reshape(-1, 1, 2)
            mask_area = int(cv2.contourArea(p))

        instances.append(
            SegInstance(
                class_id=cls_id,
                class_name=name,
                score=score,
                bbox_xyxy=bbox,
                polygon_xy=polygon_xy,
                mask_area=mask_area,
            )
        )
    return instances


def instances_from_compiled_outputs(
    xyxy: np.ndarray,
    score: np.ndarray,
    cls: np.ndarray,
    masks: np.ndarray,
    class_names: list[str],
) -> list[SegInstance]:
    instances: list[SegInstance] = []
    n = int(len(score))
    for i in range(n):
        cls_id = int(cls[i])
        name = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"class_{cls_id}"
        bbox = [float(v) for v in np.asarray(xyxy[i]).tolist()]
        mask_bool = np.asarray(masks[i]).astype(bool)
        mask_u8 = (mask_bool.astype(np.uint8) * 255)
        polygon_xy = mask_to_polygon(mask_u8)
        mask_area = int(mask_bool.sum())
        instances.append(
            SegInstance(
                class_id=cls_id,
                class_name=name,
                score=float(score[i]),
                bbox_xyxy=bbox,
                polygon_xy=polygon_xy,
                mask_area=mask_area,
            )
        )
    return instances
