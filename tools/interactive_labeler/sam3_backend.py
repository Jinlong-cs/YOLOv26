#!/usr/bin/env python3
"""SAM3 backend wrapper for interactive point/negative-point/box prompting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sam3Result:
    mask: np.ndarray | None
    message: str


class SAM3Backend:
    def __init__(self, model_path: str | Path = "weights/sam3.pt", device: str | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SAM3 model not found: {self.model_path}")

        self.device = self._choose_device(device)
        from ultralytics import SAM

        self.model = SAM(str(self.model_path))

    @staticmethod
    def _choose_device(device: str | None) -> str:
        if device and str(device).strip() != "":
            return str(device)
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
        except Exception:  # noqa: BLE001
            pass
        return "cpu"

    def predict_mask(
        self,
        image: np.ndarray,
        pos_points: list[tuple[int, int]] | None = None,
        neg_points: list[tuple[int, int]] | None = None,
        box_xyxy: tuple[int, int, int, int] | None = None,
        threshold: float = 0.5,
        imgsz: int | None = None,
    ) -> Sam3Result:
        if image is None:
            return Sam3Result(mask=None, message="image is None")

        h, w = image.shape[:2]
        pos_points = pos_points or []
        neg_points = neg_points or []

        points: list[list[int]] = []
        labels: list[int] = []
        for x, y in pos_points:
            points.append([int(x), int(y)])
            labels.append(1)
        for x, y in neg_points:
            points.append([int(x), int(y)])
            labels.append(0)

        bboxes = None
        if box_xyxy is not None:
            x1, y1, x2, y2 = box_xyxy
            x1, x2 = sorted([int(x1), int(x2)])
            y1, y2 = sorted([int(y1), int(y2)])
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))
            if x2 > x1 and y2 > y1:
                bboxes = [[x1, y1, x2, y2]]

        if not points and bboxes is None:
            return Sam3Result(mask=None, message="No prompts: add points or draw a box first")

        try:
            res = self.model.predict(
                source=image,
                points=points if points else None,
                labels=labels if labels else None,
                bboxes=bboxes,
                device=self.device,
                imgsz=imgsz or max(h, w),
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            return Sam3Result(mask=None, message=f"SAM3 inference failed: {exc}")

        if not res:
            return Sam3Result(mask=None, message="SAM3 returned empty result")

        r0 = res[0]
        masks_obj = getattr(r0, "masks", None)
        if masks_obj is None or getattr(masks_obj, "data", None) is None:
            return Sam3Result(mask=None, message="SAM3 returned no masks")

        data = masks_obj.data.detach().cpu().numpy()
        if data.size == 0:
            return Sam3Result(mask=None, message="SAM3 mask tensor is empty")

        union = np.zeros((h, w), dtype=bool)
        for i in range(data.shape[0]):
            m = data[i]
            if m.shape[0] != h or m.shape[1] != w:
                import cv2

                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            union |= m > float(threshold)

        if not np.any(union):
            return Sam3Result(mask=None, message="SAM3 mask is empty after threshold")
        px = int(union.sum())
        ratio = float(px / max(1, h * w))
        return Sam3Result(mask=union.astype(np.uint8), message=f"Mask ready: pixels={px}, ratio={ratio:.4f}")
