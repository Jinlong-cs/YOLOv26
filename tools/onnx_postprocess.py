#!/usr/bin/env python3
"""ONNX segmentation postprocess with auto schema inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
import yaml


@dataclass
class SchemaSpec:
    name: str
    box_mode: str  # xyxy | xywh_center | xywh_topleft
    cls_mode: str  # id | scores
    conf_mode: str  # direct | obj_cls
    coeff_start: int
    coeff_len: int
    conf_sigmoid: bool = False
    obj_sigmoid: bool = False
    cls_sigmoid: bool = False
    plausibility: float = 0.0
    evidence: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_class_names(classes_yaml: str) -> list[str]:
    data = yaml.safe_load(open(classes_yaml, "r", encoding="utf-8"))
    names = data.get("names", {})
    if isinstance(names, dict):
        max_idx = max(int(k) for k in names.keys())
        out = [""] * (max_idx + 1)
        for k, v in names.items():
            out[int(k)] = str(v)
        return out
    if isinstance(names, list):
        return [str(x) for x in names]
    raise ValueError(f"Invalid names format in {classes_yaml}")


def safe_sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _normalize_det_tensor(det: np.ndarray) -> np.ndarray:
    arr = np.asarray(det)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 for det tensor, got {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected det tensor ndim=2 after squeeze, got {arr.shape}")

    # Heuristic: rows are detections (N), cols are attributes (D)
    if arr.shape[0] <= 256 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return arr.astype(np.float32, copy=False)


def _standardize_proto(proto: np.ndarray) -> np.ndarray:
    arr = np.asarray(proto)
    if arr.ndim == 4:
        if arr.shape[0] == 1:
            arr = arr[0]
        else:
            # Keep first batch if unexpected batch dimension >1.
            arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Proto tensor should be 3D/4D, got {arr.shape}")

    # Candidate interpretations: CHW or HWC.
    candidates: list[tuple[float, np.ndarray]] = []

    chw = arr
    k1, h1, w1 = chw.shape
    if k1 <= 512 and h1 > 1 and w1 > 1:
        score1 = (4.0 if k1 == 32 else 0.0) + (2.0 if k1 <= 128 else 0.0) + (h1 * w1 / 10000.0)
        candidates.append((score1, chw))

    hwc = np.transpose(arr, (2, 0, 1))
    k2, h2, w2 = hwc.shape
    if k2 <= 512 and h2 > 1 and w2 > 1:
        score2 = (4.0 if k2 == 32 else 0.0) + (2.0 if k2 <= 128 else 0.0) + (h2 * w2 / 10000.0)
        candidates.append((score2, hwc))

    if not candidates:
        raise ValueError(f"Could not infer proto layout from shape {arr.shape}")

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1].astype(np.float32, copy=False)


def extract_det_and_proto(
    output_names: list[str],
    outputs: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    if not outputs:
        raise ValueError("ONNX produced no outputs")

    det_candidates: list[tuple[float, int]] = []
    for i, out in enumerate(outputs):
        arr = np.asarray(out)
        if arr.ndim == 3 and arr.shape[0] == 1:
            d_est = float(min(arr.shape[1], arr.shape[2]))
            n_est = float(max(arr.shape[1], arr.shape[2]))
            score = (1000.0 if d_est <= 512 else 0.0) + n_est - d_est
            det_candidates.append((score, i))
        elif arr.ndim == 2:
            d_est = float(min(arr.shape[0], arr.shape[1]))
            n_est = float(max(arr.shape[0], arr.shape[1]))
            score = (1000.0 if d_est <= 512 else 0.0) + n_est - d_est
            det_candidates.append((score, i))

    if not det_candidates:
        raise ValueError(f"No detection-like tensor found in outputs: {[o.shape for o in outputs]}")

    det_candidates.sort(key=lambda x: x[0], reverse=True)
    det_idx = det_candidates[0][1]
    det_rows = _normalize_det_tensor(outputs[det_idx])

    proto_best: np.ndarray | None = None
    proto_idx: int | None = None
    proto_score = -1e9
    for i, out in enumerate(outputs):
        if i == det_idx:
            continue
        arr = np.asarray(out)
        if arr.ndim not in (3, 4):
            continue
        try:
            p = _standardize_proto(arr)
        except Exception:
            continue
        k, hp, wp = p.shape
        score = (200.0 if k <= 512 else 0.0) + (10.0 if k == 32 else 0.0) + (hp * wp / 100.0)
        if score > proto_score:
            proto_best = p
            proto_idx = i
            proto_score = score

    meta = {
        "det_output_index": det_idx,
        "det_output_name": output_names[det_idx] if det_idx < len(output_names) else f"output_{det_idx}",
        "det_rows_shape": list(det_rows.shape),
        "proto_output_index": proto_idx,
        "proto_output_name": (
            output_names[proto_idx] if proto_idx is not None and proto_idx < len(output_names) else None
        ),
        "proto_shape": list(proto_best.shape) if proto_best is not None else None,
    }
    return det_rows, proto_best, meta


def _prob_from_raw(raw: np.ndarray, force_sigmoid: bool | None) -> tuple[np.ndarray, bool]:
    x = np.asarray(raw, dtype=np.float32)
    if force_sigmoid is True:
        return safe_sigmoid(x), True
    if force_sigmoid is False:
        return np.clip(x, 0.0, 1.0), False

    in01_ratio = float(np.mean((x >= 0.0) & (x <= 1.0)))
    if in01_ratio >= 0.8:
        return np.clip(x, 0.0, 1.0), False
    return safe_sigmoid(x), True


def _boxes_from_mode(rows: np.ndarray, mode: str) -> np.ndarray:
    b = rows[:, :4].astype(np.float32, copy=False)
    if mode == "xyxy":
        return b
    x, y, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    if mode == "xywh_center":
        x1 = x - 0.5 * w
        y1 = y - 0.5 * h
        x2 = x + 0.5 * w
        y2 = y + 0.5 * h
        return np.stack([x1, y1, x2, y2], axis=1)
    if mode == "xywh_topleft":
        x1 = x
        y1 = y
        x2 = x + w
        y2 = y + h
        return np.stack([x1, y1, x2, y2], axis=1)
    raise ValueError(f"Unsupported box mode: {mode}")


def _parse_rows_with_spec(
    rows: np.ndarray,
    spec: SchemaSpec,
    nc: int,
    force_flags: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, bool]]:
    d = rows.shape[1]
    k = spec.coeff_len
    c0 = spec.coeff_start
    c1 = c0 + k
    if d < c1:
        raise ValueError(f"Rows have D={d}, cannot read coeff [{c0}:{c1}]")

    boxes = _boxes_from_mode(rows, spec.box_mode)
    coeff = rows[:, c0:c1]

    if spec.conf_mode == "direct":
        conf_raw = rows[:, 4]
        conf, conf_sig = _prob_from_raw(conf_raw, spec.conf_sigmoid if force_flags else None)
        if spec.cls_mode != "id":
            raise ValueError("direct conf mode expects cls_mode=id")
        cls_raw = rows[:, 5]
        cls_id = np.rint(cls_raw).astype(np.int32)
        flags = {"conf_sigmoid": conf_sig, "obj_sigmoid": False, "cls_sigmoid": False}
        return boxes, conf, cls_id, coeff, flags

    if spec.conf_mode == "obj_cls":
        obj_raw = rows[:, 4]
        obj, obj_sig = _prob_from_raw(obj_raw, spec.obj_sigmoid if force_flags else None)
        cls_raw = rows[:, 5 : 5 + nc]
        cls_scores, cls_sig = _prob_from_raw(cls_raw, spec.cls_sigmoid if force_flags else None)
        cls_id = np.argmax(cls_scores, axis=1).astype(np.int32)
        cls_best = cls_scores[np.arange(cls_scores.shape[0]), cls_id]
        conf = obj * cls_best
        flags = {"conf_sigmoid": False, "obj_sigmoid": obj_sig, "cls_sigmoid": cls_sig}
        return boxes, conf, cls_id, coeff, flags

    raise ValueError(f"Unsupported conf mode: {spec.conf_mode}")


def _plausibility(
    boxes: np.ndarray,
    conf: np.ndarray,
    cls_id: np.ndarray,
    nc: int,
    img_w: int,
    img_h: int,
) -> tuple[float, dict[str, float]]:
    finite = np.isfinite(boxes).all(axis=1)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    order = (x2 >= x1) & (y2 >= y1)
    area = (x2 - x1) * (y2 - y1)
    area_ok = area > 1.0
    valid_box = finite & order & area_ok
    valid_ratio = float(np.mean(valid_box)) if len(valid_box) else 0.0

    in_range = (
        (x1 >= -0.2 * img_w)
        & (y1 >= -0.2 * img_h)
        & (x2 <= 1.2 * img_w)
        & (y2 <= 1.2 * img_h)
    )
    in_range_ratio = float(np.mean(in_range)) if len(in_range) else 0.0

    conf_finite = np.isfinite(conf)
    conf_in01 = conf_finite & (conf >= 0.0) & (conf <= 1.0)
    conf_ratio = float(np.mean(conf_in01)) if len(conf_in01) else 0.0

    cls_inrange = (cls_id >= 0) & (cls_id < nc)
    cls_ratio = float(np.mean(cls_inrange)) if len(cls_inrange) else 0.0

    score = 3.0 * valid_ratio + 2.0 * in_range_ratio + 2.0 * conf_ratio + 2.0 * cls_ratio
    evidence = {
        "valid_box_ratio": valid_ratio,
        "in_range_ratio": in_range_ratio,
        "conf_in_01_ratio": conf_ratio,
        "cls_in_range_ratio": cls_ratio,
    }
    return score, evidence


def infer_schema(
    det_rows: np.ndarray,
    proto: np.ndarray | None,
    nc: int,
    img_w: int,
    img_h: int,
) -> tuple[SchemaSpec, list[dict[str, Any]]]:
    n, d = det_rows.shape
    rows = det_rows[: min(n, 128)]
    k = int(proto.shape[0]) if proto is not None else max(0, d - 6)

    candidates: list[SchemaSpec] = []

    # L1/L2: D == 4 + 1 + 1 + K
    if d >= 6 + k and k > 0:
        candidates.append(
            SchemaSpec(
                name="L1_xyxy_conf_clsid",
                box_mode="xyxy",
                cls_mode="id",
                conf_mode="direct",
                coeff_start=6,
                coeff_len=k,
            )
        )
        candidates.append(
            SchemaSpec(
                name="L2_xywh_center_conf_clsid",
                box_mode="xywh_center",
                cls_mode="id",
                conf_mode="direct",
                coeff_start=6,
                coeff_len=k,
            )
        )
        candidates.append(
            SchemaSpec(
                name="L2_xywh_topleft_conf_clsid",
                box_mode="xywh_topleft",
                cls_mode="id",
                conf_mode="direct",
                coeff_start=6,
                coeff_len=k,
            )
        )

    # L3/L4: D == 4 + 1 + nc + K
    if d >= 5 + nc + k and k > 0:
        candidates.append(
            SchemaSpec(
                name="L3_xywh_obj_cls_scores",
                box_mode="xywh_center",
                cls_mode="scores",
                conf_mode="obj_cls",
                coeff_start=5 + nc,
                coeff_len=k,
            )
        )
        candidates.append(
            SchemaSpec(
                name="L4_xyxy_obj_cls_scores",
                box_mode="xyxy",
                cls_mode="scores",
                conf_mode="obj_cls",
                coeff_start=5 + nc,
                coeff_len=k,
            )
        )

    reports: list[dict[str, Any]] = []
    best: SchemaSpec | None = None
    best_score = -1e9
    for cand in candidates:
        try:
            boxes, conf, cls_id, _, flags = _parse_rows_with_spec(rows, cand, nc=nc, force_flags=False)
            score, evidence = _plausibility(boxes, conf, cls_id, nc, img_w, img_h)
            cand.plausibility = score
            cand.evidence = evidence
            cand.conf_sigmoid = bool(flags.get("conf_sigmoid", False))
            cand.obj_sigmoid = bool(flags.get("obj_sigmoid", False))
            cand.cls_sigmoid = bool(flags.get("cls_sigmoid", False))
            rep = cand.to_dict()
            rep["status"] = "ok"
            reports.append(rep)
            if score > best_score:
                best = cand
                best_score = score
        except Exception as exc:  # noqa: BLE001
            reports.append({"name": cand.name, "status": f"failed: {type(exc).__name__}: {exc}"})

    if best is None or best.plausibility < 2.0:
        # Fallback to L1 with explicit warning, as requested.
        fallback_k = k if k > 0 else max(0, d - 6)
        fallback = SchemaSpec(
            name="L1_xyxy_conf_clsid_FALLBACK",
            box_mode="xyxy",
            cls_mode="id",
            conf_mode="direct",
            coeff_start=6,
            coeff_len=fallback_k,
        )
        fallback.plausibility = -1.0
        fallback.evidence = {
            "warning": 1.0,
            "rows_preview_0_2": 1.0,
        }
        print("=" * 88)
        print("[WARN] Could not infer schema confidently. Falling back to L1_xyxy_conf_clsid.")
        print("[WARN] Raw detection rows preview (first 3 rows, first 12 values):")
        for i in range(min(3, rows.shape[0])):
            print(f"  row[{i}] = {rows[i, :12].tolist()}")
        print("=" * 88)
        return fallback, reports

    return best, reports


def reconstruct_mask(
    coeff: np.ndarray,
    proto: np.ndarray,
    img_w: int,
    img_h: int,
    bbox_xyxy: list[float],
    mask_thr: float,
) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(coeff, dtype=np.float32)
    p = np.asarray(proto, dtype=np.float32)
    k = p.shape[0]
    if c.shape[0] != k:
        raise ValueError(f"Mask coeff/proto channel mismatch: coeff={c.shape[0]}, proto={k}")

    m_small = safe_sigmoid(np.tensordot(c, p, axes=(0, 0)))
    m_full = cv2.resize(m_small, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1 = max(0, min(img_w - 1, x1))
    x2 = max(0, min(img_w - 1, x2))
    y1 = max(0, min(img_h - 1, y1))
    y2 = max(0, min(img_h - 1, y2))
    crop = np.zeros_like(m_full, dtype=np.float32)
    if x2 > x1 and y2 > y1:
        crop[y1:y2, x1:x2] = m_full[y1:y2, x1:x2]
    m_bin = crop >= float(mask_thr)
    return crop, m_bin


def decode_detections(
    det_rows: np.ndarray,
    proto: np.ndarray | None,
    schema: SchemaSpec,
    class_names: list[str],
    conf_thr: float,
    mask_thr: float,
    img_w: int,
    img_h: int,
    min_box_area: float = 4.0,
) -> list[dict[str, Any]]:
    nc = len(class_names)
    boxes, conf, cls_id, coeff, _ = _parse_rows_with_spec(det_rows, schema, nc=nc, force_flags=True)

    results: list[dict[str, Any]] = []
    for i in range(det_rows.shape[0]):
        c = float(conf[i])
        if not np.isfinite(c) or c < conf_thr:
            continue

        cid = int(cls_id[i])
        if cid < 0 or cid >= nc:
            continue

        x1, y1, x2, y2 = [float(v) for v in boxes[i]]
        if not np.isfinite([x1, y1, x2, y2]).all():
            continue
        x1 = max(0.0, min(float(img_w - 1), x1))
        x2 = max(0.0, min(float(img_w - 1), x2))
        y1 = max(0.0, min(float(img_h - 1), y1))
        y2 = max(0.0, min(float(img_h - 1), y2))
        if x2 <= x1 or y2 <= y1:
            continue

        bbox_area = float((x2 - x1) * (y2 - y1))
        if bbox_area < min_box_area:
            continue

        soft_mask = None
        mask_bin = np.zeros((img_h, img_w), dtype=bool)
        if proto is not None and coeff.shape[1] == proto.shape[0]:
            try:
                soft_mask, mask_bin = reconstruct_mask(
                    coeff=coeff[i],
                    proto=proto,
                    img_w=img_w,
                    img_h=img_h,
                    bbox_xyxy=[x1, y1, x2, y2],
                    mask_thr=mask_thr,
                )
            except Exception:
                soft_mask = None
                mask_bin = np.zeros((img_h, img_w), dtype=bool)

        mask_area = int(mask_bin.sum())
        results.append(
            {
                "class_id": cid,
                "class_name": class_names[cid],
                "conf": c,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_area": bbox_area,
                "mask_area": mask_area,
                "mask_soft": soft_mask,
                "mask_bin": mask_bin,
            }
        )
    return results


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def nms_by_class(dets: list[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    if iou_thr <= 0:
        return dets
    grouped: dict[int, list[dict[str, Any]]] = {}
    for d in dets:
        grouped.setdefault(int(d["class_id"]), []).append(d)

    kept_all: list[dict[str, Any]] = []
    for cid, group in grouped.items():
        order = sorted(range(len(group)), key=lambda i: group[i]["conf"], reverse=True)
        keep_idx: list[int] = []
        while order:
            i = order.pop(0)
            keep_idx.append(i)
            rem: list[int] = []
            for j in order:
                iou = _iou_xyxy(group[i]["bbox_xyxy"], group[j]["bbox_xyxy"])
                if iou <= iou_thr:
                    rem.append(j)
            order = rem
        for i in keep_idx:
            kept_all.append(group[i])

    kept_all.sort(key=lambda d: d["conf"], reverse=True)
    return kept_all
