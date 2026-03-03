#!/usr/bin/env python3
"""YOLO polygon parsing/writing helpers for interactive labeling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


CLASS_NAMES = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "wall_or_solid_obstacle",
}


def parse_label_lines(label_path: str | Path) -> list[dict[str, object]]:
    p = Path(label_path)
    if not p.exists():
        return []
    out: list[dict[str, object]] = []
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) < 7:
            continue
        try:
            cid = int(float(toks[0]))
            coords = np.asarray([float(x) for x in toks[1:]], dtype=np.float32)
        except Exception:  # noqa: BLE001
            continue
        if cid not in CLASS_NAMES or coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        if len(pts) < 3:
            continue
        out.append({"line_index": idx, "class_id": cid, "points_norm": pts, "raw": raw})
    return out


def read_raw_lines(label_path: str | Path) -> list[str]:
    p = Path(label_path)
    if not p.exists():
        return []
    return p.read_text(encoding="utf-8", errors="ignore").splitlines()


def write_raw_lines(label_path: str | Path, lines: list[str]) -> None:
    p = Path(label_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [ln.strip() for ln in lines if ln.strip()]
    p.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")


def remove_line_by_index(label_path: str | Path, line_index: int) -> bool:
    lines = read_raw_lines(label_path)
    if line_index < 0 or line_index >= len(lines):
        return False
    del lines[line_index]
    write_raw_lines(label_path, lines)
    return True


def remove_last_line(label_path: str | Path) -> bool:
    lines = read_raw_lines(label_path)
    if not lines:
        return False
    lines = [ln for ln in lines if ln.strip()]
    if not lines:
        return False
    lines = lines[:-1]
    write_raw_lines(label_path, lines)
    return True


def rasterize_instances(instances: list[dict[str, object]], height: int, width: int) -> dict[int, np.ndarray]:
    masks = {cid: np.zeros((height, width), dtype=np.uint8) for cid in CLASS_NAMES}
    for inst in instances:
        cid = int(inst["class_id"])
        pts_norm = np.asarray(inst["points_norm"], dtype=np.float32)
        pts = np.stack([pts_norm[:, 0] * width, pts_norm[:, 1] * height], axis=1)
        pts = np.clip(pts, [0, 0], [max(0, width - 1), max(0, height - 1)]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(masks[cid], [pts], 1)
    return masks


def mask_to_polygons(
    mask: np.ndarray,
    class_id: int,
    width: int,
    height: int,
    min_area: int = 300,
    epsilon_ratio: float = 0.002,
) -> list[str]:
    out: list[str] = []
    if mask is None:
        return out
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if m.max() == 0:
        return out

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(c))
        if area < float(min_area):
            continue
        peri = float(cv2.arcLength(c, True))
        eps = max(1e-6, float(epsilon_ratio) * peri)
        ap = cv2.approxPolyDP(c, eps, True)
        if ap is None or len(ap) < 3:
            continue
        pts = ap.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / max(1, width), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / max(1, height), 0.0, 1.0)
        flat = " ".join(f"{v:.6f}" for v in pts.reshape(-1))
        out.append(f"{class_id} {flat}")
    return out


def append_mask_as_instance(
    label_path: str | Path,
    mask: np.ndarray,
    class_id: int,
    width: int,
    height: int,
    min_area: int = 300,
    epsilon_ratio: float = 0.002,
) -> int:
    lines = read_raw_lines(label_path)
    add = mask_to_polygons(
        mask=mask,
        class_id=class_id,
        width=width,
        height=height,
        min_area=min_area,
        epsilon_ratio=epsilon_ratio,
    )
    if not add:
        return 0
    lines = [ln for ln in lines if ln.strip()]
    lines.extend(add)
    write_raw_lines(label_path, lines)
    return len(add)


def instance_choices(label_path: str | Path) -> list[str]:
    insts = parse_label_lines(label_path)
    out: list[str] = []
    for i, inst in enumerate(insts):
        cid = int(inst["class_id"])
        line_idx = int(inst["line_index"])
        out.append(f"{i} | line={line_idx} | class={cid} {CLASS_NAMES[cid]}")
    return out


def choice_to_line_index(choice: str) -> int | None:
    if not choice:
        return None
    marker = "line="
    if marker not in choice:
        return None
    tail = choice.split(marker, 1)[1]
    token = tail.split("|", 1)[0].strip()
    try:
        return int(token)
    except ValueError:
        return None
