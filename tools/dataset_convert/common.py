#!/usr/bin/env python3
"""Common utilities for dataset discovery and conversion scripts."""

from __future__ import annotations

import csv
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    val = str(v).strip().lower()
    if val in {"1", "true", "t", "yes", "y"}:
        return True
    if val in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value: {v}")


def list_files(directory: Path, exts: set[str], recursive: bool = False) -> list[Path]:
    if not directory.exists():
        return []
    iterator: Iterable[Path]
    if recursive:
        iterator = directory.rglob("*")
    else:
        iterator = directory.glob("*")
    return sorted([p for p in iterator if p.is_file() and p.suffix.lower() in exts])


def sample_paths(paths: list[Path], n: int = 5, seed: int = 0) -> list[Path]:
    if len(paths) <= n:
        return paths
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(paths)), n))
    return [paths[i] for i in idxs]


def probe_image_size_stats(paths: list[Path], max_samples: int = 500) -> dict[str, object]:
    if not paths:
        return {
            "sampled": 0,
            "min_w": None,
            "max_w": None,
            "min_h": None,
            "max_h": None,
            "typical": [],
        }

    selected = paths[:max_samples]
    widths: list[int] = []
    heights: list[int] = []
    shape_counter: Counter[tuple[int, int]] = Counter()

    for p in selected:
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        h, w = im.shape[:2]
        widths.append(w)
        heights.append(h)
        shape_counter[(w, h)] += 1

    if not widths:
        return {
            "sampled": 0,
            "min_w": None,
            "max_w": None,
            "min_h": None,
            "max_h": None,
            "typical": [],
        }

    typical = [{"w": wh[0], "h": wh[1], "count": c} for wh, c in shape_counter.most_common(5)]
    return {
        "sampled": len(widths),
        "min_w": min(widths),
        "max_w": max(widths),
        "min_h": min(heights),
        "max_h": max(heights),
        "typical": typical,
    }


def detect_ade20k_root(search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        candidates = list(root.rglob("ADE20K"))
        for c in sorted(candidates):
            if (c / "images" / "training").exists() and (c / "annotations" / "training").exists():
                return c
    return None


def detect_kitti_semantic_root(search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        candidates = [
            p
            for p in root.rglob("*")
            if p.is_dir() and "kitti" in p.name.lower() and "semantic" in p.name.lower()
        ]
        for c in sorted(candidates):
            if (c / "data_semantics" / "training" / "image_2").exists():
                return c
    return None


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_markdown_section(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    old = ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
    marker_start = f"<!-- {title}:START -->"
    marker_end = f"<!-- {title}:END -->"
    section = "\n".join([marker_start, f"## {title}"] + lines + [marker_end, ""])
    if marker_start in old and marker_end in old:
        prefix = old.split(marker_start)[0]
        suffix = old.split(marker_end)[1]
        new_text = prefix + section + suffix.lstrip("\n")
    else:
        if old and not old.endswith("\n"):
            old += "\n"
        header = old if old else "# Dataset Discovery Report\n\n"
        new_text = header + section
    path.write_text(new_text, encoding="utf-8")


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML mapping expected in {path}")
    return data


def load_target_names(cfg: dict[str, Any]) -> dict[int, str]:
    raw = cfg.get("target_names", cfg.get("names", {}))
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Missing target_names/names in mapping config")
    names = {int(k): str(v) for k, v in raw.items()}
    ordered = dict(sorted(names.items()))
    expected = {0: "drivable_area", 1: "stairs", 2: "guardrail", 3: "other_obstacle"}
    if ordered != expected:
        raise ValueError(f"Target class contract mismatch. Expected {expected}, got {ordered}")
    return ordered


def parse_objectinfo150(path: Path) -> dict[int, str]:
    rows: dict[int, str] = {}
    if not path.exists():
        return rows
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for line in lines[1:]:
        cols = line.strip().split("\t")
        if len(cols) < 5:
            continue
        try:
            idx = int(cols[0])
        except ValueError:
            continue
        rows[idx] = cols[4].strip()
    return rows


def parse_kitti_labels_py(path: Path) -> dict[int, str]:
    rows: dict[int, str] = {}
    if not path.exists():
        return rows
    pattern = re.compile(r"Label\(\s*'([^']+)'\s*,\s*(-?\d+)\s*,")
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pattern.search(line)
        if not m:
            continue
        rows[int(m.group(2))] = m.group(1).strip()
    return rows


def write_class_csv(path: Path, rows: dict[int, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "name"])
        for rid in sorted(rows):
            writer.writerow([rid, rows[rid]])


def _normalize_keywords(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip().lower() for x in v if str(x).strip()]
    if v is None:
        return []
    s = str(v).strip().lower()
    return [s] if s else []


def build_raw_to_target_mapping(
    map_cfg: dict[str, Any],
    raw_id_to_name: dict[int, str] | None = None,
) -> tuple[dict[int, int], int, set[int]]:
    target_names = load_target_names(map_cfg)
    name_to_target = {v: k for k, v in target_names.items()}

    rules = map_cfg.get("mapping_rules", {}) if isinstance(map_cfg.get("mapping_rules", {}), dict) else {}
    by_raw = rules.get("by_raw_id", {}) if isinstance(rules.get("by_raw_id", {}), dict) else {}
    by_name = rules.get("by_name_contains", {}) if isinstance(rules.get("by_name_contains", {}), dict) else {}

    default_class_name = str(rules.get("default_class", "other_obstacle"))
    if default_class_name not in name_to_target:
        raise ValueError(f"default_class '{default_class_name}' not in target_names")
    default_target = name_to_target[default_class_name]

    ignore_raw_ids = {int(x) for x in rules.get("ignore_raw_ids", [])}

    mapping: dict[int, int] = {}

    for target_name, raw_ids in by_raw.items():
        if target_name not in name_to_target:
            continue
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]
        target_id = name_to_target[target_name]
        for rid in raw_ids:
            try:
                mapping[int(rid)] = target_id
            except (TypeError, ValueError):
                continue

    if raw_id_to_name:
        normalized = {
            target_name: _normalize_keywords(keywords)
            for target_name, keywords in by_name.items()
            if target_name in name_to_target
        }
        for rid, raw_name in raw_id_to_name.items():
            if rid in mapping or rid in ignore_raw_ids:
                continue
            raw_l = raw_name.lower()
            for target_name, kws in normalized.items():
                if kws and any(kw in raw_l for kw in kws):
                    mapping[rid] = name_to_target[target_name]
                    break

    return mapping, default_target, ignore_raw_ids


def remap_mask(
    raw_mask: np.ndarray,
    mapping: dict[int, int],
    default_target: int,
    ignore_raw_ids: set[int],
) -> np.ndarray:
    remapped = np.full(raw_mask.shape, int(default_target), dtype=np.uint8)
    for rid, tid in mapping.items():
        remapped[raw_mask == int(rid)] = np.uint8(tid)
    if ignore_raw_ids:
        for rid in ignore_raw_ids:
            remapped[raw_mask == int(rid)] = np.uint8(255)  # ignore
    return remapped


def resolve_priority_masks(
    class_masks: dict[int, np.ndarray],
    priority: list[int],
    class_ids: list[int],
) -> dict[int, np.ndarray]:
    if not class_masks:
        return {}
    first = next(iter(class_masks.values()))
    canvas = np.full(first.shape, -1, dtype=np.int16)

    ordered = list(priority)
    for cid in class_ids:
        if cid not in ordered:
            ordered.append(cid)

    for cid in ordered:
        mask = class_masks.get(cid)
        if mask is None:
            continue
        take = mask & (canvas == -1)
        canvas[take] = cid

    return {cid: (canvas == cid) for cid in class_ids}


def mask_to_yolo_lines(
    mask: np.ndarray,
    class_id: int,
    width: int,
    height: int,
    min_area: int = 300,
    epsilon_ratio: float = 0.002,
) -> list[tuple[float, str]]:
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.uint8) * 255)
    else:
        mask_u8 = mask
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out: list[tuple[float, str]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < float(min_area):
            continue
        peri = float(cv2.arcLength(contour, True))
        eps = max(1e-6, float(epsilon_ratio) * peri)
        approx = cv2.approxPolyDP(contour, eps, True)
        if approx is None or len(approx) < 3:
            continue
        pts = approx[:, 0, :].astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / float(width), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / float(height), 0.0, 1.0)
        if pts.shape[0] < 3:
            continue
        coords = " ".join(f"{v:.6f}" for v in pts.reshape(-1).tolist())
        out.append((area, f"{class_id} {coords}"))

    out.sort(key=lambda x: (-x[0], x[1]))
    return out


def ensure_clean_dir(path: Path, exts: set[str] | None = None) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if exts is None:
        return
    for p in path.iterdir():
        if p.is_file() and p.suffix.lower() in exts:
            p.unlink()


def copy_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_label_file(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if text:
        text += "\n"
    path.write_text(text, encoding="utf-8")
