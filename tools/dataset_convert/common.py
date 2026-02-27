#!/usr/bin/env python3
"""Common utilities for raw dataset discovery and conversion tooling."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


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

    typical = [
        {"w": wh[0], "h": wh[1], "count": c}
        for wh, c in shape_counter.most_common(5)
    ]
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
        header = old
        if not old:
            header = "# Dataset Discovery Report\n\n"
        new_text = header + section
    path.write_text(new_text, encoding="utf-8")
