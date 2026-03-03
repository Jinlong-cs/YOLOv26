#!/usr/bin/env python3
"""I/O helpers for interactive SAM3 labeling."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import re


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _natural_key(text: str) -> list[object]:
    # Natural ordering keeps 00000010 after 00000009 and handles mixed names.
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def detect_images_dir(cli_images_dir: str = "") -> tuple[Path, str]:
    if cli_images_dir:
        p = Path(cli_images_dir)
        if p.exists() and p.is_dir():
            return p, "cli"

    preferred = [
        Path("data/self_data/frames/images_all"),
        Path("data/self_data/dataset_v4_fullpack/images_all"),
    ]
    for p in preferred:
        if p.exists() and p.is_dir() and any(x.is_file() and x.suffix.lower() in IMAGE_EXTS for x in p.iterdir()):
            return p, f"default:{p}"

    root = Path("data/self_data")
    best: tuple[int, Path, str] | None = None
    if root.exists():
        for d in root.rglob("images_all"):
            if not d.is_dir():
                continue
            n = sum(1 for x in d.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
            if n <= 0:
                continue
            score = n
            if "fullpack" in str(d).lower():
                score += 1000
            if best is None or score > best[0]:
                best = (score, d, f"search:{d}")

    if best is not None:
        return best[1], best[2]
    raise FileNotFoundError("No valid images_all directory found")


def ensure_labels_dir(labels_dir: str | Path) -> Path:
    p = Path(labels_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_images(images_dir: str | Path) -> list[Path]:
    d = Path(images_dir)
    if not d.exists():
        return []
    imgs = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(imgs, key=lambda p: _natural_key(p.name))


def load_queue_items(images_dir: str | Path, queue_file: str | Path | None = None) -> tuple[list[str], str]:
    imgs = list_images(images_dir)
    if not imgs:
        return [], "no images"

    filenames = [p.name for p in imgs]
    by_name = {p.name: p.name for p in imgs}
    by_stem = {p.stem: p.name for p in imgs}

    if queue_file is None or str(queue_file).strip() == "":
        return filenames, "all_images"

    q = Path(queue_file)
    if not q.exists():
        return filenames, f"queue_missing_fallback_all:{q}"

    picked: list[str] = []
    seen: set[str] = set()
    for raw in q.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        tok = line.split()[0]
        tok_name = Path(tok).name
        key = by_name.get(tok_name)
        if key is None:
            key = by_stem.get(Path(tok_name).stem)
        if key is None:
            key = by_stem.get(tok)
        if key is None:
            continue
        if key in seen:
            continue
        seen.add(key)
        picked.append(key)

    if not picked:
        return filenames, f"queue_empty_fallback_all:{q}"
    return picked, f"queue:{q}"


def done_csv_path(labels_dir: str | Path) -> Path:
    return Path(labels_dir).parent / "done.csv"


def update_done_csv(labels_dir: str | Path, filename: str, status: str, note: str = "") -> Path:
    path = done_csv_path(labels_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: dict[str, dict[str, str]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            for row in rd:
                fn = (row.get("filename", "") or "").strip()
                if fn:
                    rows[fn] = row

    rows[filename] = {
        "filename": filename,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "note": note,
    }

    with path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["filename", "status", "timestamp", "note"])
        wr.writeheader()
        for fn in sorted(rows.keys()):
            wr.writerow(rows[fn])
    return path
