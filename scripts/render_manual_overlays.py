#!/usr/bin/env python3
"""Render overlays for manual labels using existing visualize_labels.py."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render overlays for manual labels")
    p.add_argument("--images_dir", default="", help="Source images_all directory")
    p.add_argument("--labels_dir", default="data/self_data/manual_labels/labels_all", help="Manual labels_all directory")
    p.add_argument("--out_dir", default="data/self_data/manual_labels/overlays_all", help="Output overlays directory")
    p.add_argument("--classes", default="configs/classes.yaml")
    p.add_argument("--max_n", type=int, default=0)
    return p.parse_args()


def detect_images_dir(cli: str) -> Path:
    if cli:
        p = Path(cli)
        if p.exists() and p.is_dir():
            return p

    candidates = [
        Path("data/self_data/dataset_v4_fullpack/images_all"),
        Path("data/self_data/frames/images_all"),
    ]
    for p in candidates:
        if p.exists() and p.is_dir():
            return p

    for p in Path("data/self_data").rglob("images_all"):
        if p.is_dir():
            return p

    raise FileNotFoundError("No images_all directory found")


def main() -> int:
    args = parse_args()
    try:
        images_dir = detect_images_dir(args.images_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}")
        return 2

    labels_dir = Path(args.labels_dir)
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "scripts/visualize_labels.py",
        "--classes",
        str(args.classes),
        "--images_dir",
        str(images_dir),
        "--labels_dir",
        str(labels_dir),
        "--out_dir",
        str(out_dir),
        "--max_n",
        str(args.max_n),
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print("[ERROR] overlay render failed")
        return proc.returncode

    print(f"[INFO] images_dir: {images_dir}")
    print(f"[INFO] labels_dir: {labels_dir}")
    print(f"[INFO] out_dir: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
