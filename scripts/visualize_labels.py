#!/usr/bin/env python3
"""Visualization scaffold (implemented in M5)."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 scaffold for YOLO label visualization.")
    parser.add_argument("--images_dir", default="data/frames", help="Images directory")
    parser.add_argument("--labels_dir", default="data/labels", help="Labels directory")
    parser.add_argument("--out_dir", default="data/viz", help="Output visualization directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("M0 scaffold: visualization implementation arrives in M5.")
    print(f"images_dir={args.images_dir} labels_dir={args.labels_dir} out_dir={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
