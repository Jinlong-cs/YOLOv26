#!/usr/bin/env python3
"""Dataset split scaffold (implemented in M4)."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 scaffold for train/val split and dataset.yaml.")
    parser.add_argument("--images_all", default="data/frames", help="Images directory")
    parser.add_argument("--labels_all", default="data/labels", help="Labels directory")
    parser.add_argument("--out_root", default="data/dataset", help="Output dataset root")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("M0 scaffold: split implementation arrives in M4.")
    print(f"images_all={args.images_all} labels_all={args.labels_all} out_root={args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
