#!/usr/bin/env python3
"""M0 scaffold for extracting RGB JPG frames from ROS2 bags."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Milestone 0 scaffold. Future milestones will implement ROS2 bag "
            "frame decoding and JPG export."
        )
    )
    parser.add_argument("--bag", required=True, help="Path to ROS2 bag directory")
    parser.add_argument("--topic", required=True, help="Image topic to extract")
    parser.add_argument(
        "--output-dir", default="data/frames", help="Where extracted JPG frames go"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bag_path = Path(args.bag)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("M0 scaffold: extraction logic is a placeholder for later milestones.")
    print(f"Bag path: {bag_path}")
    print(f"Topic: {args.topic}")
    print(f"Output dir: {output_dir}")
    print("Contract: save RGB JPG frames at native 640x352 without resizing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

