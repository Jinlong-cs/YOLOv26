#!/usr/bin/env python3
"""ROS2 bag extraction scaffold (implemented in M2)."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 scaffold for ROS2 bag frame extraction.")
    parser.add_argument("--bag", help="Path to ROS2 bag")
    parser.add_argument("--topic", help="Image topic")
    parser.add_argument("--out_dir", default="data/frames", help="Output frames directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("M0 scaffold: extraction implementation arrives in M2.")
    print(f"bag={args.bag} topic={args.topic} out_dir={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
