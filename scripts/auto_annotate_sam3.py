#!/usr/bin/env python3
"""SAM3 auto-label scaffold (implemented in M3)."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 scaffold for SAM3 multi-prompt auto-labeling.")
    parser.add_argument("--images", default="data/frames", help="Input image directory")
    parser.add_argument("--labels", default="data/labels", help="Output labels directory")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Classes config")
    parser.add_argument("--prompts", default="configs/prompts.yaml", help="Prompts config")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("M0 scaffold: SAM3 implementation arrives in M3.")
    print(
        f"images={args.images} labels={args.labels} classes={args.classes} prompts={args.prompts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
