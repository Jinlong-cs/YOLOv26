#!/usr/bin/env python3
"""Dummy self-test dataset scaffold (implemented in M1)."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M0 scaffold for self-test dataset generation.")
    parser.add_argument("--out_root", default="data/self_test", help="Self-test output root")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print("M0 scaffold: dummy dataset generator implementation arrives in M1.")
    print(f"out_root={args.out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
