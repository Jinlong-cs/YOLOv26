#!/usr/bin/env python3
"""M0 scaffold for SAM3 multi-prompt auto annotation."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Milestone 0 scaffold. Future milestones will run SAM3 auto-annotation "
            "using configurable multi-prompts."
        )
    )
    parser.add_argument("--frames-dir", default="data/frames", help="Input JPG frames")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config")
    parser.add_argument("--prompts", default="configs/prompts.yaml", help="Prompt config")
    parser.add_argument("--output-dir", default="data/labels", help="Output label path")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def main() -> int:
    args = parse_args()
    classes = load_yaml(Path(args.classes))
    prompts = load_yaml(Path(args.prompts))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    names = classes.get("names", {})
    ordered_names = [names[i] for i in sorted(names)] if names else []
    print("M0 scaffold: SAM3 annotation logic will be implemented later.")
    print(f"Frames dir: {Path(args.frames_dir)}")
    print(f"Output dir: {output_dir}")
    print(f"Classes: {ordered_names}")
    for class_name in ordered_names:
        prompt_count = len(prompts.get(class_name, []))
        print(f"  - {class_name}: {prompt_count} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

