#!/usr/bin/env python3
"""Compute label statistics and validate class ids for self-data labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-data label stats for YOLO-seg txt files")
    parser.add_argument("--labels_dir", required=True)
    parser.add_argument("--out_md", default="logs/selfdata_label_stats.md")
    parser.add_argument("--out_json", default="logs/selfdata_label_stats.json")
    parser.add_argument("--allowed_ids", default="0,1,2,3")
    parser.add_argument("--title", default="self-data label stats")
    return parser.parse_args()


def parse_line_class_id(line: str) -> int:
    toks = line.strip().split()
    if not toks:
        raise ValueError("empty line")
    return int(float(toks[0]))


def main() -> int:
    args = parse_args()
    labels_dir = Path(args.labels_dir)
    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    allowed = {int(x) for x in args.allowed_ids.split(",") if x.strip() != ""}

    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2

    label_files = sorted(labels_dir.glob("*.txt"))
    class_counts = {i: 0 for i in sorted(allowed)}
    stairs_images = 0
    illegal_entries: list[dict[str, str | int]] = []

    for f in label_files:
        lines = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        has_stairs = False
        for idx, line in enumerate(lines):
            try:
                cid = parse_line_class_id(line)
            except Exception as exc:  # noqa: BLE001
                illegal_entries.append(
                    {"file": str(f), "line": idx + 1, "raw": line, "reason": f"parse_error: {exc}"}
                )
                continue

            if cid not in allowed:
                illegal_entries.append(
                    {"file": str(f), "line": idx + 1, "raw": line, "reason": f"illegal_class_id:{cid}"}
                )
                continue

            class_counts[cid] = class_counts.get(cid, 0) + 1
            if cid == 1:
                has_stairs = True
        if has_stairs:
            stairs_images += 1

    payload = {
        "title": args.title,
        "labels_dir": str(labels_dir),
        "num_label_files": len(label_files),
        "stairs_image_count": int(stairs_images),
        "class_instance_counts": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "illegal_count": len(illegal_entries),
        "illegal_entries_preview": illegal_entries[:20],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# {args.title}",
        "",
        f"- labels_dir: `{labels_dir}`",
        f"- num_label_files: `{len(label_files)}`",
        f"- stairs_image_count(class_id=1): `{stairs_images}`",
        f"- class_instance_counts: `{payload['class_instance_counts']}`",
        f"- illegal_count: `{len(illegal_entries)}`",
        "",
    ]
    if illegal_entries:
        lines.append("## Illegal entries (preview)")
        lines.append("")
        for e in illegal_entries[:20]:
            lines.append(f"- {e}")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[INFO] wrote: {out_md}")
    print(f"[INFO] wrote: {out_json}")
    if illegal_entries:
        print("[ERROR] found illegal class ids or malformed label lines")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
