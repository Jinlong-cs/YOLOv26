#!/usr/bin/env python3
"""Create calibration image pack for later RDK X5 PTQ workflows."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bgr_to_nv12 import bgr_to_nv12_bytes, nv12_to_bgr


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def str2bool(v: str) -> bool:
    value = v.strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build calibration pack (toolchain-independent)")
    parser.add_argument("--images_dir", required=True, help="Source image directory")
    parser.add_argument("--n", type=int, default=200, help="Number of sampled images")
    parser.add_argument("--out_dir", default="artifacts/calibration", help="Output calibration root")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed")
    parser.add_argument("--format", default="jpg", choices=["jpg", "png"], help="Saved calibration image format")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("W", "H"), default=[640, 352], help="Resize width/height")
    parser.add_argument(
        "--write_nv12",
        type=str2bool,
        default=False,
        help="Whether to generate NV12 binaries and calib_list_nv12.txt",
    )
    return parser.parse_args()


def collect_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_images = out_dir / "images"
    out_nv12 = out_dir / "nv12"
    list_txt = out_dir / "calib_list.txt"
    list_nv12_txt = out_dir / "calib_list_nv12.txt"
    manifest_csv = out_dir / "calib_manifest.csv"

    w, h = int(args.resize[0]), int(args.resize[1])
    if w <= 0 or h <= 0:
        print(f"[ERROR] Invalid resize dims: {w}x{h}")
        return 2
    if args.write_nv12 and (w % 2 != 0 or h % 2 != 0):
        print("[ERROR] NV12 requires even width and height")
        return 2

    if not images_dir.exists():
        print(f"[ERROR] images_dir not found: {images_dir}")
        return 2

    all_images = collect_images(images_dir)
    if not all_images:
        print(f"[ERROR] No images found in: {images_dir}")
        return 2

    rng = random.Random(args.seed)
    n = len(all_images) if args.n <= 0 else min(args.n, len(all_images))
    selected = list(all_images) if n == len(all_images) else rng.sample(all_images, n)
    selected = sorted(selected)

    out_images.mkdir(parents=True, exist_ok=True)
    if args.write_nv12:
        out_nv12.mkdir(parents=True, exist_ok=True)

    rows = []
    list_lines = []
    list_nv12_lines = []
    first_preview_written = False

    for idx, src_path in enumerate(selected):
        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[WARN] Failed to read: {src_path}")
            continue

        resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        new_name = f"{idx:06d}_{src_path.stem}.{args.format}"
        new_path = out_images / new_name
        ok = cv2.imwrite(str(new_path), resized)
        if not ok:
            print(f"[WARN] Failed to write image: {new_path}")
            continue

        rel_img = Path("images") / new_name
        list_lines.append(rel_img.as_posix())
        rows.append(
            {
                "new_name": new_name,
                "original_path": str(src_path.resolve()),
                "width": w,
                "height": h,
            }
        )

        if args.write_nv12:
            nv12_bytes = bgr_to_nv12_bytes(resized)
            nv12_name = f"{Path(new_name).stem}.nv12"
            nv12_path = out_nv12 / nv12_name
            nv12_path.write_bytes(nv12_bytes)
            list_nv12_lines.append((Path("nv12") / nv12_name).as_posix())

            if not first_preview_written:
                preview = nv12_to_bgr(nv12_bytes, w, h)
                cv2.imwrite(str(out_dir / "nv12_preview.jpg"), preview)
                first_preview_written = True

    out_dir.mkdir(parents=True, exist_ok=True)
    list_txt.write_text("\n".join(list_lines) + ("\n" if list_lines else ""), encoding="utf-8")

    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["new_name", "original_path", "width", "height"])
        writer.writeheader()
        writer.writerows(rows)

    if args.write_nv12:
        list_nv12_txt.write_text(
            "\n".join(list_nv12_lines) + ("\n" if list_nv12_lines else ""),
            encoding="utf-8",
        )

    print(f"[INFO] Source images found: {len(all_images)}")
    print(f"[INFO] Sampled images requested: {n}")
    print(f"[INFO] Calibration images written: {len(list_lines)}")
    print(f"[INFO] Output dir: {out_dir}")
    print(f"[INFO] calib_list: {list_txt}")
    print(f"[INFO] manifest: {manifest_csv}")
    if args.write_nv12:
        print(f"[INFO] nv12 files written: {len(list_nv12_lines)}")
        print(f"[INFO] nv12 list: {list_nv12_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
