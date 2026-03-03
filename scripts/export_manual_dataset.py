#!/usr/bin/env python3
"""Export manual SAM3 labels to trainable YOLO dataset with stairs-aware split."""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
FIXED_NAMES = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "wall_or_solid_obstacle",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export manual labels to YOLO dataset format")
    p.add_argument("--images_dir", default="", help="Source images_all directory (auto-detect if empty)")
    p.add_argument("--labels_dir", default="data/self_data/manual_labels/labels_all", help="Manual labels_all directory")
    p.add_argument("--out_root", default="data/self_data/manual_dataset_v1", help="Output dataset root")
    p.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--min_val_stairs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--classes", default="configs/classes.yaml")
    p.add_argument("--val_viz_n", type=int, default=80)
    return p.parse_args()


def detect_images_dir(cli: str) -> tuple[Path, str]:
    if cli:
        p = Path(cli)
        if p.exists() and p.is_dir():
            return p, "cli"

    candidates = [
        Path("data/self_data/dataset_v4_fullpack/images_all"),
        Path("data/self_data/frames/images_all"),
    ]
    for p in candidates:
        if p.exists() and p.is_dir():
            return p, f"default:{p}"

    for p in Path("data/self_data").rglob("images_all"):
        if p.is_dir():
            return p, f"search:{p}"

    raise FileNotFoundError("No images_all directory found")


def load_names(classes_path: Path) -> dict[int, str]:
    if not classes_path.exists():
        return dict(FIXED_NAMES)
    data = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
    raw = data.get("names", {})
    if not isinstance(raw, dict) or not raw:
        return dict(FIXED_NAMES)
    names = {int(k): str(v) for k, v in raw.items()}
    return dict(sorted(names.items()))


def image_files(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def has_stairs(label_path: Path) -> bool:
    if not label_path.exists():
        return False
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        tok = s.split()[0]
        try:
            cid = int(float(tok))
        except ValueError:
            continue
        if cid == 1:
            return True
    return False


def collect_pairs(images_dir: Path, labels_dir: Path) -> tuple[list[tuple[Path, Path]], int]:
    pairs: list[tuple[Path, Path]] = []
    missing = 0
    for img in image_files(images_dir):
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            missing += 1
    return pairs, missing


def place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def ensure_clean_dirs(root: Path) -> None:
    for rel in ["images/train", "images/val", "labels/train", "labels/val", "viz_val"]:
        p = root / rel
        if p.exists():
            if p.is_file() or p.is_symlink():
                p.unlink()
            else:
                shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)


def split_pairs(
    pairs: list[tuple[Path, Path]],
    val_ratio: float,
    min_val_stairs: int,
    seed: int,
) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]], dict[str, int]]:
    rnd = random.Random(seed)
    stairs = [p for p in pairs if has_stairs(p[1])]
    nonstairs = [p for p in pairs if not has_stairs(p[1])]
    rnd.shuffle(stairs)
    rnd.shuffle(nonstairs)

    total = len(pairs)
    if total <= 1:
        return pairs, [], {
            "total": total,
            "stairs_total": len(stairs),
            "val_total": 0,
            "val_stairs": 0,
            "train_total": total,
            "train_stairs": len(stairs),
        }

    val_target = int(round(total * float(val_ratio)))
    val_target = max(1, min(total - 1, val_target))

    stairs_goal = min(len(stairs), max(0, int(min_val_stairs)))
    if val_target < stairs_goal:
        val_target = min(total - 1, stairs_goal)

    val_pairs: list[tuple[Path, Path]] = []
    val_pairs.extend(stairs[:stairs_goal])
    stairs_rest = stairs[stairs_goal:]

    need = val_target - len(val_pairs)
    if need > 0:
        take_nonstairs = min(need, len(nonstairs))
        val_pairs.extend(nonstairs[:take_nonstairs])
        nonstairs = nonstairs[take_nonstairs:]

    need = val_target - len(val_pairs)
    if need > 0:
        take_more_stairs = min(need, len(stairs_rest))
        val_pairs.extend(stairs_rest[:take_more_stairs])
        stairs_rest = stairs_rest[take_more_stairs:]

    val_set = {img.name for img, _ in val_pairs}
    train_pairs = [p for p in pairs if p[0].name not in val_set]

    stats = {
        "total": total,
        "stairs_total": len(stairs),
        "val_total": len(val_pairs),
        "val_stairs": sum(1 for _, lbl in val_pairs if has_stairs(lbl)),
        "train_total": len(train_pairs),
        "train_stairs": sum(1 for _, lbl in train_pairs if has_stairs(lbl)),
    }
    return train_pairs, val_pairs, stats


def write_split(pairs: list[tuple[Path, Path]], split: str, out_root: Path, mode: str) -> None:
    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    for img, lbl in pairs:
        place(img, img_out / img.name, mode)
        place(lbl, lbl_out / lbl.name, mode)


def write_dataset_yaml(out_root: Path, names: dict[int, str]) -> Path:
    payload: dict[str, Any] = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    p = out_root / "dataset.yaml"
    p.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return p


def write_report(
    out_root: Path,
    images_dir: Path,
    labels_dir: Path,
    mode: str,
    missing: int,
    stats: dict[str, int],
    viz_dir: Path,
    viz_n: int,
) -> Path:
    p = out_root / "split_report.md"
    lines = [
        "# Manual Dataset Export Report",
        "",
        "## Inputs",
        f"- images_dir: `{images_dir}`",
        f"- labels_dir: `{labels_dir}`",
        f"- mode: `{mode}`",
        "",
        "## Split Stats",
        f"- total_pairs: `{stats['total']}`",
        f"- missing_labels_ignored: `{missing}`",
        f"- stairs_total: `{stats['stairs_total']}`",
        f"- train_total: `{stats['train_total']}`",
        f"- train_stairs: `{stats['train_stairs']}`",
        f"- val_total: `{stats['val_total']}`",
        f"- val_stairs: `{stats['val_stairs']}`",
        "",
        "## Validation Overlays",
        f"- viz_dir: `{viz_dir}`",
        f"- requested_max: `{viz_n}`",
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_val_viz(out_root: Path, max_n: int) -> tuple[bool, str]:
    images_dir = out_root / "images" / "val"
    labels_dir = out_root / "labels" / "val"
    viz_dir = out_root / "viz_val"
    cmd = [
        sys.executable,
        "scripts/visualize_labels.py",
        "--images_dir",
        str(images_dir),
        "--labels_dir",
        str(labels_dir),
        "--out_dir",
        str(viz_dir),
        "--max_n",
        str(max_n),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, (proc.stdout + "\n" + proc.stderr).strip()
    return True, proc.stdout.strip()


def main() -> int:
    args = parse_args()

    try:
        images_dir, src = detect_images_dir(args.images_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}")
        return 2

    labels_dir = Path(args.labels_dir)
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2

    if not (0.0 <= float(args.val_ratio) <= 1.0):
        print("[ERROR] --val_ratio must be in [0,1]")
        return 2

    out_root = Path(args.out_root)
    ensure_clean_dirs(out_root)

    pairs, missing = collect_pairs(images_dir, labels_dir)
    if not pairs:
        print("[ERROR] No image-label pairs found")
        return 2

    train_pairs, val_pairs, stats = split_pairs(
        pairs=pairs,
        val_ratio=float(args.val_ratio),
        min_val_stairs=int(args.min_val_stairs),
        seed=int(args.seed),
    )

    write_split(train_pairs, "train", out_root, args.mode)
    write_split(val_pairs, "val", out_root, args.mode)

    names = load_names(Path(args.classes))
    dataset_yaml = write_dataset_yaml(out_root, names)

    ok_viz, viz_msg = run_val_viz(out_root, int(args.val_viz_n))
    report = write_report(
        out_root=out_root,
        images_dir=images_dir,
        labels_dir=labels_dir,
        mode=args.mode,
        missing=missing,
        stats=stats,
        viz_dir=out_root / "viz_val",
        viz_n=int(args.val_viz_n),
    )

    print(f"[INFO] images_dir: {images_dir} ({src})")
    print(f"[INFO] labels_dir: {labels_dir}")
    print(f"[INFO] out_root: {out_root}")
    print(f"[INFO] dataset_yaml: {dataset_yaml}")
    print(f"[INFO] total_pairs: {stats['total']} missing_labels_ignored: {missing}")
    print(f"[INFO] train_total: {stats['train_total']} train_stairs: {stats['train_stairs']}")
    print(f"[INFO] val_total: {stats['val_total']} val_stairs: {stats['val_stairs']}")
    print(f"[INFO] split_report: {report}")
    if ok_viz:
        print(f"[INFO] val_viz: {out_root / 'viz_val'}")
    else:
        print(f"[WARN] val visualization failed:\n{viz_msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
