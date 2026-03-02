#!/usr/bin/env python3
"""Build unified_4class_v4 from SELF(v4) + KITTI with stairs-aware split.

Design constraints:
- SELF source uses labels_v4 (0/1/2 sparse + wall class-3 appended).
- KITTI source is auto-discovered under data/datasets_ultra/*kitti*/images_all+labels_all.
- ADE20K is explicitly excluded and logged.
- Validation split guarantees stairs-rich SELF samples (>=50 when available).
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path
from typing import Any

import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
EXPECTED_NAMES = {
    0: "drivable_area",
    1: "stairs",
    2: "guardrail",
    3: "wall_or_solid_obstacle",
}


def str2bool(v: str) -> bool:
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build unified_4class_v4 from SELF(v4) + KITTI only")
    p.add_argument("--self_images_all", default="", help="Override SELF images_all path")
    p.add_argument("--self_labels_all", default="", help="Override SELF labels path (expected labels_v4)")
    p.add_argument("--kitti_images_all", default="", help="Override KITTI images_all path")
    p.add_argument("--kitti_labels_all", default="", help="Override KITTI labels_all path")
    p.add_argument("--classes", default="configs/classes.yaml")
    p.add_argument("--out_root", default="data/datasets_ultra/unified_4class_v4")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--min_val_stairs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--copy", type=str2bool, default=True)
    return p.parse_args()


def count_images(images_dir: Path) -> int:
    if not images_dir.exists():
        return 0
    return sum(1 for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def collect_pairs(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    if not images_dir.exists() or not labels_dir.exists():
        return []
    out: list[tuple[Path, Path]] = []
    for img in sorted(images_dir.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl = labels_dir / f"{img.stem}.txt"
        if lbl.exists():
            out.append((img, lbl))
    return out


def parse_class_ids(label_path: Path) -> list[int]:
    ids: list[int] = []
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        try:
            cid = int(float(toks[0]))
        except Exception:  # noqa: BLE001
            continue
        ids.append(cid)
    return ids


def has_stairs(label_path: Path) -> bool:
    return any(cid == 1 for cid in parse_class_ids(label_path))


def validate_label_ids(label_path: Path) -> None:
    for cid in parse_class_ids(label_path):
        if cid < 0 or cid > 3:
            raise ValueError(f"Invalid class id {cid} in {label_path}")


def load_names(classes_path: Path) -> dict[int, str]:
    data = yaml.safe_load(classes_path.read_text(encoding="utf-8")) or {}
    raw = data.get("names", {})
    names = {int(k): str(v) for k, v in raw.items()}
    names = dict(sorted(names.items()))
    for cid, cname in EXPECTED_NAMES.items():
        if names.get(cid) != cname:
            raise ValueError(f"Class schema mismatch at id={cid}: expected {cname}, got {names.get(cid)}")
    return names


def discover_self_source(args: argparse.Namespace) -> tuple[Path, Path, str]:
    if args.self_images_all and args.self_labels_all:
        img = Path(args.self_images_all)
        lbl = Path(args.self_labels_all)
        if collect_pairs(img, lbl):
            return img, lbl, "manual override"

    candidates: list[tuple[Path, Path, str]] = [
        (
            Path("data/self_data/frames/images_all"),
            Path("data/self_data/frames/labels_v4"),
            "A:data/self_data/frames/{images_all,labels_v4}",
        ),
        (
            Path("data/self_data/frames/images_all"),
            Path("data/self_data/frames/labels_all"),
            "B:data/self_data/frames/{images_all,labels_all}",
        ),
    ]

    best: tuple[int, Path, Path, str] | None = None
    for img, lbl, note in candidates:
        pairs = collect_pairs(img, lbl)
        if not pairs:
            continue
        score = len(pairs)
        if lbl.name == "labels_v4":
            score += 10_000
        if best is None or score > best[0]:
            best = (score, img, lbl, note)

    if best is None:
        raise FileNotFoundError("SELF source not found (need images_all + labels_v4)")
    return best[1], best[2], best[3]


def discover_kitti_source(args: argparse.Namespace) -> tuple[Path, Path, str]:
    if args.kitti_images_all and args.kitti_labels_all:
        img = Path(args.kitti_images_all)
        lbl = Path(args.kitti_labels_all)
        if collect_pairs(img, lbl):
            return img, lbl, "manual override"

    root = Path("data/datasets_ultra")
    if not root.exists():
        raise FileNotFoundError("data/datasets_ultra not found for KITTI search")

    best: tuple[int, Path, Path, str] | None = None
    for d in sorted(root.iterdir()):
        if not d.is_dir() or "kitti" not in d.name.lower():
            continue
        img = d / "images_all"
        lbl = d / "labels_all"
        pairs = collect_pairs(img, lbl)
        if not pairs:
            continue
        score = len(pairs)
        if d.name.lower().startswith("kitti"):
            score += 100
        note = f"search:{d}"
        if best is None or score > best[0]:
            best = (score, img, lbl, note)

    if best is None:
        raise FileNotFoundError("KITTI source not found under data/datasets_ultra/*kitti*")
    return best[1], best[2], best[3]


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def normalize_stem(stem: str, source: str) -> str:
    if source == "self" and stem.startswith("self_"):
        return stem[5:]
    if source == "kitti" and stem.startswith("kitti_"):
        return stem[6:]
    return stem


def unique_name(source: str, stem: str, suffix: str, used: set[str]) -> str:
    prefix = "self_" if source == "self" else "kitti_"
    base = f"{prefix}{normalize_stem(stem, source)}"
    name = f"{base}{suffix.lower()}"
    idx = 1
    while name in used:
        name = f"{base}_{idx}{suffix.lower()}"
        idx += 1
    used.add(name)
    return name


def copy_merged(
    out_images: Path,
    out_labels: Path,
    manifest_csv: Path,
    self_pairs: list[tuple[Path, Path]],
    kitti_pairs: list[tuple[Path, Path]],
) -> tuple[int, int, int, int]:
    used_names: set[str] = set()
    cls_counts = {"0": 0, "1": 0, "2": 0, "3": 0}
    self_stairs = 0
    kitti_stairs = 0

    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["new_name", "source", "image_path", "label_path"])

        for source, pairs in (("self", self_pairs), ("kitti", kitti_pairs)):
            for img, lbl in pairs:
                validate_label_ids(lbl)
                new_img_name = unique_name(source, img.stem, img.suffix, used_names)
                new_lbl_name = f"{Path(new_img_name).stem}.txt"
                shutil.copy2(img, out_images / new_img_name)
                shutil.copy2(lbl, out_labels / new_lbl_name)
                wr.writerow([new_img_name, source, str(img), str(lbl)])

                if has_stairs(lbl):
                    if source == "self":
                        self_stairs += 1
                    else:
                        kitti_stairs += 1

                for cid in parse_class_ids(lbl):
                    if 0 <= cid <= 3:
                        cls_counts[str(cid)] += 1

    return len(self_pairs), len(kitti_pairs), self_stairs, kitti_stairs


def load_manifest_source_map(manifest_csv: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            out[row["new_name"]] = row["source"]
    return out


def split_train_val(
    images_all: Path,
    labels_all: Path,
    manifest_csv: Path,
    out_root: Path,
    names: dict[int, str],
    val_ratio: float,
    min_val_stairs: int,
    seed: int,
    copy_files: bool,
) -> dict[str, int]:
    pairs = collect_pairs(images_all, labels_all)
    if len(pairs) < 2:
        raise RuntimeError("Need at least 2 pairs for split")

    source_map = load_manifest_source_map(manifest_csv)
    self_pairs = [p for p in pairs if source_map.get(p[0].name, "") == "self"]
    kitti_pairs = [p for p in pairs if source_map.get(p[0].name, "") == "kitti"]

    rnd = random.Random(seed)
    rnd.shuffle(self_pairs)
    rnd.shuffle(kitti_pairs)

    self_stairs = [p for p in self_pairs if has_stairs(p[1])]
    self_nonstairs = [p for p in self_pairs if not has_stairs(p[1])]
    rnd.shuffle(self_stairs)
    rnd.shuffle(self_nonstairs)

    total = len(pairs)
    val_target = max(1, min(total - 1, int(round(total * val_ratio))))

    stairs_goal = min(len(self_stairs), int(min_val_stairs))
    if val_target < stairs_goal:
        val_target = min(total - 1, stairs_goal)

    val_pairs: list[tuple[Path, Path]] = []
    val_pairs.extend(self_stairs[:stairs_goal])

    remain_self_stairs = self_stairs[stairs_goal:]
    need = max(0, val_target - len(val_pairs))

    take_nonstairs = min(need, len(self_nonstairs))
    val_pairs.extend(self_nonstairs[:take_nonstairs])
    need = max(0, val_target - len(val_pairs))

    take_more_stairs = min(need, len(remain_self_stairs))
    val_pairs.extend(remain_self_stairs[:take_more_stairs])
    need = max(0, val_target - len(val_pairs))

    if need > 0:
        val_pairs.extend(kitti_pairs[:need])

    val_set = {(p[0].name, p[1].name) for p in val_pairs}
    train_pairs = [p for p in pairs if (p[0].name, p[1].name) not in val_set]

    if not train_pairs and len(val_pairs) > 1:
        train_pairs.append(val_pairs.pop())
    if not val_pairs and len(train_pairs) > 1:
        val_pairs.append(train_pairs.pop())

    for rel in ("images/train", "images/val", "labels/train", "labels/val"):
        d = out_root / rel
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    for split, selected in (("train", train_pairs), ("val", val_pairs)):
        out_img = out_root / "images" / split
        out_lbl = out_root / "labels" / split
        for img, lbl in selected:
            place_file(img, out_img / img.name, copy_files)
            place_file(lbl, out_lbl / lbl.name, copy_files)

    dataset_yaml = out_root / "dataset.yaml"
    payload: dict[str, Any] = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }
    dataset_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    val_stairs = sum(1 for _, lbl in val_pairs if has_stairs(lbl))
    val_stairs_self = sum(1 for img, lbl in val_pairs if source_map.get(img.name, "") == "self" and has_stairs(lbl))
    train_stairs_self = sum(1 for img, lbl in train_pairs if source_map.get(img.name, "") == "self" and has_stairs(lbl))

    split_report = out_root / "split_report.md"
    lines = [
        "# unified_4class_v4 split report",
        "",
        "- ADE excluded: `True`",
        f"- total_images: `{total}`",
        f"- train_images: `{len(train_pairs)}`",
        f"- val_images: `{len(val_pairs)}`",
        f"- val_ratio: `{val_ratio}`",
        f"- min_val_stairs_target: `{min_val_stairs}`",
        f"- val_stairs_images_total: `{val_stairs}`",
        f"- val_stairs_images_self: `{val_stairs_self}`",
        f"- train_stairs_images_self: `{train_stairs_self}`",
    ]
    split_report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "total": total,
        "train": len(train_pairs),
        "val": len(val_pairs),
        "val_stairs_total": val_stairs,
        "val_stairs_self": val_stairs_self,
        "train_stairs_self": train_stairs_self,
    }


def main() -> int:
    args = parse_args()

    if not (0.0 < float(args.val_ratio) < 1.0):
        print("[ERROR] val_ratio must be in (0,1)")
        return 2

    classes_path = Path(args.classes)
    if not classes_path.exists():
        print(f"[ERROR] classes yaml not found: {classes_path}")
        return 2
    names = load_names(classes_path)

    try:
        self_img, self_lbl, self_note = discover_self_source(args)
        kitti_img, kitti_lbl, kitti_note = discover_kitti_source(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] source discovery failed: {exc}")
        return 2

    self_pairs = collect_pairs(self_img, self_lbl)
    kitti_pairs = collect_pairs(kitti_img, kitti_lbl)
    if not self_pairs:
        print(f"[ERROR] no SELF pairs found: {self_img} / {self_lbl}")
        return 2
    if not kitti_pairs:
        print(f"[ERROR] no KITTI pairs found: {kitti_img} / {kitti_lbl}")
        return 2

    out_root = Path(args.out_root)
    out_images = out_root / "images_all"
    out_labels = out_root / "labels_all"
    manifest_csv = out_root / "manifest.csv"
    stats_md = out_root / "dataset_stats.md"

    ensure_empty_dir(out_images)
    ensure_empty_dir(out_labels)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)

    n_self, n_kitti, self_stairs, kitti_stairs = copy_merged(
        out_images=out_images,
        out_labels=out_labels,
        manifest_csv=manifest_csv,
        self_pairs=self_pairs,
        kitti_pairs=kitti_pairs,
    )

    split_stats = split_train_val(
        images_all=out_images,
        labels_all=out_labels,
        manifest_csv=manifest_csv,
        out_root=out_root,
        names=names,
        val_ratio=float(args.val_ratio),
        min_val_stairs=int(args.min_val_stairs),
        seed=int(args.seed),
        copy_files=bool(args.copy),
    )

    lines = [
        "# unified_4class_v4 dataset stats",
        "",
        "- ADE excluded: `True`",
        f"- self_source: `{self_img}` ({self_note})",
        f"- self_labels: `{self_lbl}`",
        f"- kitti_source: `{kitti_img}` ({kitti_note})",
        f"- kitti_labels: `{kitti_lbl}`",
        f"- images_self: `{n_self}`",
        f"- images_kitti: `{n_kitti}`",
        f"- images_total: `{n_self + n_kitti}`",
        f"- self_stairs_images: `{self_stairs}`",
        f"- kitti_stairs_images: `{kitti_stairs}`",
        f"- split_train_images: `{split_stats['train']}`",
        f"- split_val_images: `{split_stats['val']}`",
        f"- split_val_stairs_total: `{split_stats['val_stairs_total']}`",
        f"- split_val_stairs_self: `{split_stats['val_stairs_self']}`",
    ]
    stats_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[INFO] SELF source: {self_img} ({self_note})")
    print(f"[INFO] SELF labels: {self_lbl}")
    print(f"[INFO] KITTI source: {kitti_img} ({kitti_note})")
    print(f"[INFO] KITTI labels: {kitti_lbl}")
    print("[INFO] ADE excluded")
    print(f"[INFO] images_total: {n_self + n_kitti}")
    print(f"[INFO] train_images: {split_stats['train']}")
    print(f"[INFO] val_images: {split_stats['val']}")
    print(f"[INFO] val_stairs_images: {split_stats['val_stairs_total']}")
    print(f"[INFO] manifest: {manifest_csv}")
    print(f"[INFO] stats: {stats_md}")
    print(f"[INFO] dataset_yaml: {out_root / 'dataset.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
