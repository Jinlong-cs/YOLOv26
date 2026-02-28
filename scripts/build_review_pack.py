#!/usr/bin/env python3
"""Build a full review pack from label_quality_filter outputs (high/mid/clean)."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build review pack with images/labels/splits/table/stats.")
    parser.add_argument("--filter_dir", default="reports/label_quality_rampfix")
    parser.add_argument("--images_dir", default="data/self_data/frames/images_all")
    parser.add_argument("--labels_dir", default="data/self_data/frames/labels_all")
    parser.add_argument("--out_dir", default="data/self_data/review_pack_rampfix")
    parser.add_argument("--copy", action="store_true", default=False, help="Copy files instead of symlink.")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def detect_self_dirs(images_arg: str, labels_arg: str) -> tuple[Path, Path, str]:
    images_dir = Path(images_arg)
    labels_dir = Path(labels_arg)
    if images_dir.exists() and labels_dir.exists():
        return images_dir, labels_dir, "user/default args"

    root = Path("data/self_data")
    if not root.exists():
        raise FileNotFoundError("data/self_data not found; cannot auto-detect images_all/labels_all")

    # Try sibling recovery first.
    if images_dir.exists() and not labels_dir.exists():
        cand = images_dir.parent / "labels_all"
        if cand.exists():
            return images_dir, cand, "resolved labels_dir from sibling labels_all"
    if labels_dir.exists() and not images_dir.exists():
        cand = labels_dir.parent / "images_all"
        if cand.exists():
            return cand, labels_dir, "resolved images_dir from sibling images_all"

    best: tuple[int, Path, Path, str] | None = None
    image_dirs = [p for p in root.rglob("*") if p.is_dir() and "image" in p.name.lower()]
    label_dirs = [p for p in root.rglob("*") if p.is_dir() and "label" in p.name.lower()]

    for img_dir in image_dirs:
        for lbl_dir in label_dirs:
            img_files = list_images(img_dir)
            if not img_files:
                continue
            pairs = 0
            for img in img_files[:5000]:
                if (lbl_dir / f"{img.stem}.txt").exists():
                    pairs += 1
            if pairs == 0:
                continue
            score = pairs
            if img_dir.name == "images_all":
                score += 300
            if lbl_dir.name == "labels_all":
                score += 300
            if img_dir.parent == lbl_dir.parent:
                score += 100
            if "frames" in str(img_dir):
                score += 50
            if best is None or score > best[0]:
                best = (score, img_dir, lbl_dir, "auto-detected best pair under data/self_data")

    if best is None:
        searched = [str(p) for p in root.iterdir() if p.is_dir()]
        raise FileNotFoundError(
            "Could not detect images_all/labels_all under data/self_data. "
            f"Searched top dirs: {searched}"
        )
    return best[1], best[2], best[3]


def detect_filter_assets(filter_dir_arg: str) -> tuple[Path, Path, Path, Path]:
    filter_dir = Path(filter_dir_arg)
    if not filter_dir.exists():
        # Fallback search.
        report_root = Path("reports")
        candidates = sorted([p for p in report_root.glob("label_quality*") if p.is_dir()])
        if not candidates:
            raise FileNotFoundError(f"filter_dir not found: {filter_dir_arg}; no reports/label_quality* candidate found")
        filter_dir = candidates[-1]

    # CSV detection
    csv_candidates = [p for p in filter_dir.glob("*.csv") if "label_quality" in p.name]
    if not csv_candidates:
        csv_candidates = list(filter_dir.glob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV found in filter_dir: {filter_dir}")
    label_quality_csv = sorted(csv_candidates)[0]

    # txt list detection
    txt_candidates = list(filter_dir.glob("*.txt"))
    split_dir = filter_dir / "splits"
    if split_dir.exists():
        txt_candidates.extend(split_dir.glob("*.txt"))

    def pick_txt(kind: str) -> Path:
        best: tuple[int, Path] | None = None
        for p in txt_candidates:
            n = p.name.lower()
            if kind == "high" and "high" not in n:
                continue
            if kind == "mid" and "mid" not in n:
                continue
            if kind == "clean" and "clean" not in n:
                continue
            score = 0
            if "risk" in n:
                score += 10
            if n == f"{kind}.txt":
                score += 20
            if n == f"{kind}_risk.txt":
                score += 20
            if best is None or score > best[0]:
                best = (score, p)
        if best is None:
            raise FileNotFoundError(f"Could not find {kind} list txt in {filter_dir}")
        return best[1]

    high_txt = pick_txt("high")
    mid_txt = pick_txt("mid")
    clean_txt = pick_txt("clean")
    return filter_dir, label_quality_csv, high_txt, mid_txt, clean_txt


def parse_list_file(path: Path) -> list[str]:
    names: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        picked: str | None = None
        for t in toks:
            tl = t.lower().strip(",")
            if any(tl.endswith(ext) for ext in IMAGE_EXTS):
                picked = t.strip(",")
                break
        if picked is None:
            # fallback: first token that isn't numeric rank
            for t in toks:
                tt = t.strip(",")
                if tt.isdigit():
                    continue
                picked = tt
                break
        if picked is None:
            continue
        stem = Path(picked).stem
        ext = Path(picked).suffix
        if ext.lower() not in IMAGE_EXTS:
            picked = f"{stem}.jpg"
        names.append(Path(picked).name)
    # de-dup while keeping order
    out: list[str] = []
    seen = set()
    for n in names:
        if n in seen:
            continue
        seen.add(n)
        out.append(n)
    return out


def load_quality_csv(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            name = row.get("image_name", "").strip()
            if not name:
                continue
            out[name] = row
    return out


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def place(src: Path, dst: Path, copy_mode: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_mode:
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def resolve_image_by_name(images_dir: Path, image_name: str) -> Path | None:
    direct = images_dir / image_name
    if direct.exists():
        return direct
    stem = Path(image_name).stem
    matches = sorted(images_dir.glob(f"{stem}.*"))
    for p in matches:
        if p.suffix.lower() in IMAGE_EXTS:
            return p
    return None


def to_float(v: str, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:  # noqa: BLE001
        return default


def to_bool(v: str, default: bool = False) -> bool:
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    return default


def split_name_for(image_name: str, high: set[str], mid: set[str], clean: set[str]) -> str:
    if image_name in high:
        return "high"
    if image_name in mid:
        return "mid"
    if image_name in clean:
        return "clean"
    return "unknown"


def main() -> int:
    args = parse_args()
    out_root = Path(args.out_dir)

    images_dir, labels_dir, data_reason = detect_self_dirs(args.images_dir, args.labels_dir)
    filter_dir, quality_csv, high_txt, mid_txt, clean_txt = detect_filter_assets(args.filter_dir)

    print(f"[INFO] selected images_dir: {images_dir}")
    print(f"[INFO] selected labels_dir: {labels_dir}")
    print(f"[INFO] selected data source reason: {data_reason}")
    print(f"[INFO] selected filter_dir: {filter_dir}")
    print(f"[INFO] selected quality_csv: {quality_csv}")
    print(f"[INFO] selected high list: {high_txt}")
    print(f"[INFO] selected mid list: {mid_txt}")
    print(f"[INFO] selected clean list: {clean_txt}")

    high_names = parse_list_file(high_txt)
    mid_names = parse_list_file(mid_txt)
    clean_names = parse_list_file(clean_txt)
    high_set, mid_set, clean_set = set(high_names), set(mid_names), set(clean_names)

    quality_map = load_quality_csv(quality_csv)

    # Union preserving split order.
    union_names: list[str] = []
    seen = set()
    for seq in [high_names, mid_names, clean_names]:
        for n in seq:
            if n in seen:
                continue
            union_names.append(n)
            seen.add(n)

    # Add CSV-only rows if any (traceability).
    for n in sorted(quality_map.keys()):
        if n in seen:
            continue
        union_names.append(n)
        seen.add(n)

    images_out = out_root / "images_all"
    labels_out = out_root / "labels_all"
    splits_out = out_root / "splits"
    overlays_out = out_root / "overlays_all"
    tables_out = out_root / "tables"
    reports_out = out_root / "reports"

    ensure_clean_dir(images_out)
    ensure_clean_dir(labels_out)
    ensure_clean_dir(splits_out)
    ensure_clean_dir(overlays_out)
    ensure_clean_dir(tables_out)
    ensure_clean_dir(reports_out)

    rows: list[dict[str, str]] = []
    missing_images: list[str] = []
    missing_labels: list[str] = []
    copied = 0

    for image_name in union_names:
        split = split_name_for(image_name, high_set, mid_set, clean_set)
        q = quality_map.get(image_name, {})
        src_img = resolve_image_by_name(images_dir, image_name)
        if src_img is None:
            missing_images.append(image_name)
            continue
        src_lbl = labels_dir / f"{src_img.stem}.txt"
        if not src_lbl.exists():
            missing_labels.append(src_lbl.name)
            continue

        dst_img = images_out / src_img.name
        dst_lbl = labels_out / src_lbl.name
        place(src_img, dst_img, args.copy)
        place(src_lbl, dst_lbl, args.copy)
        copied += 1

        row = {
            "image_stem": src_img.stem,
            "image_name": src_img.name,
            "image_path": str(dst_img),
            "label_path": str(dst_lbl),
            "split": split,
            "risk_score": q.get("risk_score", "0"),
            "triggers": q.get("triggers", ""),
            "ramp_exempted": q.get("ramp_exempted", "0"),
            "drivable_ratio": q.get("drivable_ratio", "0"),
            "drivable_top_area_ratio": q.get("drivable_top_area_ratio", "0"),
            "other_ratio": q.get("other_ratio", "0"),
            "edge_density": q.get("edge_density", "0"),
            "stairs_ratio": q.get("stairs_ratio", "0"),
            "guardrail_ratio": q.get("guardrail_ratio", "0"),
            "review_action": "",
            "review_note": "",
        }
        rows.append(row)

    rows = sorted(rows, key=lambda r: ({"high": 0, "mid": 1, "clean": 2, "unknown": 3}.get(r["split"], 9), r["image_name"]))

    # Write split files.
    split_map = {"high": [], "mid": [], "clean": [], "unknown": []}
    for r in rows:
        split_map[r["split"]].append(r["image_name"])
    for k in ["high", "mid", "clean"]:
        (splits_out / f"{k}.txt").write_text("\n".join(split_map[k]) + ("\n" if split_map[k] else ""), encoding="utf-8")
    if split_map["unknown"]:
        (splits_out / "unknown.txt").write_text(
            "\n".join(split_map["unknown"]) + "\n", encoding="utf-8"
        )

    # Write review table.
    review_csv = tables_out / "review_table.csv"
    fields = [
        "image_stem",
        "image_name",
        "image_path",
        "label_path",
        "split",
        "risk_score",
        "triggers",
        "ramp_exempted",
        "drivable_ratio",
        "drivable_top_area_ratio",
        "other_ratio",
        "edge_density",
        "stairs_ratio",
        "guardrail_ratio",
        "review_action",
        "review_note",
    ]
    with review_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    # Also expose at root path for convenience.
    root_review_csv = out_root / "review_table.csv"
    if root_review_csv.exists() or root_review_csv.is_symlink():
        root_review_csv.unlink()
    shutil.copy2(review_csv, root_review_csv)

    # Stats summary.
    split_counts = {k: len(v) for k, v in split_map.items() if v}
    trigger_counts: dict[str, int] = {}
    metric_means: dict[str, dict[str, float]] = {}
    metric_keys = [
        "risk_score",
        "drivable_ratio",
        "drivable_top_area_ratio",
        "other_ratio",
        "edge_density",
        "stairs_ratio",
        "guardrail_ratio",
    ]
    for split in ["high", "mid", "clean", "unknown"]:
        subset = [r for r in rows if r["split"] == split]
        if not subset:
            continue
        means = {}
        for k in metric_keys:
            vals = [to_float(r[k]) for r in subset]
            means[k] = float(sum(vals) / max(1, len(vals)))
        metric_means[split] = means

    for r in rows:
        for t in [x.strip() for x in r["triggers"].split(",") if x.strip()]:
            trigger_counts[t] = trigger_counts.get(t, 0) + 1

    stats = {
        "source": {
            "filter_dir": str(filter_dir),
            "quality_csv": str(quality_csv),
            "high_txt": str(high_txt),
            "mid_txt": str(mid_txt),
            "clean_txt": str(clean_txt),
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir),
            "data_reason": data_reason,
        },
        "counts": {
            "total_rows": len(rows),
            "copied_or_linked_pairs": copied,
            "missing_images": len(missing_images),
            "missing_labels": len(missing_labels),
            "split_counts": split_counts,
        },
        "trigger_counts": trigger_counts,
        "metric_means_by_split": metric_means,
        "mode": "copy" if args.copy else "symlink",
    }
    stats_json = tables_out / "stats_summary.json"
    stats_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Also expose at root if needed.
    root_stats = out_root / "stats_summary.json"
    if root_stats.exists() or root_stats.is_symlink():
        root_stats.unlink()
    shutil.copy2(stats_json, root_stats)

    # Notes report.
    notes = reports_out / "selection_notes.md"
    notes.write_text(
        "\n".join(
            [
                "# Review Pack Selection Notes",
                "",
                f"- filter_dir: `{filter_dir}`",
                f"- quality_csv: `{quality_csv}`",
                f"- images_dir: `{images_dir}`",
                f"- labels_dir: `{labels_dir}`",
                f"- mode: `{'copy' if args.copy else 'symlink'}`",
                "",
                "Included splits:",
                f"- high: `{len(split_map['high'])}`",
                f"- mid: `{len(split_map['mid'])}`",
                f"- clean: `{len(split_map['clean'])}`",
                f"- unknown: `{len(split_map['unknown'])}`",
                "",
                "Manual review guidance:",
                "1. Open overlays in `overlays_all/`.",
                "2. Fill `review_action` in review_table.csv with keep/drop/relabel.",
                "3. Optionally add comments in `review_note`.",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"[INFO] review pack built at: {out_root}")
    print(f"[INFO] review_table: {review_csv}")
    print(f"[INFO] stats_summary: {stats_json}")
    print(f"[INFO] total rows: {len(rows)}")
    print(f"[INFO] split counts: {split_counts}")
    if missing_images:
        print(f"[WARN] missing images: {len(missing_images)} (examples: {missing_images[:5]})")
    if missing_labels:
        print(f"[WARN] missing labels: {len(missing_labels)} (examples: {missing_labels[:5]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
