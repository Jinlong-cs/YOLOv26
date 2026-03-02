#!/usr/bin/env python3
"""Build full self-data review pack for v4 labels.

Output structure:
  dataset_v4_fullpack/
    images_all/
    labels_all/
    overlays_all/
    tables/
    splits/
    reports/
    README_pack.md
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build fullpack v4 from self images+labels and quality-filter outputs")
    p.add_argument("--images_dir", required=True)
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--filter_dir", required=True)
    p.add_argument("--out_dir", default="data/self_data/dataset_v4_fullpack")
    p.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    return p.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def place_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, dst)


def parse_split_list(path: Path) -> set[str]:
    out: set[str] = set()
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.strip()
        if not s:
            continue
        # high/mid files may contain prefixed rank + metadata.
        toks = s.split()
        cand = ""
        if len(toks) >= 2 and toks[1].lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            cand = toks[1]
        elif toks[0].lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            cand = toks[0]
        if cand:
            out.add(Path(cand).name)
        else:
            out.add(Path(s).name)
    return out


def load_quality_csv(path: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            name = row.get("image_name", "").strip()
            if name:
                out[name] = row
    return out


def write_readme_pack(path: Path) -> None:
    text = """# dataset_v4_fullpack

## Directory Layout

- `images_all/`: all source images (full set)
- `labels_all/`: all final v4 labels (classes 0..3)
- `overlays_all/`: full overlays (GPU inference), left GT / right Pred
- `tables/review_table.csv`: review table for manual decision
- `tables/label_quality.csv`: full quality scores from filter stage
- `tables/summary.json`: quality summary
- `splits/high_risk.txt`: highest risk samples
- `splits/mid_risk.txt`: middle risk samples
- `splits/clean.txt`: remaining clean queue
- `splits/suspect.txt`: suspect queue (same as high-risk by default)
- `reports/`: copied quality artifacts and run metadata

## Manual Review

1. Browse `overlays_all/` and compare GT vs Pred quality.
2. Edit `tables/review_table.csv` columns:
   - `review_action`: `keep` / `drop` / `relabel`
   - `review_note`: free text note
3. Save CSV and export selected subsets.

## Export keep/relabel sets

```bash
python3 scripts/export_final_selected_v4.py \
  --review_csv data/self_data/dataset_v4_fullpack/tables/review_table.csv \
  --review_root data/self_data/dataset_v4_fullpack \
  --out_keep data/self_data/final_selected_v4 \
  --out_relabel data/self_data/needs_relabel_v4
```
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    filter_dir = Path(args.filter_dir)
    out_root = Path(args.out_dir)

    if not images_dir.exists():
        print(f"[ERROR] images_dir not found: {images_dir}")
        return 2
    if not labels_dir.exists():
        print(f"[ERROR] labels_dir not found: {labels_dir}")
        return 2
    if not filter_dir.exists():
        print(f"[ERROR] filter_dir not found: {filter_dir}")
        return 2

    images_out = out_root / "images_all"
    labels_out = out_root / "labels_all"
    overlays_out = out_root / "overlays_all"
    tables_out = out_root / "tables"
    splits_out = out_root / "splits"
    reports_out = out_root / "reports"

    clear_dir(images_out)
    clear_dir(labels_out)
    clear_dir(overlays_out)
    clear_dir(tables_out)
    clear_dir(splits_out)
    clear_dir(reports_out)

    images = list_images(images_dir)
    missing_labels = 0
    placed_images = 0
    placed_labels = 0

    for img in images:
        lbl = labels_dir / f"{img.stem}.txt"
        place_file(img, images_out / img.name, args.mode)
        placed_images += 1
        if lbl.exists():
            place_file(lbl, labels_out / lbl.name, args.mode)
            placed_labels += 1
        else:
            missing_labels += 1

    quality_csv = filter_dir / "label_quality.csv"
    summary_json = filter_dir / "summary.json"
    high_txt = filter_dir / "high_risk.txt"
    mid_txt = filter_dir / "mid_risk.txt"
    clean_txt = filter_dir / "clean.txt"

    if quality_csv.exists():
        shutil.copy2(quality_csv, tables_out / "label_quality.csv")
    if summary_json.exists():
        shutil.copy2(summary_json, tables_out / "summary.json")
        shutil.copy2(summary_json, reports_out / "summary.json")

    # Keep risk queues in fullpack/splits.
    for src, dst_name in [
        (high_txt, "high_risk.txt"),
        (mid_txt, "mid_risk.txt"),
        (clean_txt, "clean.txt"),
    ]:
        if src.exists():
            shutil.copy2(src, splits_out / dst_name)

    high_set = parse_split_list(high_txt)
    mid_set = parse_split_list(mid_txt)
    clean_set = parse_split_list(clean_txt)

    suspect_lines = sorted(high_set)
    (splits_out / "suspect.txt").write_text("\n".join(suspect_lines) + ("\n" if suspect_lines else ""), encoding="utf-8")

    quality_rows = load_quality_csv(quality_csv)

    # Build required review table schema.
    review_csv = tables_out / "review_table.csv"
    with review_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "image_name",
                "image_stem",
                "split",
                "risk_score",
                "triggers",
                "ramp_exempted",
                "drivable_ratio",
                "drivable_top_area_ratio",
                "other_ratio",
                "edge_density",
                "wall_ratio",
                "stairs_ratio",
                "guardrail_ratio",
                "review_action",
                "review_note",
            ]
        )

        for img in images:
            name = img.name
            row = quality_rows.get(name, {})
            if name in high_set:
                split = "high"
            elif name in mid_set:
                split = "mid"
            else:
                split = "clean"

            risk_score = row.get("risk_score", "")
            triggers = row.get("triggers", "")
            ramp_exempted = row.get("ramp_exempted", "")
            drivable_ratio = row.get("drivable_ratio", "")
            drivable_top_area_ratio = row.get("drivable_top_area_ratio", "")
            edge_density = row.get("edge_density", "")
            wall_ratio = row.get("wall_ratio", row.get("other_ratio", ""))
            stairs_ratio = row.get("stairs_ratio", "")
            guardrail_ratio = row.get("guardrail_ratio", "")

            wr.writerow(
                [
                    name,
                    img.stem,
                    split,
                    risk_score,
                    triggers,
                    ramp_exempted,
                    drivable_ratio,
                    drivable_top_area_ratio,
                    "",  # other_ratio intentionally left empty in v4
                    edge_density,
                    wall_ratio,
                    stairs_ratio,
                    guardrail_ratio,
                    "",
                    "",
                ]
            )

    # Persist build metadata for traceability.
    meta = {
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "filter_dir": str(filter_dir),
        "mode": args.mode,
        "images_total": len(images),
        "images_linked_or_copied": placed_images,
        "labels_linked_or_copied": placed_labels,
        "missing_labels": missing_labels,
        "high_count": len(high_set),
        "mid_count": len(mid_set),
        "clean_count": len(clean_set) if clean_set else max(0, len(images) - len(high_set) - len(mid_set)),
        "suspect_count": len(suspect_lines),
    }
    (reports_out / "build_fullpack_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    write_readme_pack(out_root / "README_pack.md")

    print(f"[INFO] out_dir: {out_root}")
    print(f"[INFO] images_all: {placed_images}")
    print(f"[INFO] labels_all: {placed_labels}")
    print(f"[INFO] high/mid/clean: {len(high_set)}/{len(mid_set)}/{meta['clean_count']}")
    print(f"[INFO] review_table: {review_csv}")
    print(f"[INFO] README_pack: {out_root / 'README_pack.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
