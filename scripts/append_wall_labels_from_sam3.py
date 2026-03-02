#!/usr/bin/env python3
"""Append class-3 wall_or_solid_obstacle labels from SAM3 with strong constraints.

Strategy:
- Keep sparse labels for class 0/1/2 from existing labels_sparse012.
- Run SAM3 only on wall prompts (single call per image).
- Build exclude region from dilated drivable/stairs/guardrail masks.
- Enforce wall geometry priors to reduce floor/ramp leakage.
- Emit suspects with overlays for human review.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SampleStat:
    image_name: str
    wall_raw_pixels: int
    wall_filtered_pixels: int
    excluded_pixels: int
    wall_top_ratio: float
    wall_bottom_ratio: float
    wall_added: bool
    suspect: bool
    suspect_reasons: list[str]


def str2bool(v: str) -> bool:
    x = str(v).strip().lower()
    if x in {"1", "true", "t", "yes", "y"}:
        return True
    if x in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Append wall_or_solid_obstacle labels from SAM3 with strong constraints.")
    p.add_argument("--images_dir", default="", help="Self images_all directory (auto-detect if empty)")
    p.add_argument("--labels_sparse_dir", default="", help="Sparse labels dir containing class 0/1/2")
    p.add_argument("--out_labels_dir", default="data/self_data/frames/labels_v4")
    p.add_argument("--classes", default="configs/classes.yaml")
    p.add_argument("--prompts", default="configs/prompts.yaml")
    p.add_argument("--model", default="weights/sam3.pt")
    p.add_argument("--device", default="cpu", help="Inference device passed to Ultralytics (default: cpu)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--min_area", type=int, default=300)
    p.add_argument("--epsilon_ratio", type=float, default=0.002)
    p.add_argument("--max_n", type=int, default=0)
    p.add_argument("--preview_dir", default="")
    p.add_argument("--suspect_out", default="reports/wall_append_suspects")
    p.add_argument("--wall_top_only", type=str2bool, default=True)
    p.add_argument("--wall_top_ratio_thr", type=float, default=0.60)
    p.add_argument("--wall_bottom_forbid", type=float, default=0.15)
    p.add_argument("--drivable_dilate_px", type=int, default=8)
    p.add_argument("--stairs_guardrail_dilate_px", type=int, default=4)
    p.add_argument("--wall_max_components", type=int, default=3)
    p.add_argument("--stats_md", default="logs/m26_wall_stats.md")
    p.add_argument("--stats_json", default="logs/m26_wall_stats.json")
    return p.parse_args()


def detect_images_dir(cli_path: str) -> tuple[Path, str]:
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p, "cli"
    a = Path("data/self_data/frames/images_all")
    if a.exists():
        return a, "A:data/self_data/frames/images_all"

    root = Path("data/self_data")
    cands: list[tuple[int, Path]] = []
    if root.exists():
        for d in root.rglob("images_all"):
            if not d.is_dir():
                continue
            n = sum(1 for x in d.iterdir() if x.is_file() and x.suffix.lower() in IMAGE_EXTS)
            if n > 0:
                cands.append((n, d))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1], f"search:data/self_data/**/images_all(max_files={cands[0][0]})"

    raise FileNotFoundError("images_all not found under data/self_data")


def detect_sparse_labels_dir(cli_path: str) -> tuple[Path, str]:
    if cli_path:
        p = Path(cli_path)
        if p.exists():
            return p, "cli"

    a = Path("data/self_data/labels_sparse012")
    if a.exists():
        return a, "A:data/self_data/labels_sparse012"

    b = Path("data/self_data/frames/labels_sparse012")
    if b.exists():
        return b, "B:data/self_data/frames/labels_sparse012"

    root = Path("data/self_data")
    cands: list[tuple[int, Path]] = []
    if root.exists():
        for d in root.rglob("labels_sparse012"):
            if not d.is_dir():
                continue
            n = sum(1 for x in d.iterdir() if x.is_file() and x.suffix.lower() == ".txt")
            if n > 0:
                cands.append((n, d))
    if cands:
        cands.sort(key=lambda x: x[0], reverse=True)
        return cands[0][1], f"search:data/self_data/**/labels_sparse012(max_files={cands[0][0]})"

    raise FileNotFoundError("labels_sparse012 not found under data/self_data")


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML mapping required: {path}")
    return data


def parse_names(classes_cfg: dict[str, Any]) -> dict[int, str]:
    raw = classes_cfg.get("names", {})
    names = {int(k): str(v) for k, v in raw.items()}
    names = dict(sorted(names.items()))
    expected = {0: "drivable_area", 1: "stairs", 2: "guardrail", 3: "wall_or_solid_obstacle"}
    for k, v in expected.items():
        if names.get(k) != v:
            raise ValueError(f"class schema mismatch at id {k}: expected {v}, got {names.get(k)}")
    return names


def collect_images(images_dir: Path, max_n: int) -> list[Path]:
    images = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if max_n > 0:
        images = images[:max_n]
    return images


def parse_label_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def parse_poly_line(line: str) -> tuple[int, np.ndarray] | None:
    s = line.strip()
    if not s:
        return None
    parts = s.split()
    if len(parts) < 7:
        return None
    try:
        cid = int(float(parts[0]))
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
    except Exception:  # noqa: BLE001
        return None
    if coords.size % 2 != 0:
        return None
    pts = coords.reshape(-1, 2)
    if len(pts) < 3:
        return None
    return cid, pts


def sparse012_lines_and_masks(label_path: Path, h: int, w: int) -> tuple[list[str], dict[int, np.ndarray]]:
    keep_lines: list[str] = []
    masks = {0: np.zeros((h, w), dtype=np.uint8), 1: np.zeros((h, w), dtype=np.uint8), 2: np.zeros((h, w), dtype=np.uint8)}

    for raw in parse_label_lines(label_path):
        parsed = parse_poly_line(raw)
        if parsed is None:
            continue
        cid, pts_norm = parsed
        if cid not in {0, 1, 2}:
            # drop old class-3/other or any other id
            continue
        keep_lines.append(raw.strip())

        pts = np.stack([pts_norm[:, 0] * w, pts_norm[:, 1] * h], axis=1)
        pts = np.clip(pts, [0, 0], [w - 1, h - 1]).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(masks[cid], [pts], 1)

    return keep_lines, masks


def dilate_bool(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask.astype(bool)
    k = 2 * int(px) + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def to_numpy(x: Any) -> np.ndarray | None:
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (list, tuple)):
        return np.asarray(x)
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        try:
            return x.detach().cpu().numpy()
        except Exception:  # noqa: BLE001
            return None
    if hasattr(x, "cpu") and hasattr(x, "numpy"):
        try:
            return x.cpu().numpy()
        except Exception:  # noqa: BLE001
            return None
    if hasattr(x, "numpy"):
        try:
            return x.numpy()
        except Exception:  # noqa: BLE001
            return None
    try:
        return np.asarray(x)
    except Exception:  # noqa: BLE001
        return None


def get_nested(obj: Any, path: list[str]) -> Any:
    cur = obj
    for key in path:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(key)
        else:
            cur = getattr(cur, key, None)
    return cur


def normalize_masks(arr: np.ndarray | None, h: int, w: int) -> np.ndarray | None:
    if arr is None:
        return None
    data = np.asarray(arr)
    if data.ndim == 4 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[None, ...]
    if data.ndim != 3:
        return None

    if data.shape[0] == h and data.shape[1] == w:
        data = np.transpose(data, (2, 0, 1))

    if data.shape[1] != h or data.shape[2] != w:
        out = []
        for i in range(data.shape[0]):
            out.append(cv2.resize(data[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST))
        data = np.stack(out, axis=0)

    return data > 0.5


def extract_mask_union_from_results(results_obj: Any, h: int, w: int) -> np.ndarray:
    mask_paths = [["masks", "data"], ["masks", "masks"], ["masks"], ["pred_masks"], ["mask"]]
    results = results_obj if isinstance(results_obj, (list, tuple)) else [results_obj]

    union = np.zeros((h, w), dtype=bool)
    for r in results:
        if r is None:
            continue
        masks = None
        for path in mask_paths:
            arr = normalize_masks(to_numpy(get_nested(r, path)), h, w)
            if arr is not None and arr.size > 0:
                masks = arr
                break
        if masks is None:
            continue
        for i in range(masks.shape[0]):
            union |= masks[i].astype(bool)
    return union


def keep_largest_components(mask: np.ndarray, max_components: int, min_area: int) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask.astype(bool)

    comps: list[tuple[int, int]] = []  # (area, cid)
    for cid in range(1, num):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            comps.append((area, cid))
    if not comps:
        return np.zeros_like(mask, dtype=bool)
    comps.sort(reverse=True)
    keep = {cid for _, cid in comps[: max(1, int(max_components))]}
    out = np.isin(labels, list(keep))
    return out.astype(bool)


def mask_to_polygons(mask: np.ndarray, class_id: int, w: int, h: int, min_area: int, epsilon_ratio: float) -> list[str]:
    lines: list[str] = []
    if not np.any(mask):
        return lines
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(c))
        if area < float(min_area):
            continue
        peri = float(cv2.arcLength(c, True))
        eps = max(1e-6, float(epsilon_ratio) * peri)
        ap = cv2.approxPolyDP(c, eps, True)
        if ap is None or len(ap) < 3:
            continue
        pts = ap.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / max(1, w), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / max(1, h), 0.0, 1.0)
        flat = " ".join(f"{v:.6f}" for v in pts.reshape(-1))
        lines.append(f"{class_id} {flat}")
    return lines


def draw_mask_alpha(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    out = img.copy()
    idx = mask.astype(bool)
    if not np.any(idx):
        return out
    c = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    out[idx] = (out[idx].astype(np.float32) * (1.0 - alpha) + c * alpha).astype(np.uint8)
    return out


def overlay_suspect(
    image: np.ndarray,
    masks012: dict[int, np.ndarray],
    wall_raw: np.ndarray,
    wall_filtered: np.ndarray,
    exclude_mask: np.ndarray,
    top_ratio: float,
    bottom_ratio: float,
    reasons: list[str],
    wall_pixels: int,
    excluded_pixels: int,
    out_path: Path,
) -> None:
    vis = image.copy()
    vis = draw_mask_alpha(vis, masks012[0].astype(bool), (60, 180, 75), 0.35)
    vis = draw_mask_alpha(vis, masks012[1].astype(bool), (75, 25, 230), 0.45)
    vis = draw_mask_alpha(vis, masks012[2].astype(bool), (0, 130, 200), 0.45)
    vis = draw_mask_alpha(vis, exclude_mask.astype(bool), (30, 30, 30), 0.20)
    vis = draw_mask_alpha(vis, wall_raw.astype(bool), (50, 220, 220), 0.35)
    vis = draw_mask_alpha(vis, wall_filtered.astype(bool), (245, 130, 48), 0.55)

    h, w = image.shape[:2]
    y_split = h // 2
    y_bottom = int(round(h * 0.85))
    cv2.line(vis, (0, y_split), (w - 1, y_split), (0, 255, 255), 2)
    cv2.line(vis, (0, y_bottom), (w - 1, y_bottom), (255, 255, 0), 2)

    txt = [
        f"reasons={','.join(reasons) if reasons else 'none'}",
        f"wall_top_ratio={top_ratio:.3f} wall_bottom_ratio={bottom_ratio:.3f}",
        f"wall_pixels={wall_pixels} excluded_pixels={excluded_pixels}",
    ]
    y = 22
    for t in txt:
        cv2.putText(vis, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        y += 24

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def quantiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(np.mean(arr)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def validate_label_ids(lines: list[str]) -> None:
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        cid = int(float(s.split()[0]))
        if cid < 0 or cid > 3:
            raise ValueError(f"Invalid class id in output: {cid}")


def main() -> int:
    args = parse_args()

    images_dir, images_src = detect_images_dir(args.images_dir)
    labels_sparse_dir, labels_src = detect_sparse_labels_dir(args.labels_sparse_dir)

    out_labels_dir = Path(args.out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    suspect_root = Path(args.suspect_out)
    suspect_overlay_dir = suspect_root / "overlays"
    suspect_overlay_dir.mkdir(parents=True, exist_ok=True)
    suspect_list = suspect_root / "list.txt"

    classes_cfg = load_yaml(Path(args.classes))
    prompts_cfg = load_yaml(Path(args.prompts))
    names = parse_names(classes_cfg)
    wall_key = names[3]
    wall_prompts = prompts_cfg.get(wall_key, [])
    if not isinstance(wall_prompts, list):
        wall_prompts = [str(wall_prompts)]
    wall_prompts = [str(x).strip() for x in wall_prompts if str(x).strip()]
    if not wall_prompts:
        print(f"[ERROR] no prompts found for class-3 key '{wall_key}' in {args.prompts}")
        return 2

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] model not found: {model_path}")
        return 2

    images = collect_images(images_dir, args.max_n)
    if not images:
        print(f"[ERROR] no images in {images_dir}")
        return 2

    print(f"[INFO] images_dir: {images_dir} ({images_src})")
    print(f"[INFO] labels_sparse_dir: {labels_sparse_dir} ({labels_src})")
    print(f"[INFO] out_labels_dir: {out_labels_dir}")
    print(f"[INFO] suspect_out: {suspect_root}")
    print(f"[INFO] wall_prompt_count: {len(wall_prompts)}")

    try:
        from ultralytics.models.sam import SAM3SemanticPredictor
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] failed to import SAM3SemanticPredictor: {exc}")
        return 2

    sample_img = cv2.imread(str(images[0]), cv2.IMREAD_COLOR)
    if sample_img is not None:
        h0, w0 = sample_img.shape[:2]
        imgsz_hint = int(max(h0, w0))
    else:
        imgsz_hint = 640
    # SAM3 backend expects stride alignment (warning shows stride=14 in this environment).
    if imgsz_hint % 14 != 0:
        imgsz_hint = ((imgsz_hint // 14) + 1) * 14

    overrides: dict[str, Any] = {
        "model": str(model_path),
        "conf": float(args.conf),
        "device": str(args.device),
        "imgsz": int(imgsz_hint),
        "save": False,
        "verbose": False,
    }
    print(f"[INFO] sam3_device: {args.device}")
    print(f"[INFO] sam3_imgsz: {imgsz_hint}")
    predictor = SAM3SemanticPredictor(overrides=overrides)

    stats: list[SampleStat] = []
    per_class_instances = {0: 0, 1: 0, 2: 0, 3: 0}
    wall_added_images = 0

    suspect_lines: list[str] = []

    for img_path in tqdm(images, desc="append-wall", unit="img"):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        sparse_label = labels_sparse_dir / f"{img_path.stem}.txt"

        sparse_lines, masks012_u8 = sparse012_lines_and_masks(sparse_label, h, w)
        masks012 = {k: v.astype(bool) for k, v in masks012_u8.items()}

        drivable_excl = dilate_bool(masks012_u8[0], int(args.drivable_dilate_px))
        stairs_excl = dilate_bool(masks012_u8[1], int(args.stairs_guardrail_dilate_px))
        guardrail_excl = dilate_bool(masks012_u8[2], int(args.stairs_guardrail_dilate_px))
        exclude_mask = drivable_excl | stairs_excl | guardrail_excl

        predictor.set_image(img)
        results = predictor(text=wall_prompts)
        wall_raw = extract_mask_union_from_results(results, h, w)
        raw_pixels = int(wall_raw.sum())

        wall_filtered = wall_raw & (~exclude_mask)
        excluded_pixels = int((wall_raw & exclude_mask).sum())

        reasons: list[str] = []
        # Mark suspect when raw wall exists but almost fully removed by exclude mask.
        if raw_pixels > 0:
            kept_ratio = float(wall_filtered.sum()) / max(1.0, float(raw_pixels))
            if kept_ratio < 0.05:
                reasons.append("wall_almost_removed_by_exclude")

        # Keep largest components and min area guard.
        wall_filtered = keep_largest_components(wall_filtered, int(args.wall_max_components), int(args.min_area))
        wall_pixels = int(wall_filtered.sum())

        top_h = h // 2
        bottom_start = int(round(h * 0.85))
        if wall_pixels > 0:
            wall_top_ratio = float(wall_filtered[:top_h, :].sum() / max(1, wall_pixels))
            wall_bottom_ratio = float(wall_filtered[bottom_start:, :].sum() / max(1, wall_pixels))
        else:
            wall_top_ratio = 0.0
            wall_bottom_ratio = 0.0

        drop_wall = False
        if wall_pixels > 0 and bool(args.wall_top_only):
            if wall_top_ratio < float(args.wall_top_ratio_thr):
                reasons.append("wall_top_ratio_below_threshold")
                drop_wall = True

        if wall_pixels > 0 and wall_bottom_ratio > float(args.wall_bottom_forbid):
            reasons.append("wall_bottom_ratio_above_forbid")
            drop_wall = True

        if wall_pixels > 0 and wall_pixels < int(args.min_area):
            reasons.append("wall_area_below_min")
            drop_wall = True

        if drop_wall:
            wall_final = np.zeros((h, w), dtype=bool)
        else:
            wall_final = wall_filtered

        wall_lines = mask_to_polygons(
            wall_final.astype(np.uint8),
            class_id=3,
            w=w,
            h=h,
            min_area=int(args.min_area),
            epsilon_ratio=float(args.epsilon_ratio),
        )

        out_lines = [ln for ln in sparse_lines if ln.strip()]
        out_lines.extend(wall_lines)
        validate_label_ids(out_lines)

        out_file = out_labels_dir / f"{img_path.stem}.txt"
        out_file.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

        # per-class instance counts from final output lines
        for ln in out_lines:
            cid = int(float(ln.split()[0]))
            per_class_instances[cid] += 1

        wall_added = len(wall_lines) > 0
        if wall_added:
            wall_added_images += 1

        suspect = len(reasons) > 0
        if suspect:
            suspect_lines.append(
                f"{img_path.name}\treasons={','.join(reasons)}\twall_top_ratio={wall_top_ratio:.4f}\t"
                f"wall_bottom_ratio={wall_bottom_ratio:.4f}\twall_raw_pixels={raw_pixels}\t"
                f"wall_filtered_pixels={wall_pixels}\texcluded_pixels={excluded_pixels}"
            )
            overlay_suspect(
                image=img,
                masks012=masks012_u8,
                wall_raw=wall_raw,
                wall_filtered=wall_filtered,
                exclude_mask=exclude_mask,
                top_ratio=wall_top_ratio,
                bottom_ratio=wall_bottom_ratio,
                reasons=reasons,
                wall_pixels=wall_pixels,
                excluded_pixels=excluded_pixels,
                out_path=suspect_overlay_dir / f"{img_path.stem}.jpg",
            )

        if preview_dir is not None:
            prev = img.copy()
            prev = draw_mask_alpha(prev, masks012[0], (60, 180, 75), 0.30)
            prev = draw_mask_alpha(prev, masks012[1], (75, 25, 230), 0.45)
            prev = draw_mask_alpha(prev, masks012[2], (0, 130, 200), 0.45)
            prev = draw_mask_alpha(prev, wall_final, (245, 130, 48), 0.45)
            cv2.putText(
                prev,
                f"wall_added={wall_added} top={wall_top_ratio:.3f} bottom={wall_bottom_ratio:.3f}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(preview_dir / f"{img_path.stem}.jpg"), prev)

        stats.append(
            SampleStat(
                image_name=img_path.name,
                wall_raw_pixels=raw_pixels,
                wall_filtered_pixels=wall_pixels,
                excluded_pixels=excluded_pixels,
                wall_top_ratio=wall_top_ratio,
                wall_bottom_ratio=wall_bottom_ratio,
                wall_added=wall_added,
                suspect=suspect,
                suspect_reasons=reasons,
            )
        )

    suspect_list.parent.mkdir(parents=True, exist_ok=True)
    suspect_list.write_text("\n".join(suspect_lines) + ("\n" if suspect_lines else ""), encoding="utf-8")

    top_vals = [s.wall_top_ratio for s in stats if s.wall_filtered_pixels > 0]
    bottom_vals = [s.wall_bottom_ratio for s in stats if s.wall_filtered_pixels > 0]

    summary = {
        "images_total": len(stats),
        "images_dir": str(images_dir),
        "labels_sparse_dir": str(labels_sparse_dir),
        "out_labels_dir": str(out_labels_dir),
        "wall_added_images": wall_added_images,
        "wall_suspect_images": int(sum(1 for s in stats if s.suspect)),
        "per_class_instances": {str(k): int(v) for k, v in per_class_instances.items()},
        "wall_top_ratio_stats": quantiles(top_vals),
        "wall_bottom_ratio_stats": quantiles(bottom_vals),
        "suspect_out": str(suspect_root),
        "preview_dir": str(preview_dir) if preview_dir else "",
        "params": {
            "conf": args.conf,
            "min_area": args.min_area,
            "epsilon_ratio": args.epsilon_ratio,
            "wall_top_only": args.wall_top_only,
            "wall_top_ratio_thr": args.wall_top_ratio_thr,
            "wall_bottom_forbid": args.wall_bottom_forbid,
            "drivable_dilate_px": args.drivable_dilate_px,
            "stairs_guardrail_dilate_px": args.stairs_guardrail_dilate_px,
            "wall_max_components": args.wall_max_components,
        },
    }

    stats_json = Path(args.stats_json)
    stats_json.parent.mkdir(parents=True, exist_ok=True)
    stats_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# M26 Wall Append Stats",
        "",
        f"- images_total: `{summary['images_total']}`",
        f"- images_dir: `{summary['images_dir']}`",
        f"- labels_sparse_dir: `{summary['labels_sparse_dir']}`",
        f"- out_labels_dir: `{summary['out_labels_dir']}`",
        f"- wall_added_images: `{summary['wall_added_images']}`",
        f"- wall_suspect_images: `{summary['wall_suspect_images']}`",
        f"- per_class_instances: `{summary['per_class_instances']}`",
        f"- wall_top_ratio_stats: `{summary['wall_top_ratio_stats']}`",
        f"- wall_bottom_ratio_stats: `{summary['wall_bottom_ratio_stats']}`",
        f"- suspect_list: `{suspect_list}`",
        f"- suspect_overlays: `{suspect_overlay_dir}`",
        f"- preview_dir: `{summary['preview_dir']}`",
        f"- stats_json: `{stats_json}`",
        "",
    ]
    stats_md = Path(args.stats_md)
    stats_md.parent.mkdir(parents=True, exist_ok=True)
    stats_md.write_text("\n".join(lines), encoding="utf-8")

    print(f"[INFO] wall_added_images: {wall_added_images}")
    print(f"[INFO] wall_suspect_images: {summary['wall_suspect_images']}")
    print(f"[INFO] per_class_instances: {summary['per_class_instances']}")
    print(f"[INFO] suspect_list: {suspect_list}")
    print(f"[INFO] stats_md: {stats_md}")
    print(f"[INFO] stats_json: {stats_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
