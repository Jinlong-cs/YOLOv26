#!/usr/bin/env python3
"""Auto-annotate images with SAM3 multi-prompts and export YOLO-seg polygons."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PALETTE = [
    (60, 180, 75),
    (75, 25, 230),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAM3 multi-prompt segmentation auto-labeling -> Ultralytics YOLO polygon labels."
    )
    parser.add_argument("--images", default="data/frames", help="Input image directory")
    parser.add_argument("--labels", default="data/labels", help="Output label directory")
    parser.add_argument("--classes", default="configs/classes.yaml", help="Class config path")
    parser.add_argument("--prompts", default="configs/prompts.yaml", help="Prompt config path")
    parser.add_argument(
        "--active_class_ids",
        default="0,1,2,3",
        help="Comma-separated class ids to actively prompt (e.g. 0,1,2). "
        "Inactive classes are not prompted and can be filled later (e.g. class 3 as dense catch-all).",
    )
    parser.add_argument("--model", default="sam3.pt", help="SAM3 model checkpoint")
    parser.add_argument("--conf", type=float, default=0.25, help="SAM confidence threshold")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference")
    parser.add_argument("--device", default="", help="Inference device override, e.g. 0 or cpu")
    parser.add_argument("--min_area", type=int, default=300, help="Min mask/contour area in pixels")
    parser.add_argument(
        "--epsilon_ratio",
        type=float,
        default=0.002,
        help="Contour simplification epsilon ratio for approxPolyDP",
    )
    parser.add_argument("--preview_dir", default="", help="Optional preview output directory")
    parser.add_argument("--max_images", type=int, default=0, help="Max images to process (0 = all)")
    parser.add_argument("--log_json", default="", help="Optional JSON summary log path")
    parser.add_argument(
        "--self_test",
        action="store_true",
        help="Use data/self_test/images_all and write to data/self_test/labels_pred (+previews)",
    )
    return parser.parse_args()


def load_yaml_map(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML mapping required in {path}")
    return data


def parse_names_and_priority(classes_cfg: dict[str, Any]) -> tuple[dict[int, str], list[int]]:
    raw_names = classes_cfg.get("names", {})
    names = {int(k): str(v) for k, v in raw_names.items()}
    if not names:
        raise ValueError("classes.yaml must include a non-empty 'names' mapping")
    names = dict(sorted(names.items()))
    raw_priority = classes_cfg.get("priority", [])
    priority = [int(x) for x in raw_priority]
    return names, priority


def flatten_prompts(
    names: dict[int, str], prompts_cfg: dict[str, Any], active_class_ids: list[int]
) -> tuple[list[str], dict[int, int], dict[int, int]]:
    flat_prompts: list[str] = []
    prompt_to_class: dict[int, int] = {}
    class_prompt_counts: dict[int, int] = {}
    active = set(active_class_ids)
    for class_id, class_name in names.items():
        if class_id not in active:
            class_prompt_counts[class_id] = 0
            continue
        prompt_list = prompts_cfg.get(class_name, [])
        if not isinstance(prompt_list, list):
            prompt_list = [str(prompt_list)]
        count = 0
        for prompt in prompt_list:
            p = str(prompt).strip()
            if not p:
                continue
            prompt_to_class[len(flat_prompts)] = class_id
            flat_prompts.append(p)
            count += 1
        class_prompt_counts[class_id] = count
    return flat_prompts, prompt_to_class, class_prompt_counts


def parse_active_class_ids(text: str, names: dict[int, str]) -> list[int]:
    allowed = set(names.keys())
    try:
        active = [int(x.strip()) for x in str(text).split(",") if x.strip() != ""]
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Invalid --active_class_ids: {text}") from exc
    if not active:
        raise ValueError("--active_class_ids cannot be empty")
    uniq: list[int] = []
    seen = set()
    for cid in active:
        if cid in seen:
            continue
        seen.add(cid)
        if cid not in allowed:
            raise ValueError(f"--active_class_ids contains unknown class id: {cid}")
        uniq.append(cid)
    return uniq


def ensure_self_test_input(images_dir: Path) -> None:
    has_images = images_dir.exists() and any(
        p.suffix.lower() in IMAGE_EXTS for p in images_dir.iterdir() if p.is_file()
    )
    if has_images:
        return
    print("[INFO] Self-test images missing. Generating dummy dataset first...")
    script = Path(__file__).resolve().parent / "self_test_make_dummy_dataset.py"
    cmd = [sys.executable, str(script), "--out_root", "data/self_test"]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError("Failed to generate self-test dataset")


def collect_images(images_dir: Path, max_images: int) -> list[Path]:
    if not images_dir.exists():
        return []
    images = sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    if max_images > 0:
        images = images[:max_images]
    return images


def to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        try:
            return value.detach().cpu().numpy()
        except Exception:  # noqa: BLE001
            return None
    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        try:
            return value.cpu().numpy()
        except Exception:  # noqa: BLE001
            return None
    if hasattr(value, "numpy"):
        try:
            return value.numpy()
        except Exception:  # noqa: BLE001
            return None
    try:
        return np.asarray(value)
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


def normalize_masks(arr: np.ndarray | None, image_shape: tuple[int, int]) -> np.ndarray | None:
    if arr is None:
        return None
    h, w = image_shape
    data = np.asarray(arr)

    if data.ndim == 4 and data.shape[0] == 1:
        data = data[0]
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 2:
        data = data[None, ...]

    if data.ndim != 3:
        return None

    # Handle potential HWC stack format.
    if data.shape[0] == h and data.shape[1] == w:
        data = np.transpose(data, (2, 0, 1))

    if data.shape[1] != h or data.shape[2] != w:
        resized: list[np.ndarray] = []
        for i in range(data.shape[0]):
            mask_i = cv2.resize(data[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            resized.append(mask_i)
        data = np.stack(resized, axis=0)

    return data > 0.5


def normalize_ids(raw_ids: np.ndarray | None, n_masks: int) -> np.ndarray | None:
    if raw_ids is None:
        return None
    arr = np.asarray(raw_ids).reshape(-1)
    if arr.size == 0:
        return np.zeros((n_masks,), dtype=np.int32)
    if arr.size == 1 and n_masks > 1:
        arr = np.repeat(arr, n_masks)
    if arr.size < n_masks:
        arr = np.pad(arr, (0, n_masks - arr.size), mode="edge")
    if arr.size > n_masks:
        arr = arr[:n_masks]
    return arr.astype(np.int32)


def extract_instances_from_result(
    result: Any,
    image_shape: tuple[int, int],
    warnings: list[str],
) -> list[tuple[np.ndarray, int]]:
    mask_paths = [
        ["masks", "data"],
        ["masks", "masks"],
        ["masks"],
        ["pred_masks"],
        ["mask"],
    ]
    cls_paths = [
        ["boxes", "cls"],
        ["cls"],
        ["class_ids"],
        ["labels"],
        ["prompt_ids"],
        ["prompt_idxs"],
        ["text_ids"],
        ["ids"],
    ]

    masks: np.ndarray | None = None
    for path in mask_paths:
        raw = get_nested(result, path)
        arr = normalize_masks(to_numpy(raw), image_shape)
        if arr is not None and arr.size > 0:
            masks = arr
            break

    if masks is None or masks.shape[0] == 0:
        return []

    cls_ids: np.ndarray | None = None
    for path in cls_paths:
        raw = get_nested(result, path)
        cls_ids = normalize_ids(to_numpy(raw), masks.shape[0])
        if cls_ids is not None:
            break

    if cls_ids is None:
        boxes_data = to_numpy(get_nested(result, ["boxes", "data"]))
        if boxes_data is not None and boxes_data.ndim == 2 and boxes_data.shape[1] >= 6:
            cls_ids = normalize_ids(boxes_data[:, -1], masks.shape[0])

    if cls_ids is None:
        cls_ids = np.zeros((masks.shape[0],), dtype=np.int32)
        warnings.append("Missing class/prompt ids in SAM results; defaulting all masks to prompt 0")

    instances: list[tuple[np.ndarray, int]] = []
    for i in range(masks.shape[0]):
        instances.append((masks[i].astype(bool), int(cls_ids[i])))
    return instances


def iter_results(results_obj: Any) -> list[Any]:
    if results_obj is None:
        return []
    if isinstance(results_obj, (list, tuple)):
        return list(results_obj)
    return [results_obj]


def resolve_overlap(
    class_masks: dict[int, np.ndarray],
    priority: list[int],
    class_ids: list[int],
) -> dict[int, np.ndarray]:
    any_mask = next(iter(class_masks.values()))
    canvas = np.full(any_mask.shape, -1, dtype=np.int16)

    full_priority = list(priority)
    for cid in class_ids:
        if cid not in full_priority:
            full_priority.append(cid)

    for cid in full_priority:
        mask = class_masks.get(cid)
        if mask is None:
            continue
        take = mask & (canvas == -1)
        canvas[take] = cid

    return {cid: (canvas == cid) for cid in class_ids}


def class_mask_to_polygons(
    mask: np.ndarray,
    class_id: int,
    width: int,
    height: int,
    min_area: int,
    epsilon_ratio: float,
) -> list[tuple[float, str]]:
    out: list[tuple[float, str]] = []
    if not np.any(mask):
        return out

    binary = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < float(min_area):
            continue
        perimeter = float(cv2.arcLength(contour, True))
        epsilon = max(1e-6, epsilon_ratio * perimeter)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if approx is None or len(approx) < 3:
            continue

        pts = approx[:, 0, :].astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / float(width), 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / float(height), 0.0, 1.0)

        if pts.shape[0] < 3:
            continue

        coords = " ".join(f"{v:.6f}" for v in pts.reshape(-1).tolist())
        line = f"{class_id} {coords}"
        out.append((area, line))
    return out


def save_preview(
    image: np.ndarray,
    final_masks: dict[int, np.ndarray],
    names: dict[int, str],
    out_path: Path,
) -> None:
    vis = image.copy()
    h, w = vis.shape[:2]

    for class_id in sorted(final_masks):
        mask = final_masks[class_id]
        if not np.any(mask):
            continue
        color = np.array(PALETTE[class_id % len(PALETTE)], dtype=np.uint8)
        vis[mask] = (0.55 * vis[mask] + 0.45 * color).astype(np.uint8)

        contours, _ = cv2.findContours((mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, tuple(int(x) for x in color.tolist()), 2)
        if contours:
            x, y, _, _ = cv2.boundingRect(contours[0])
            y_text = max(14, min(h - 4, y - 6))
            label = names.get(class_id, str(class_id))
            cv2.putText(vis, label, (x, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(int(x) for x in color.tolist()), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)


def build_predictor(args: argparse.Namespace) -> tuple[Any | None, str | None]:
    try:
        from ultralytics.models.sam import SAM3SemanticPredictor
    except Exception as exc:  # noqa: BLE001
        return None, f"SAM3 import failed: {type(exc).__name__}: {exc}"

    overrides: dict[str, Any] = {"model": args.model, "conf": float(args.conf)}
    if args.half:
        overrides["half"] = True
    if args.device:
        overrides["device"] = args.device

    constructors = [
        lambda: SAM3SemanticPredictor(overrides=overrides),
        lambda: SAM3SemanticPredictor(),
    ]
    last_err = "unknown"
    for ctor in constructors:
        try:
            predictor = ctor()
            if not hasattr(predictor, "set_image"):
                raise RuntimeError("Predictor missing set_image")
            if hasattr(predictor, "args"):
                predictor.args.conf = float(args.conf)
                predictor.args.model = args.model
                if args.device:
                    predictor.args.device = args.device
                if args.half:
                    predictor.args.half = True
            return predictor, None
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
    return None, f"Failed to initialize SAM3 predictor: {last_err}"


def write_empty_label(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def main() -> int:
    args = parse_args()

    if args.self_test:
        args.images = "data/self_test/images_all"
        args.labels = "data/self_test/labels_pred"
        if not args.preview_dir:
            args.preview_dir = "data/self_test/previews"

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    labels_dir.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        ensure_self_test_input(images_dir)

    classes_cfg = load_yaml_map(Path(args.classes))
    prompts_cfg = load_yaml_map(Path(args.prompts))
    names, priority = parse_names_and_priority(classes_cfg)
    class_ids = sorted(names.keys())
    active_class_ids = parse_active_class_ids(args.active_class_ids, names)

    flat_prompts, prompt_to_class, class_prompt_counts = flatten_prompts(names, prompts_cfg, active_class_ids)
    if not flat_prompts:
        print("[ERROR] No valid prompts found after flattening prompt config")
        return 2

    print(f"[INFO] Loaded {len(class_ids)} classes and {len(flat_prompts)} flattened prompts")
    print(f"[INFO] Active prompt classes: {active_class_ids}")
    for class_id in class_ids:
        cname = names[class_id]
        print(f"[INFO] class[{class_id}]={cname}, prompts={class_prompt_counts.get(class_id, 0)}")

    images = collect_images(images_dir, args.max_images)
    if not images:
        print(f"[ERROR] No images found in {images_dir}")
        return 2

    predictor, pred_err = build_predictor(args)
    sam_available = predictor is not None
    if not sam_available:
        print(f"[WARN] {pred_err}")
        print("[WARN] Continuing in format-validation mode: empty labels will be written.")

    total_lines = 0
    total_instances = 0
    records: list[dict[str, Any]] = []

    for image_path in tqdm(images, desc="auto-label", unit="img"):
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        label_path = labels_dir / f"{image_path.stem}.txt"
        warnings: list[str] = []

        if img is None:
            warnings.append("Failed to read image")
            write_empty_label(label_path)
            records.append(
                {
                    "image": image_path.name,
                    "status": "read_failed",
                    "lines_written": 0,
                    "instances_merged": 0,
                    "warnings": warnings,
                }
            )
            continue

        h, w = img.shape[:2]
        class_masks = {cid: np.zeros((h, w), dtype=bool) for cid in class_ids}
        raw_instance_count = 0

        if sam_available:
            try:
                predictor.set_image(img)
                results_obj = predictor(text=flat_prompts)  # B approach: one multi-prompt call per image.
                results = iter_results(results_obj)
                extracted: list[tuple[np.ndarray, int]] = []
                for r in results:
                    extracted.extend(extract_instances_from_result(r, (h, w), warnings))

                raw_instance_count = len(extracted)
                for mask, prompt_idx in extracted:
                    class_id = prompt_to_class.get(int(prompt_idx))
                    if class_id is None:
                        warnings.append(f"Prompt index {prompt_idx} has no class mapping")
                        continue
                    if int(mask.sum()) < int(args.min_area):
                        continue
                    class_masks[class_id] |= mask
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"SAM inference failure: {type(exc).__name__}: {exc}")

        final_masks = resolve_overlap(class_masks, priority, class_ids)

        polygons: list[tuple[float, str]] = []
        for class_id in class_ids:
            polygons.extend(
                class_mask_to_polygons(
                    final_masks[class_id],
                    class_id,
                    w,
                    h,
                    args.min_area,
                    args.epsilon_ratio,
                )
            )

        polygons.sort(key=lambda x: (-x[0], x[1]))
        lines = [line for _, line in polygons]
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if preview_dir is not None:
            try:
                save_preview(img, final_masks, names, preview_dir / image_path.name)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Preview write failed: {type(exc).__name__}: {exc}")

        total_lines += len(lines)
        total_instances += raw_instance_count
        records.append(
            {
                "image": image_path.name,
                "status": "ok",
                "raw_instances": raw_instance_count,
                "lines_written": len(lines),
                "warnings": warnings,
            }
        )

    summary = {
        "images_total": len(images),
        "model": args.model,
        "sam_available": sam_available,
        "flattened_prompt_count": len(flat_prompts),
        "raw_instances_total": total_instances,
        "label_lines_total": total_lines,
        "active_class_ids": active_class_ids,
        "labels_dir": str(labels_dir),
        "preview_dir": str(preview_dir) if preview_dir else "",
    }

    print("[INFO] Annotation summary")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if args.log_json:
        payload = {
            "summary": summary,
            "records": records,
            "prompt_to_class": prompt_to_class,
            "class_names": names,
            "priority": priority,
        }
        log_path = Path(args.log_json)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[INFO] Wrote log JSON: {log_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
