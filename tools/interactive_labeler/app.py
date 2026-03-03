#!/usr/bin/env python3
"""Interactive SAM3 local labeler with point/negative-point/box prompts.

M32 additions:
- Copy previous frame labels (overwrite / append)
- Auto suggest positive/negative points from model prediction
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import yaml

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from io_utils import detect_images_dir, ensure_labels_dir, list_images, load_queue_items, update_done_csv
from sam3_backend import SAM3Backend
from yolo_poly import (
    CLASS_NAMES,
    append_mask_as_instance,
    choice_to_line_index,
    instance_choices,
    parse_label_lines,
    rasterize_instances,
    remove_last_line,
    remove_line_by_index,
)

PRIORITY = [1, 3, 2, 0]
CLASS_COLORS = {
    0: (60, 180, 75),
    1: (220, 80, 80),
    2: (235, 205, 50),
    3: (80, 120, 220),
}

_BACKEND_CACHE: dict[tuple[str, str], SAM3Backend] = {}
_SUGGEST_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_SEMANTIC_PREDICTOR_CACHE: dict[tuple[str, str], Any] = {}
_PROMPTS_CFG_CACHE: dict[str, dict[str, list[str]]] = {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive SAM3 point/box labeler for YOLO polygons")
    p.add_argument("--images_dir", default="", help="Input images_all directory (auto-detect when empty)")
    p.add_argument("--labels_dir", default="data/self_data/manual_labels/labels_all", help="Output labels_all directory")
    p.add_argument("--queue_file", default="", help="Optional queue file (one image filename or stem per line)")
    p.add_argument("--weights", default="weights/sam3.pt", help="SAM3 weight path")
    p.add_argument("--prompts_cfg", default="configs/prompts.yaml", help="Prompt config path for SAM3 text fallback")
    p.add_argument("--device", default="", help="Inference device override (e.g. 0,cpu)")

    p.add_argument("--suggest_pt", default="", help="Optional YOLO seg model for auto suggestion")
    p.add_argument("--suggest_conf", type=float, default=0.25)
    p.add_argument("--suggest_iou", type=float, default=0.45)
    p.add_argument("--suggest_max_det", type=int, default=10)

    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--self_test", action="store_true", help="Run one-shot self test then exit")
    p.add_argument("--self_test_out", default="data/self_data/manual_labels/self_test_tmp", help="Self-test output root")
    return p.parse_args()


def blank_state() -> dict[str, Any]:
    return {
        "images_dir": "",
        "labels_dir": "",
        "queue_file": "",
        "queue_source": "",
        "queue": [],
        "idx": 0,
        "pos_points": [],
        "neg_points": [],
        "suggest_pos_points": [],
        "suggest_neg_points": [],
        "suggest_source": "",
        "suggest_mask_ratio": 0.0,
        "box": None,
        "box_seed": [],
        "candidate_mask": None,
        "candidate_ratio": 0.0,
        "last_message": "",
    }


def _reset_candidate(s: dict[str, Any]) -> None:
    s["candidate_mask"] = None
    s["candidate_ratio"] = 0.0


def _reset_prompts(s: dict[str, Any]) -> None:
    s["pos_points"] = []
    s["neg_points"] = []
    s["box"] = None
    s["box_seed"] = []
    _reset_candidate(s)


def _clear_suggestions(s: dict[str, Any]) -> None:
    s["suggest_pos_points"] = []
    s["suggest_neg_points"] = []
    s["suggest_source"] = ""
    s["suggest_mask_ratio"] = 0.0


def _choose_device(device: str | None) -> str:
    if device and str(device).strip() != "":
        return str(device).strip()
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def _to_numpy(value: Any) -> np.ndarray | None:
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


def _get_nested(obj: Any, path: list[str]) -> Any:
    cur = obj
    for key in path:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(key)
        else:
            cur = getattr(cur, key, None)
    return cur


def _normalize_masks(arr: np.ndarray | None, image_shape: tuple[int, int]) -> np.ndarray | None:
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

    # Handle HWC stack format.
    if data.shape[0] == h and data.shape[1] == w:
        data = np.transpose(data, (2, 0, 1))

    if data.shape[1] != h or data.shape[2] != w:
        resized: list[np.ndarray] = []
        for i in range(data.shape[0]):
            m = cv2.resize(data[i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            resized.append(m)
        data = np.stack(resized, axis=0)

    return data > 0.5


def _normalize_ids(raw_ids: np.ndarray | None, n_masks: int) -> np.ndarray | None:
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


def _iter_results(results_obj: Any) -> list[Any]:
    if results_obj is None:
        return []
    if isinstance(results_obj, list):
        return results_obj
    if hasattr(results_obj, "__iter__") and not isinstance(results_obj, (np.ndarray, dict, str, bytes)):
        try:
            return list(results_obj)
        except Exception:  # noqa: BLE001
            pass
    return [results_obj]


def _extract_instances_from_semantic_result(result: Any, image_shape: tuple[int, int]) -> list[tuple[np.ndarray, int]]:
    mask_paths = [["masks", "data"], ["masks", "masks"], ["masks"], ["pred_masks"], ["mask"]]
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

    raw_masks: np.ndarray | None = None
    for p in mask_paths:
        raw_masks = _to_numpy(_get_nested(result, p))
        if raw_masks is not None:
            break
    if raw_masks is None:
        return []

    masks = _normalize_masks(raw_masks, image_shape)
    if masks is None or masks.size == 0:
        return []

    raw_ids: np.ndarray | None = None
    for p in cls_paths:
        raw_ids = _to_numpy(_get_nested(result, p))
        if raw_ids is not None:
            break

    ids = _normalize_ids(raw_ids, masks.shape[0])
    if ids is None:
        ids = np.zeros((masks.shape[0],), dtype=np.int32)

    out: list[tuple[np.ndarray, int]] = []
    for i in range(masks.shape[0]):
        out.append((masks[i].astype(bool), int(ids[i])))
    return out


def _load_prompt_cfg(prompts_cfg_path: str) -> dict[str, list[str]]:
    key = str(Path(prompts_cfg_path).resolve())
    if key in _PROMPTS_CFG_CACHE:
        return _PROMPTS_CFG_CACHE[key]

    out: dict[str, list[str]] = {}
    p = Path(prompts_cfg_path)
    if p.exists():
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, list):
                    vals = [str(x).strip() for x in v if str(x).strip()]
                else:
                    vals = [str(v).strip()] if str(v).strip() else []
                out[str(k)] = vals
    _PROMPTS_CFG_CACHE[key] = out
    return out


def _prompts_for_class(class_id: int, prompts_cfg_path: str) -> list[str]:
    class_name = CLASS_NAMES.get(int(class_id), f"class_{class_id}")
    cfg = _load_prompt_cfg(prompts_cfg_path)
    prompts = cfg.get(class_name, [])
    if prompts:
        return prompts
    # Keep a minimal fallback prompt set when config is absent.
    prompt_fallback = {
        0: ["drivable area", "road surface", "floor"],
        1: ["stairs", "stair steps", "staircase"],
        2: ["guardrail", "handrail", "railing"],
        3: ["wall", "solid obstacle", "barrier wall"],
    }
    return prompt_fallback.get(int(class_id), [class_name])


def _get_backend(weights: str, device: str) -> SAM3Backend:
    key = (str(Path(weights).resolve()), str(device or "").strip())
    if key not in _BACKEND_CACHE:
        _BACKEND_CACHE[key] = SAM3Backend(model_path=weights, device=device.strip() or None)
    return _BACKEND_CACHE[key]


def _get_suggest_model(suggest_pt: str, device: str) -> Any:
    key = (str(Path(suggest_pt).resolve()), str(device).strip())
    if key in _SUGGEST_MODEL_CACHE:
        return _SUGGEST_MODEL_CACHE[key]

    from ultralytics import YOLO

    model = YOLO(suggest_pt)
    _SUGGEST_MODEL_CACHE[key] = model
    return model


def _get_semantic_predictor(weights: str, device: str) -> Any:
    key = (str(Path(weights).resolve()), str(device).strip())
    if key in _SEMANTIC_PREDICTOR_CACHE:
        return _SEMANTIC_PREDICTOR_CACHE[key]

    from ultralytics.models.sam import SAM3SemanticPredictor

    overrides: dict[str, Any] = {"model": weights}
    if device:
        overrides["device"] = device

    constructors = [
        lambda: SAM3SemanticPredictor(overrides=overrides),
        lambda: SAM3SemanticPredictor(),
    ]
    last_err = "unknown"
    for ctor in constructors:
        try:
            predictor = ctor()
            if hasattr(predictor, "args"):
                predictor.args.model = weights
                if device:
                    predictor.args.device = device
                for k, v in {"save": False, "verbose": False, "show": False}.items():
                    if hasattr(predictor.args, k):
                        setattr(predictor.args, k, v)
            _SEMANTIC_PREDICTOR_CACHE[key] = predictor
            return predictor
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"

    raise RuntimeError(f"Failed to initialize SAM3 semantic predictor: {last_err}")


def _current_filename(s: dict[str, Any]) -> str:
    q = s.get("queue", [])
    if not q:
        return ""
    idx = int(np.clip(int(s.get("idx", 0)), 0, len(q) - 1))
    return str(q[idx])


def _current_image_path(s: dict[str, Any]) -> Path:
    fn = _current_filename(s)
    if not fn:
        return Path("")
    return Path(str(s.get("images_dir", ""))) / fn


def _current_label_path(s: dict[str, Any]) -> Path:
    img = _current_image_path(s)
    if not img.name:
        return Path("")
    return Path(str(s.get("labels_dir", ""))) / f"{img.stem}.txt"


def _prev_image_path(s: dict[str, Any]) -> Path | None:
    q = s.get("queue", [])
    if not q:
        return None
    idx = int(s.get("idx", 0))
    if idx <= 0:
        return None
    return Path(str(s.get("images_dir", ""))) / q[idx - 1]


def _prev_label_path(s: dict[str, Any]) -> Path | None:
    prev_img = _prev_image_path(s)
    if prev_img is None:
        return None
    return Path(str(s.get("labels_dir", ""))) / f"{prev_img.stem}.txt"


def _read_image_rgb(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resolve_overlap(masks: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    if not masks:
        return {}
    h, w = next(iter(masks.values())).shape[:2]
    canvas = np.full((h, w), -1, dtype=np.int16)
    ordered = [cid for cid in PRIORITY if cid in masks]
    for cid in masks:
        if cid not in ordered:
            ordered.append(cid)
    for cid in ordered:
        m = masks[cid].astype(bool)
        take = m & (canvas == -1)
        canvas[take] = cid
    return {cid: (canvas == cid) for cid in masks}


def _draw_points_and_box(vis: np.ndarray, s: dict[str, Any]) -> None:
    for x, y in s.get("pos_points", []):
        cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(x), int(y)), 9, (0, 255, 0), 2, cv2.LINE_AA)
    for x, y in s.get("neg_points", []):
        cv2.line(vis, (int(x) - 6, int(y) - 6), (int(x) + 6, int(y) + 6), (255, 60, 60), 2, cv2.LINE_AA)
        cv2.line(vis, (int(x) - 6, int(y) + 6), (int(x) + 6, int(y) - 6), (255, 60, 60), 2, cv2.LINE_AA)

    for x, y in s.get("suggest_pos_points", []):
        cv2.circle(vis, (int(x), int(y)), 4, (80, 255, 120), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(x), int(y)), 8, (255, 255, 255), 1, cv2.LINE_AA)
    for x, y in s.get("suggest_neg_points", []):
        cv2.circle(vis, (int(x), int(y)), 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.line(vis, (int(x) - 5, int(y) - 5), (int(x) + 5, int(y) + 5), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.line(vis, (int(x) - 5, int(y) + 5), (int(x) + 5, int(y) - 5), (255, 0, 0), 2, cv2.LINE_AA)

    box = s.get("box", None)
    if box is not None:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 165, 0), 2)
    seed = s.get("box_seed", [])
    if seed:
        x, y = seed[0]
        cv2.circle(vis, (int(x), int(y)), 5, (255, 165, 0), -1, cv2.LINE_AA)


def _render_view(s: dict[str, Any], current_class: int, show_top_half: bool) -> np.ndarray:
    img_path = _current_image_path(s)
    img = _read_image_rgb(img_path)
    if img is None:
        return np.zeros((480, 848, 3), dtype=np.uint8)

    h, w = img.shape[:2]
    vis = img.copy()

    label_path = _current_label_path(s)
    insts = parse_label_lines(label_path)
    masks = rasterize_instances(insts, h, w)
    masks = _resolve_overlap(masks)

    alpha = 0.34
    for cid in sorted(CLASS_NAMES):
        m = masks.get(cid)
        if m is None or not np.any(m):
            continue
        col = np.array(CLASS_COLORS[cid], dtype=np.float32)
        idx = m.astype(bool)
        vis[idx] = (vis[idx].astype(np.float32) * (1.0 - alpha) + col * alpha).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(vis, cnts, -1, CLASS_COLORS[cid], 1)

    cand = s.get("candidate_mask", None)
    if cand is not None and isinstance(cand, np.ndarray) and cand.shape[:2] == (h, w):
        cm = cand.astype(bool)
        if np.any(cm):
            col = np.array(CLASS_COLORS[int(current_class)], dtype=np.float32)
            vis[cm] = (vis[cm].astype(np.float32) * 0.40 + col * 0.60).astype(np.uint8)
            cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(vis, cnts, -1, (255, 255, 255), 2)

    if bool(show_top_half):
        y = h // 2
        cv2.line(vis, (0, y), (w - 1, y), (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(vis, "top-half", (8, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1)

    _draw_points_and_box(vis, s)

    legend_h = 30 + 20 * len(CLASS_NAMES)
    ov = vis.copy()
    cv2.rectangle(ov, (8, 8), (430, 8 + legend_h), (24, 24, 24), -1)
    vis = cv2.addWeighted(ov, 0.42, vis, 0.58, 0.0)
    cv2.rectangle(vis, (8, 8), (430, 8 + legend_h), (210, 210, 210), 1)
    cv2.putText(vis, "Legend (labels + prompts + suggestions)", (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)

    total = float(h * w)
    ratios: dict[int, float] = {}
    for i, cid in enumerate(sorted(CLASS_NAMES)):
        m = masks.get(cid)
        px = int(m.sum()) if m is not None else 0
        ratios[cid] = float(px / max(1.0, total))
        y = 50 + i * 20
        cv2.rectangle(vis, (16, y - 10), (30, y + 3), CLASS_COLORS[cid], -1)
        cv2.putText(
            vis,
            f"{cid} {CLASS_NAMES[cid]} {ratios[cid] * 100:.1f}%",
            (36, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    return vis


def _build_info(s: dict[str, Any]) -> str:
    queue = s.get("queue", [])
    if not queue:
        return "No images loaded."

    idx = int(np.clip(int(s.get("idx", 0)), 0, len(queue) - 1))
    fn = _current_filename(s)
    lp = _current_label_path(s)
    inst_n = len(parse_label_lines(lp))
    msg = str(s.get("last_message", "")).strip()
    cand_ratio = float(s.get("candidate_ratio", 0.0))
    pos_n = len(s.get("pos_points", []))
    neg_n = len(s.get("neg_points", []))
    sug_pos_n = len(s.get("suggest_pos_points", []))
    sug_neg_n = len(s.get("suggest_neg_points", []))
    has_box = int(s.get("box", None) is not None)
    sug_src = str(s.get("suggest_source", "") or "-")
    sug_ratio = float(s.get("suggest_mask_ratio", 0.0))

    lines = [
        f"**Image**: `{idx + 1}/{len(queue)}` `{fn}`",
        f"**Queue source**: `{s.get('queue_source', '')}`",
        f"**Labels**: `{lp}` (instances={inst_n})",
        f"**Prompts**: pos={pos_n}, neg={neg_n}, box={has_box}",
        f"**Suggestions**: pos={sug_pos_n}, neg={sug_neg_n}, source={sug_src}, mask_ratio={sug_ratio:.4f}",
        f"**Candidate mask ratio**: `{cand_ratio:.4f}`",
    ]
    if msg:
        lines.append(f"**Status**: {msg}")
    return "\n\n".join(lines)


def _dropdown_update(s: dict[str, Any]) -> dict[str, Any]:
    lp = _current_label_path(s)
    choices = instance_choices(lp)
    value = choices[0] if choices else None
    return gr.update(choices=choices, value=value)


def _prepare_state(images_dir: str, labels_dir: str, queue_file: str) -> dict[str, Any]:
    try:
        resolved_images, source = detect_images_dir(images_dir.strip())
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Failed to resolve images_dir: {exc}") from exc

    out_labels = ensure_labels_dir(labels_dir.strip())
    queue, qsrc = load_queue_items(resolved_images, queue_file.strip())
    s = blank_state()
    s["images_dir"] = str(resolved_images)
    s["labels_dir"] = str(out_labels)
    s["queue_file"] = queue_file.strip()
    s["queue_source"] = f"{source}; {qsrc}"
    s["queue"] = queue
    s["idx"] = 0
    s["last_message"] = "Dataset loaded"
    return s


def _refresh_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    img = _render_view(s2, int(cls_id), bool(show_top_half))
    return img, _build_info(s2), _dropdown_update(s2), s2.get("last_message", ""), s2


def _load_action(images_dir: str, labels_dir: str, queue_file: str, cls_id: int, show_top_half: bool):
    try:
        s = _prepare_state(images_dir, labels_dir, queue_file)
    except Exception as exc:  # noqa: BLE001
        s = blank_state()
        s["last_message"] = str(exc)
        img = np.zeros((480, 848, 3), dtype=np.uint8)
        return (
            images_dir,
            labels_dir,
            queue_file,
            img,
            _build_info(s),
            _dropdown_update(s),
            s.get("last_message", ""),
            s,
        )

    img = _render_view(s, int(cls_id), bool(show_top_half))
    return (
        s["images_dir"],
        s["labels_dir"],
        s["queue_file"],
        img,
        _build_info(s),
        _dropdown_update(s),
        s.get("last_message", ""),
        s,
    )


def _image_click_action(s: dict[str, Any], mode: str, cls_id: int, show_top_half: bool, evt: gr.SelectData):
    s2 = copy.deepcopy(s) if s else blank_state()
    if not s2.get("queue", []):
        s2["last_message"] = "No queue loaded"
        return _refresh_action(s2, cls_id, show_top_half)

    idx = getattr(evt, "index", None)
    if not isinstance(idx, (tuple, list)) or len(idx) < 2:
        s2["last_message"] = "Invalid click event"
        return _refresh_action(s2, cls_id, show_top_half)

    x = int(idx[0])
    y = int(idx[1])
    img = _read_image_rgb(_current_image_path(s2))
    if img is None:
        s2["last_message"] = "Failed to read image"
        return _refresh_action(s2, cls_id, show_top_half)

    h, w = img.shape[:2]
    x = int(np.clip(x, 0, w - 1))
    y = int(np.clip(y, 0, h - 1))

    if mode == "Add Positive Point":
        s2["pos_points"].append((x, y))
        _reset_candidate(s2)
        s2["last_message"] = f"Added positive point ({x},{y})"
    elif mode == "Add Negative Point":
        s2["neg_points"].append((x, y))
        _reset_candidate(s2)
        s2["last_message"] = f"Added negative point ({x},{y})"
    else:  # Draw Box
        seed = s2.get("box_seed", [])
        if len(seed) == 0:
            s2["box_seed"] = [(x, y)]
            s2["box"] = None
            _reset_candidate(s2)
            s2["last_message"] = f"Box start ({x},{y})"
        else:
            x1, y1 = seed[0]
            xa, xb = sorted([int(x1), int(x)])
            ya, yb = sorted([int(y1), int(y)])
            if xb - xa < 2 or yb - ya < 2:
                s2["last_message"] = "Box too small, click again"
                s2["box_seed"] = [(x, y)]
            else:
                s2["box"] = (xa, ya, xb, yb)
                s2["box_seed"] = []
                _reset_candidate(s2)
                s2["last_message"] = f"Box ready ({xa},{ya})-({xb},{yb})"

    return _refresh_action(s2, cls_id, show_top_half)


def _clear_prompts_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    _reset_prompts(s2)
    s2["last_message"] = "Prompts cleared"
    return _refresh_action(s2, cls_id, show_top_half)


def _clear_suggestions_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    _clear_suggestions(s2)
    s2["last_message"] = "Suggestions cleared"
    return _refresh_action(s2, cls_id, show_top_half)


def _run_sam_action(
    s: dict[str, Any],
    cls_id: int,
    show_top_half: bool,
    threshold: float,
    weights: str,
    device: str,
):
    s2 = copy.deepcopy(s) if s else blank_state()
    if not s2.get("queue", []):
        s2["last_message"] = "No queue loaded"
        return _refresh_action(s2, cls_id, show_top_half)

    img = _read_image_rgb(_current_image_path(s2))
    if img is None:
        s2["last_message"] = "Failed to read image"
        return _refresh_action(s2, cls_id, show_top_half)

    try:
        backend = _get_backend(weights, device)
    except Exception as exc:  # noqa: BLE001
        s2["last_message"] = f"SAM3 init failed: {exc}"
        return _refresh_action(s2, cls_id, show_top_half)

    res = backend.predict_mask(
        image=img,
        pos_points=[tuple(p) for p in s2.get("pos_points", [])],
        neg_points=[tuple(p) for p in s2.get("neg_points", [])],
        box_xyxy=tuple(s2["box"]) if s2.get("box", None) is not None else None,
        threshold=float(threshold),
    )
    if res.mask is None:
        s2["candidate_mask"] = None
        s2["candidate_ratio"] = 0.0
        s2["last_message"] = res.message
    else:
        cm = (res.mask.astype(np.uint8) > 0).astype(np.uint8)
        s2["candidate_mask"] = cm
        s2["candidate_ratio"] = float(cm.sum() / max(1, cm.shape[0] * cm.shape[1]))
        s2["last_message"] = res.message

    return _refresh_action(s2, cls_id, show_top_half)


def _accept_action(
    s: dict[str, Any],
    cls_id: int,
    show_top_half: bool,
    min_area: int,
    epsilon_ratio: float,
):
    s2 = copy.deepcopy(s) if s else blank_state()
    mask = s2.get("candidate_mask", None)
    if mask is None:
        s2["last_message"] = "No candidate mask. Run SAM3 first."
        return _refresh_action(s2, cls_id, show_top_half)

    img = _read_image_rgb(_current_image_path(s2))
    if img is None:
        s2["last_message"] = "Failed to read image"
        return _refresh_action(s2, cls_id, show_top_half)
    h, w = img.shape[:2]

    lp = _current_label_path(s2)
    n_add = append_mask_as_instance(
        label_path=lp,
        mask=mask,
        class_id=int(cls_id),
        width=w,
        height=h,
        min_area=int(min_area),
        epsilon_ratio=float(epsilon_ratio),
    )
    if n_add <= 0:
        s2["last_message"] = "Mask rejected (area too small or invalid polygon)"
    else:
        _reset_prompts(s2)
        s2["last_message"] = f"Saved {n_add} polygon instance(s) -> {lp.name}"

    return _refresh_action(s2, cls_id, show_top_half)


def _undo_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    lp = _current_label_path(s2)
    ok = remove_last_line(lp)
    s2["last_message"] = "Undo success (removed last line)" if ok else "Undo skipped (no label line)"
    return _refresh_action(s2, cls_id, show_top_half)


def _delete_selected_action(s: dict[str, Any], selected_item: str, cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    lp = _current_label_path(s2)
    line_idx = choice_to_line_index(selected_item or "")
    if line_idx is None:
        s2["last_message"] = "Delete skipped (no valid instance selected)"
        return _refresh_action(s2, cls_id, show_top_half)
    ok = remove_line_by_index(lp, int(line_idx))
    s2["last_message"] = f"Deleted label line {line_idx}" if ok else f"Delete failed for line {line_idx}"
    return _refresh_action(s2, cls_id, show_top_half)


def _nav_action(s: dict[str, Any], direction: int, cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    q = s2.get("queue", [])
    if not q:
        s2["last_message"] = "No queue loaded"
        return _refresh_action(s2, cls_id, show_top_half)

    n = len(q)
    idx = int(np.clip(int(s2.get("idx", 0)) + int(direction), 0, n - 1))
    s2["idx"] = idx
    _reset_prompts(s2)
    _clear_suggestions(s2)
    s2["last_message"] = f"Moved to {idx + 1}/{n}"
    return _refresh_action(s2, cls_id, show_top_half)


def _mark_action(s: dict[str, Any], status: str, note: str, cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    fn = _current_filename(s2)
    if not fn:
        s2["last_message"] = "No image selected"
        return _refresh_action(s2, cls_id, show_top_half)

    csv_path = update_done_csv(s2.get("labels_dir", ""), filename=fn, status=status, note=note or "")
    q = s2.get("queue", [])
    if q:
        s2["idx"] = int(np.clip(int(s2.get("idx", 0)) + 1, 0, len(q) - 1))
    _reset_prompts(s2)
    _clear_suggestions(s2)
    s2["last_message"] = f"Marked {status} -> {csv_path}"
    return _refresh_action(s2, cls_id, show_top_half)


def _read_clean_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [ln.strip() for ln in lines if ln.strip()]
    path.write_text("\n".join(clean) + ("\n" if clean else ""), encoding="utf-8")


def _copy_prev_labels_impl(s: dict[str, Any], mode: str, force_overwrite: bool) -> tuple[bool, str]:
    prev_lp = _prev_label_path(s)
    if prev_lp is None:
        return False, "No previous frame in queue"
    if not prev_lp.exists():
        return False, "No prev label found"

    prev_lines = _read_clean_lines(prev_lp)
    if not prev_lines:
        return False, "Prev label is empty"

    cur_lp = _current_label_path(s)
    if not cur_lp.name:
        return False, "No current image"

    if mode == "overwrite":
        cur_lines = _read_clean_lines(cur_lp)
        if cur_lines and not bool(force_overwrite):
            return False, "Current label exists. Enable force overwrite then retry"
        _write_lines(cur_lp, prev_lines)
        return True, f"Copied prev labels -> current (overwrite), lines={len(prev_lines)}"

    # append
    cur_lines = _read_clean_lines(cur_lp)
    merged = list(cur_lines)
    existing = set(cur_lines)
    added = 0
    for ln in prev_lines:
        if ln in existing:
            continue
        merged.append(ln)
        existing.add(ln)
        added += 1
    _write_lines(cur_lp, merged)
    return True, f"Copied prev labels -> current (append), added={added}, total={len(merged)}"


def _copy_prev_overwrite_action(s: dict[str, Any], force_overwrite: bool, cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    ok, msg = _copy_prev_labels_impl(s2, mode="overwrite", force_overwrite=bool(force_overwrite))
    _reset_candidate(s2)
    s2["last_message"] = msg if ok else msg
    return _refresh_action(s2, cls_id, show_top_half)


def _copy_prev_append_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    ok, msg = _copy_prev_labels_impl(s2, mode="append", force_overwrite=False)
    _reset_candidate(s2)
    s2["last_message"] = msg if ok else msg
    return _refresh_action(s2, cls_id, show_top_half)


def _union_mask_of_class(result: Any, class_id: int, shape: tuple[int, int]) -> np.ndarray | None:
    h, w = shape
    masks_obj = getattr(result, "masks", None)
    boxes_obj = getattr(result, "boxes", None)
    if masks_obj is None or getattr(masks_obj, "data", None) is None:
        return None

    masks = _to_numpy(getattr(masks_obj, "data", None))
    if masks is None:
        return None
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim != 3 or masks.shape[0] == 0:
        return None

    cls_arr = _to_numpy(getattr(boxes_obj, "cls", None) if boxes_obj is not None else None)
    if cls_arr is None or cls_arr.size == 0:
        return None
    cls_arr = cls_arr.reshape(-1)
    n = min(masks.shape[0], cls_arr.size)
    union = np.zeros((h, w), dtype=bool)

    for i in range(n):
        cid = int(float(cls_arr[i]))
        if cid != int(class_id):
            continue
        m = masks[i]
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        union |= m > 0.5

    if not np.any(union):
        return None
    return union


def _suggest_mask_from_pt(
    image_rgb: np.ndarray,
    class_id: int,
    suggest_pt: str,
    suggest_conf: float,
    suggest_iou: float,
    suggest_max_det: int,
    device: str,
) -> tuple[np.ndarray | None, str]:
    if not suggest_pt:
        return None, "suggest_pt not set"

    pt_path = Path(suggest_pt)
    if not pt_path.exists():
        return None, f"suggest_pt not found: {pt_path}"

    try:
        model = _get_suggest_model(str(pt_path), device)
    except Exception as exc:  # noqa: BLE001
        return None, f"suggest_pt init failed: {exc}"

    try:
        res_list = model.predict(
            source=image_rgb,
            conf=float(suggest_conf),
            iou=float(suggest_iou),
            max_det=int(suggest_max_det),
            device=device,
            verbose=False,
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"suggest_pt inference failed: {exc}"

    if not res_list:
        return None, "suggest_pt returned empty results"

    h, w = image_rgb.shape[:2]
    mask = _union_mask_of_class(res_list[0], int(class_id), (h, w))
    if mask is None or not np.any(mask):
        return None, "suggest_pt has no mask for selected class"
    return mask.astype(bool), f"suggest_pt:{pt_path.name}"


def _suggest_mask_from_semantic_fallback(
    image_rgb: np.ndarray,
    class_id: int,
    weights: str,
    prompts_cfg: str,
    device: str,
) -> tuple[np.ndarray | None, str]:
    prompts = _prompts_for_class(int(class_id), prompts_cfg)
    if not prompts:
        return None, "SAM3 fallback prompts empty"

    try:
        predictor = _get_semantic_predictor(weights, device)
    except Exception as exc:  # noqa: BLE001
        return None, f"SAM3 semantic init failed: {exc}"

    # Semantic predictor path in existing scripts uses BGR image.
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    try:
        predictor.set_image(img_bgr)
        try:
            results_obj = predictor(text=prompts, verbose=False)
        except TypeError:
            results_obj = predictor(text=prompts)
    except Exception as exc:  # noqa: BLE001
        return None, f"SAM3 semantic inference failed: {exc}"

    union = np.zeros((h, w), dtype=bool)
    accepted_ids = set(range(len(prompts)))
    for r in _iter_results(results_obj):
        extracted = _extract_instances_from_semantic_result(r, (h, w))
        if not extracted:
            continue
        for mask, pid in extracted:
            if pid not in accepted_ids and accepted_ids:
                # If pid is out-of-range, keep going; some outputs may not map reliably.
                continue
            union |= mask.astype(bool)

    if not np.any(union):
        # If prompt ids were not mapped, try permissive union of all masks.
        for r in _iter_results(results_obj):
            extracted = _extract_instances_from_semantic_result(r, (h, w))
            for mask, _ in extracted:
                union |= mask.astype(bool)

    if not np.any(union):
        return None, "SAM3 fallback returned no mask"

    src = f"sam3_fallback:{CLASS_NAMES.get(int(class_id), class_id)}"
    return union.astype(bool), src


def _connected_components(mask: np.ndarray) -> list[dict[str, Any]]:
    m = (mask.astype(np.uint8) > 0).astype(np.uint8)
    if m.max() == 0:
        return []
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps: list[dict[str, Any]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = int(round(float(cents[i][0])))
        cy = int(round(float(cents[i][1])))
        comps.append(
            {
                "idx": i,
                "area": area,
                "bbox": (x, y, w, h),
                "centroid": (cx, cy),
                "mask": (lbl == i),
            }
        )
    comps.sort(key=lambda c: c["area"], reverse=True)
    return comps


def _sample_points_from_bool(mask: np.ndarray, n: int) -> list[tuple[int, int]]:
    if n <= 0:
        return []
    ys, xs = np.where(mask.astype(bool))
    if ys.size == 0:
        return []
    if ys.size <= n:
        return [(int(x), int(y)) for y, x in zip(ys.tolist(), xs.tolist())]

    idxs = np.linspace(0, ys.size - 1, num=n, dtype=int)
    return [(int(xs[i]), int(ys[i])) for i in idxs.tolist()]


def _dedup_points(points: list[tuple[int, int]], max_n: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for x, y in points:
        p = (int(x), int(y))
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
        if len(out) >= int(max_n):
            break
    return out


def _generate_suggestion_points(
    pred_mask: np.ndarray,
    existing_masks: dict[int, np.ndarray],
    class_id: int,
    max_pos: int = 5,
    max_neg: int = 8,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    m = pred_mask.astype(bool)
    if not np.any(m):
        return [], []

    h, w = m.shape[:2]
    comps = _connected_components(m)

    pos: list[tuple[int, int]] = []
    for c in comps[:3]:
        pos.append(tuple(c["centroid"]))

    if len(pos) < min(max_pos, 3):
        # Fill from mask samples if connected components are too few.
        pos.extend(_sample_points_from_bool(m, min(max_pos, 3) - len(pos)))

    # Negative points from conflicts with already saved non-target classes.
    other_union = np.zeros((h, w), dtype=bool)
    for cid, mk in existing_masks.items():
        if int(cid) == int(class_id):
            continue
        other_union |= mk.astype(bool)
    conflict = m & other_union

    neg: list[tuple[int, int]] = []
    for c in _connected_components(conflict)[:3]:
        neg.append(tuple(c["centroid"]))

    # Negative points from ring around mask boundary.
    m_u8 = (m.astype(np.uint8) * 255)
    x, y, bw, bh = cv2.boundingRect(m_u8)
    if bw > 0 and bh > 0:
        k = max(5, int(round(0.02 * float(max(h, w)))))
        if k % 2 == 0:
            k += 1
        kernel = np.ones((k, k), dtype=np.uint8)
        dil = cv2.dilate(m.astype(np.uint8), kernel, iterations=1).astype(bool)
        ring = dil & (~m)

        pad = max(4, int(round(0.05 * max(bw, bh))))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        local = np.zeros_like(ring)
        local[y0:y1, x0:x1] = ring[y0:y1, x0:x1]

        n_ring = max(3, min(5, max_neg - len(neg)))
        neg.extend(_sample_points_from_bool(local, n_ring))

    pos = _dedup_points(pos, max_pos)
    neg = _dedup_points(neg, max_neg)
    return pos, neg


def _suggest_points_action(
    s: dict[str, Any],
    cls_id: int,
    show_top_half: bool,
    suggest_pt: str,
    suggest_conf: float,
    suggest_iou: float,
    suggest_max_det: int,
    weights: str,
    prompts_cfg: str,
    device_override: str,
):
    s2 = copy.deepcopy(s) if s else blank_state()
    if not s2.get("queue", []):
        s2["last_message"] = "No queue loaded"
        return _refresh_action(s2, cls_id, show_top_half)

    img = _read_image_rgb(_current_image_path(s2))
    if img is None:
        s2["last_message"] = "Failed to read image"
        return _refresh_action(s2, cls_id, show_top_half)

    _clear_suggestions(s2)

    device = _choose_device(device_override)
    mask: np.ndarray | None = None
    src = ""
    msg_list: list[str] = []

    if suggest_pt:
        mask, src_msg = _suggest_mask_from_pt(
            image_rgb=img,
            class_id=int(cls_id),
            suggest_pt=suggest_pt,
            suggest_conf=float(suggest_conf),
            suggest_iou=float(suggest_iou),
            suggest_max_det=int(suggest_max_det),
            device=device,
        )
        if mask is not None and np.any(mask):
            src = src_msg
        else:
            msg_list.append(src_msg)

    if mask is None or not np.any(mask):
        mask_fb, src_fb = _suggest_mask_from_semantic_fallback(
            image_rgb=img,
            class_id=int(cls_id),
            weights=weights,
            prompts_cfg=prompts_cfg,
            device=device,
        )
        if mask_fb is not None and np.any(mask_fb):
            mask = mask_fb
            src = src_fb
        else:
            msg_list.append(src_fb)

    if mask is None or not np.any(mask):
        s2["last_message"] = "No suggestion from model"
        if msg_list:
            s2["last_message"] += " | " + " ; ".join(msg_list[-2:])
        return _refresh_action(s2, cls_id, show_top_half)

    h, w = img.shape[:2]
    lp = _current_label_path(s2)
    insts = parse_label_lines(lp)
    existing_masks = rasterize_instances(insts, h, w)

    pos, neg = _generate_suggestion_points(mask, existing_masks, int(cls_id), max_pos=5, max_neg=8)
    s2["suggest_pos_points"] = pos
    s2["suggest_neg_points"] = neg
    s2["suggest_source"] = src
    s2["suggest_mask_ratio"] = float(mask.sum() / max(1, h * w))
    s2["last_message"] = f"Suggestions ready: pos={len(pos)} neg={len(neg)} source={src}"

    return _refresh_action(s2, cls_id, show_top_half)


def _apply_suggestions_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()

    sug_pos = [tuple(p) for p in s2.get("suggest_pos_points", [])]
    sug_neg = [tuple(p) for p in s2.get("suggest_neg_points", [])]
    if not sug_pos and not sug_neg:
        s2["last_message"] = "No suggestions to apply"
        return _refresh_action(s2, cls_id, show_top_half)

    pos = [tuple(p) for p in s2.get("pos_points", [])]
    neg = [tuple(p) for p in s2.get("neg_points", [])]

    merged_pos = _dedup_points(pos + sug_pos, max_n=64)
    merged_neg = _dedup_points(neg + sug_neg, max_n=64)

    s2["pos_points"] = merged_pos
    s2["neg_points"] = merged_neg
    _reset_candidate(s2)
    s2["last_message"] = f"Applied suggestions to prompts: +{len(sug_pos)} pos, +{len(sug_neg)} neg"
    return _refresh_action(s2, cls_id, show_top_half)


def run_self_test(args: argparse.Namespace) -> int:
    print("[SELF_TEST] starting")

    try:
        images_dir, src = detect_images_dir(args.images_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[SELF_TEST][ERROR] images_dir detect failed: {exc}")
        return 2

    imgs = list_images(images_dir)
    if len(imgs) < 2:
        print(f"[SELF_TEST][ERROR] need at least 2 images for copy-prev test, found={len(imgs)}")
        return 2

    first = imgs[0]
    second = imgs[1]

    img1 = _read_image_rgb(first)
    if img1 is None:
        print(f"[SELF_TEST][ERROR] failed to read first image: {first}")
        return 2

    h1, w1 = img1.shape[:2]
    box = (int(0.15 * w1), int(0.45 * h1), int(0.85 * w1), int(0.95 * h1))

    try:
        backend = SAM3Backend(model_path=args.weights, device=args.device.strip() or None)
    except Exception as exc:  # noqa: BLE001
        print(f"[SELF_TEST][ERROR] SAM3 init failed: {exc}")
        return 2

    res = backend.predict_mask(image=img1, box_xyxy=box, threshold=0.5)
    if res.mask is None:
        print(f"[SELF_TEST][ERROR] SAM3 no mask: {res.message}")
        return 2

    out_root = Path(args.self_test_out)
    labels_dir = out_root / "labels_all"
    overlays_dir = out_root / "overlays_all"
    labels_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    lp1 = labels_dir / f"{first.stem}.txt"
    lp2 = labels_dir / f"{second.stem}.txt"
    if lp1.exists():
        lp1.unlink()
    if lp2.exists():
        lp2.unlink()

    n = append_mask_as_instance(
        label_path=lp1,
        mask=res.mask,
        class_id=0,
        width=w1,
        height=h1,
        min_area=300,
        epsilon_ratio=0.002,
    )
    if n <= 0:
        print("[SELF_TEST][ERROR] polygon export failed")
        return 2

    overlay1 = overlays_dir / f"{first.stem}.jpg"
    cmd = [
        sys.executable,
        "scripts/visualize_labels.py",
        "--image",
        str(first),
        "--label",
        str(lp1),
        "--out",
        str(overlay1),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[SELF_TEST][ERROR] visualize_labels failed")
        print(proc.stdout)
        print(proc.stderr)
        return 2

    state = blank_state()
    state["images_dir"] = str(images_dir)
    state["labels_dir"] = str(labels_dir)
    state["queue"] = [first.name, second.name]
    state["idx"] = 1

    ok, copy_msg = _copy_prev_labels_impl(state, mode="overwrite", force_overwrite=True)
    if not ok:
        print(f"[SELF_TEST][ERROR] copy-prev failed: {copy_msg}")
        return 2

    if not lp2.exists() or not _read_clean_lines(lp2):
        print("[SELF_TEST][ERROR] second label missing after copy-prev")
        return 2

    print(f"[SELF_TEST] images_dir: {images_dir} ({src})")
    print(f"[SELF_TEST] image1: {first.name}")
    print(f"[SELF_TEST] image2: {second.name}")
    print(f"[SELF_TEST] label1: {lp1}")
    print(f"[SELF_TEST] label2: {lp2}")
    print(f"[SELF_TEST] overlay1: {overlay1}")
    print(f"[SELF_TEST] backend_device: {backend.device}")
    print(f"[SELF_TEST] mask: {res.message}")
    print(f"[SELF_TEST] copy_prev: {copy_msg}")

    if args.suggest_pt:
        img2 = _read_image_rgb(second)
        if img2 is None:
            print("[SELF_TEST][ERROR] failed to read second image for suggest test")
            return 2

        device = _choose_device(args.device)
        mask, msg = _suggest_mask_from_pt(
            image_rgb=img2,
            class_id=1,
            suggest_pt=args.suggest_pt,
            suggest_conf=float(args.suggest_conf),
            suggest_iou=float(args.suggest_iou),
            suggest_max_det=int(args.suggest_max_det),
            device=device,
        )
        if mask is None:
            print(f"[SELF_TEST] suggest_pt: no mask ({msg})")
        else:
            existing_masks = rasterize_instances(parse_label_lines(lp2), img2.shape[0], img2.shape[1])
            pos, neg = _generate_suggestion_points(mask, existing_masks, class_id=1, max_pos=5, max_neg=8)
            print(f"[SELF_TEST] suggest_pt: {Path(args.suggest_pt).name}, pos={len(pos)}, neg={len(neg)}")

    print("[SELF_TEST] success")
    return 0


def build_demo(
    default_images_dir: str,
    default_labels_dir: str,
    default_queue_file: str,
    weights: str,
    prompts_cfg: str,
    device: str,
    suggest_pt: str,
    suggest_conf: float,
    suggest_iou: float,
    suggest_max_det: int,
) -> gr.Blocks:
    with gr.Blocks(title="Interactive SAM3 Labeler") as demo:
        gr.Markdown(
            "# Interactive SAM3 Labeler\n"
            "Click image for points, use two clicks for a box (Draw Box mode), run SAM3, then Accept to save YOLO polygons."
        )

        state = gr.State(blank_state())

        with gr.Row():
            with gr.Column(scale=3):
                image = gr.Image(label="Image / Labels / Candidate", type="numpy", interactive=True)
            with gr.Column(scale=2):
                images_dir = gr.Textbox(label="images_dir", value=default_images_dir)
                labels_dir = gr.Textbox(label="labels_dir", value=default_labels_dir)
                queue_file = gr.Textbox(label="queue_file", value=default_queue_file)
                load_btn = gr.Button("Load / Reload Queue", variant="primary")

                info = gr.Markdown("Waiting for load...")

                cls = gr.Dropdown(
                    label="Current Class",
                    choices=[(f"{cid} {name}", cid) for cid, name in CLASS_NAMES.items()],
                    value=1,
                )
                mode = gr.Radio(
                    label="Prompt Mode",
                    choices=["Add Positive Point", "Add Negative Point", "Draw Box"],
                    value="Add Positive Point",
                )
                show_top_half = gr.Checkbox(label="Show top-half split line", value=True)

                with gr.Row():
                    clear_btn = gr.Button("Clear Prompts")
                    run_btn = gr.Button("Run SAM3 (generate mask)", variant="primary")

                with gr.Row():
                    accept_btn = gr.Button("Accept Mask -> Save Instance", variant="primary")
                    undo_btn = gr.Button("Undo Last Saved Instance")

                instance_pick = gr.Dropdown(label="Delete specific instance", choices=[], value=None)
                del_btn = gr.Button("Delete Selected Instance")

                with gr.Row():
                    prev_btn = gr.Button("Prev")
                    next_btn = gr.Button("Next")

                force_overwrite = gr.Checkbox(label="Force overwrite current label (for Copy Prev overwrite)", value=False)
                with gr.Row():
                    copy_prev_overwrite_btn = gr.Button("Copy Prev Labels (overwrite)")
                    copy_prev_append_btn = gr.Button("Copy Prev Labels (append)")

                gr.Markdown("### Auto Suggest Points")
                suggest_model_view = gr.Textbox(
                    label="suggest_pt model",
                    value=suggest_pt if suggest_pt else "<none: fallback to SAM3 semantic prompts>",
                    interactive=False,
                )
                with gr.Row():
                    suggest_btn = gr.Button("Suggest Points")
                    apply_suggest_btn = gr.Button("Apply Suggestions to Prompts")
                    clear_suggest_btn = gr.Button("Clear Suggestions")

                note = gr.Textbox(label="Note (for done.csv)", value="")
                with gr.Row():
                    done_btn = gr.Button("Mark Done")
                    skip_btn = gr.Button("Mark Skip")

                threshold = gr.Slider(label="mask threshold", minimum=0.05, maximum=0.95, step=0.01, value=0.5)
                min_area = gr.Slider(label="min_area", minimum=20, maximum=5000, step=10, value=300)
                epsilon_ratio = gr.Slider(label="epsilon_ratio", minimum=0.0005, maximum=0.03, step=0.0005, value=0.002)

                status = gr.Textbox(label="Status", value="", interactive=False)

        load_inputs = [images_dir, labels_dir, queue_file, cls, show_top_half]
        load_outputs = [images_dir, labels_dir, queue_file, image, info, instance_pick, status, state]

        demo.load(_load_action, inputs=load_inputs, outputs=load_outputs)
        load_btn.click(_load_action, inputs=load_inputs, outputs=load_outputs)

        image.select(
            _image_click_action,
            inputs=[state, mode, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        clear_btn.click(
            _clear_prompts_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        run_btn.click(
            lambda s, c, t, thr: _run_sam_action(s, c, t, thr, weights, device),
            inputs=[state, cls, show_top_half, threshold],
            outputs=[image, info, instance_pick, status, state],
        )

        accept_btn.click(
            _accept_action,
            inputs=[state, cls, show_top_half, min_area, epsilon_ratio],
            outputs=[image, info, instance_pick, status, state],
        )
        undo_btn.click(
            _undo_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        del_btn.click(
            _delete_selected_action,
            inputs=[state, instance_pick, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        prev_btn.click(
            lambda s, c, t: _nav_action(s, -1, c, t),
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        next_btn.click(
            lambda s, c, t: _nav_action(s, +1, c, t),
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        copy_prev_overwrite_btn.click(
            _copy_prev_overwrite_action,
            inputs=[state, force_overwrite, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        copy_prev_append_btn.click(
            _copy_prev_append_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        suggest_btn.click(
            lambda s, c, t: _suggest_points_action(
                s=s,
                cls_id=c,
                show_top_half=t,
                suggest_pt=suggest_pt,
                suggest_conf=suggest_conf,
                suggest_iou=suggest_iou,
                suggest_max_det=suggest_max_det,
                weights=weights,
                prompts_cfg=prompts_cfg,
                device_override=device,
            ),
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        apply_suggest_btn.click(
            _apply_suggestions_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        clear_suggest_btn.click(
            _clear_suggestions_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        done_btn.click(
            lambda s, n, c, t: _mark_action(s, "done", n, c, t),
            inputs=[state, note, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )
        skip_btn.click(
            lambda s, n, c, t: _mark_action(s, "skip", n, c, t),
            inputs=[state, note, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

        cls.change(_refresh_action, inputs=[state, cls, show_top_half], outputs=[image, info, instance_pick, status, state])
        show_top_half.change(
            _refresh_action,
            inputs=[state, cls, show_top_half],
            outputs=[image, info, instance_pick, status, state],
        )

    return demo


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test(args)

    if not Path(args.weights).exists():
        print(f"[ERROR] SAM3 weights not found: {args.weights}")
        return 2

    try:
        resolved_images, src = detect_images_dir(args.images_dir)
    except Exception as exc:  # noqa: BLE001
        resolved_images = Path(args.images_dir) if args.images_dir else Path(".")
        src = f"manual_unresolved:{exc}"

    labels_dir = ensure_labels_dir(args.labels_dir)

    print(f"[INFO] images_dir: {resolved_images} ({src})")
    print(f"[INFO] labels_dir: {labels_dir}")
    print(f"[INFO] queue_file: {args.queue_file or '<none>'}")
    print(f"[INFO] sam3_weights: {args.weights}")
    print(f"[INFO] prompts_cfg: {args.prompts_cfg}")
    print(f"[INFO] device_override: {args.device or '<auto>'}")
    print(f"[INFO] suggest_pt: {args.suggest_pt or '<none>'}")
    print(f"[INFO] suggest_conf/iou/max_det: {args.suggest_conf}/{args.suggest_iou}/{args.suggest_max_det}")

    demo = build_demo(
        default_images_dir=str(resolved_images),
        default_labels_dir=str(labels_dir),
        default_queue_file=args.queue_file,
        weights=args.weights,
        prompts_cfg=args.prompts_cfg,
        device=args.device,
        suggest_pt=args.suggest_pt,
        suggest_conf=float(args.suggest_conf),
        suggest_iou=float(args.suggest_iou),
        suggest_max_det=int(args.suggest_max_det),
    )
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
