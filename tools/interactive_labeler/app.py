#!/usr/bin/env python3
"""Interactive SAM3 local labeler with point/negative-point/box prompts."""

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive SAM3 point/box labeler for YOLO polygons")
    p.add_argument("--images_dir", default="", help="Input images_all directory (auto-detect when empty)")
    p.add_argument("--labels_dir", default="data/self_data/manual_labels/labels_all", help="Output labels_all directory")
    p.add_argument("--queue_file", default="", help="Optional queue file (one image filename or stem per line)")
    p.add_argument("--weights", default="weights/sam3.pt", help="SAM3 weight path")
    p.add_argument("--device", default="", help="Inference device override (e.g. 0,cpu)")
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
        "box": None,
        "box_seed": [],
        "candidate_mask": None,
        "candidate_ratio": 0.0,
        "last_message": "",
    }


def _reset_prompts(s: dict[str, Any]) -> None:
    s["pos_points"] = []
    s["neg_points"] = []
    s["box"] = None
    s["box_seed"] = []
    s["candidate_mask"] = None
    s["candidate_ratio"] = 0.0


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

    legend_h = 22 + 20 * len(CLASS_NAMES)
    ov = vis.copy()
    cv2.rectangle(ov, (8, 8), (370, 8 + legend_h), (24, 24, 24), -1)
    vis = cv2.addWeighted(ov, 0.42, vis, 0.58, 0.0)
    cv2.rectangle(vis, (8, 8), (370, 8 + legend_h), (210, 210, 210), 1)
    cv2.putText(vis, "Legend", (16, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)

    total = float(h * w)
    ratios: dict[int, float] = {}
    for i, cid in enumerate(sorted(CLASS_NAMES)):
        m = masks.get(cid)
        px = int(m.sum()) if m is not None else 0
        ratios[cid] = float(px / max(1.0, total))
        y = 44 + i * 20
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
    has_box = int(s.get("box", None) is not None)

    lines = [
        f"**Image**: `{idx + 1}/{len(queue)}` `{fn}`",
        f"**Queue source**: `{s.get('queue_source', '')}`",
        f"**Labels**: `{lp}` (instances={inst_n})",
        f"**Prompts**: pos={pos_n}, neg={neg_n}, box={has_box}",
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


def _get_backend(weights: str, device: str) -> SAM3Backend:
    key = (str(Path(weights).resolve()), str(device or "").strip())
    if key not in _BACKEND_CACHE:
        _BACKEND_CACHE[key] = SAM3Backend(model_path=weights, device=device.strip() or None)
    return _BACKEND_CACHE[key]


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


def _refresh_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    img = _render_view(s2, int(cls_id), bool(show_top_half))
    return img, _build_info(s2), _dropdown_update(s2), s2.get("last_message", ""), s2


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
        s2["candidate_mask"] = None
        s2["candidate_ratio"] = 0.0
        s2["last_message"] = f"Added positive point ({x},{y})"
    elif mode == "Add Negative Point":
        s2["neg_points"].append((x, y))
        s2["candidate_mask"] = None
        s2["candidate_ratio"] = 0.0
        s2["last_message"] = f"Added negative point ({x},{y})"
    else:  # Draw Box
        seed = s2.get("box_seed", [])
        if len(seed) == 0:
            s2["box_seed"] = [(x, y)]
            s2["box"] = None
            s2["candidate_mask"] = None
            s2["candidate_ratio"] = 0.0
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
                s2["candidate_mask"] = None
                s2["candidate_ratio"] = 0.0
                s2["last_message"] = f"Box ready ({xa},{ya})-({xb},{yb})"

    return _refresh_action(s2, cls_id, show_top_half)


def _clear_prompts_action(s: dict[str, Any], cls_id: int, show_top_half: bool):
    s2 = copy.deepcopy(s) if s else blank_state()
    _reset_prompts(s2)
    s2["last_message"] = "Prompts cleared"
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
    s2["last_message"] = f"Marked {status} -> {csv_path}"
    return _refresh_action(s2, cls_id, show_top_half)


def run_self_test(args: argparse.Namespace) -> int:
    print("[SELF_TEST] starting")

    try:
        images_dir, src = detect_images_dir(args.images_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[SELF_TEST][ERROR] images_dir detect failed: {exc}")
        return 2

    imgs = list_images(images_dir)
    if not imgs:
        print(f"[SELF_TEST][ERROR] no images under: {images_dir}")
        return 2

    first = imgs[0]
    img = _read_image_rgb(first)
    if img is None:
        print(f"[SELF_TEST][ERROR] failed to read first image: {first}")
        return 2

    h, w = img.shape[:2]
    box = (int(0.15 * w), int(0.45 * h), int(0.85 * w), int(0.95 * h))

    try:
        backend = SAM3Backend(model_path=args.weights, device=args.device.strip() or None)
    except Exception as exc:  # noqa: BLE001
        print(f"[SELF_TEST][ERROR] SAM3 init failed: {exc}")
        return 2

    res = backend.predict_mask(image=img, box_xyxy=box, threshold=0.5)
    if res.mask is None:
        print(f"[SELF_TEST][ERROR] SAM3 no mask: {res.message}")
        return 2

    out_root = Path(args.self_test_out)
    labels_dir = out_root / "labels_all"
    overlays_dir = out_root / "overlays_all"
    labels_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    lp = labels_dir / f"{first.stem}.txt"
    n = append_mask_as_instance(
        label_path=lp,
        mask=res.mask,
        class_id=0,
        width=w,
        height=h,
        min_area=300,
        epsilon_ratio=0.002,
    )
    if n <= 0:
        print("[SELF_TEST][ERROR] polygon export failed")
        return 2

    overlay = overlays_dir / f"{first.stem}.jpg"
    cmd = [
        sys.executable,
        "scripts/visualize_labels.py",
        "--image",
        str(first),
        "--label",
        str(lp),
        "--out",
        str(overlay),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("[SELF_TEST][ERROR] visualize_labels failed")
        print(proc.stdout)
        print(proc.stderr)
        return 2

    print(f"[SELF_TEST] images_dir: {images_dir} ({src})")
    print(f"[SELF_TEST] image: {first.name}")
    print(f"[SELF_TEST] label: {lp}")
    print(f"[SELF_TEST] overlay: {overlay}")
    print(f"[SELF_TEST] backend_device: {backend.device}")
    print(f"[SELF_TEST] mask: {res.message}")
    print("[SELF_TEST] success")
    return 0


def build_demo(default_images_dir: str, default_labels_dir: str, default_queue_file: str, weights: str, device: str) -> gr.Blocks:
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
    print(f"[INFO] device_override: {args.device or '<auto>'}")

    demo = build_demo(
        default_images_dir=str(resolved_images),
        default_labels_dir=str(labels_dir),
        default_queue_file=args.queue_file,
        weights=args.weights,
        device=args.device,
    )
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
