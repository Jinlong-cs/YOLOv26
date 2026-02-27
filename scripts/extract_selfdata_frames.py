#!/usr/bin/env python3
"""Extract self-collected frames from ROS2 bag into images_all/index.csv."""

from __future__ import annotations

import argparse
import csv
import importlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract RGB frames for self-data pipeline")
    parser.add_argument("--bag_dir", default="", help="ROS2 bag directory containing metadata.yaml")
    parser.add_argument("--topic", default="", help="Image topic. Auto-detected if empty")
    parser.add_argument("--out_images", default="data/self_data/frames/images_all")
    parser.add_argument("--index_csv", default="data/self_data/frames/index.csv")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max_frames", type=int, default=5000)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--jpeg_quality", type=int, default=95)
    return parser.parse_args()


def _safe_import(name: str) -> Any | None:
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _find_default_bag_dir() -> Path | None:
    candidates = sorted(Path("data/raw_bags").glob("*/metadata.yaml"))
    if not candidates:
        return None
    return candidates[0].parent


def _read_topics_from_metadata(metadata_path: Path) -> list[tuple[str, str]]:
    info = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    root = info.get("rosbag2_bagfile_information", {})
    out: list[tuple[str, str]] = []
    for t in root.get("topics_with_message_count", []):
        md = t.get("topic_metadata", {})
        name = md.get("name", "")
        typ = md.get("type", "")
        if name and typ:
            out.append((name, typ))
    return out


def _read_topics_from_ros2_cli(bag_dir: Path) -> list[tuple[str, str]]:
    if not shutil_which("ros2"):
        return []
    try:
        res = subprocess.run(
            ["ros2", "bag", "info", str(bag_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except Exception:  # noqa: BLE001
        return []
    if res.returncode != 0:
        return []
    topics: list[tuple[str, str]] = []
    # Supports lines like: Topic: /foo | Type: sensor_msgs/msg/Image | Count: ...
    for line in res.stdout.splitlines():
        m = re.search(r"Topic:\s*([^\s|]+)\s*\|\s*Type:\s*([^\s|]+)", line)
        if m:
            topics.append((m.group(1), m.group(2)))
    return topics


def _read_topics_from_rosbag2_py(bag_dir: Path) -> list[tuple[str, str]]:
    rosbag2_py = _safe_import("rosbag2_py")
    if rosbag2_py is None:
        return []
    try:
        storage_options = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3")
        converter_options = rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        )
        reader = rosbag2_py.SequentialReader()
        reader.open(storage_options, converter_options)
        topics = reader.get_all_topics_and_types()
        return [(t.name, t.type) for t in topics]
    except Exception:  # noqa: BLE001
        return []


def _score_topic(topic: str, typ: str) -> float:
    if typ != "sensor_msgs/msg/Image":
        return -1e9
    s = 0.0
    l = topic.lower()
    if "image_rect" in l or "rect" in l:
        s += 100.0
    if "color" in l or "rgb" in l:
        s += 50.0
    if "infra" in l:
        s -= 20.0
    if "image" in l:
        s += 5.0
    return s


def auto_select_topic(bag_dir: Path, metadata_path: Path) -> tuple[str, list[tuple[str, str]], str]:
    for source_name, reader in (
        ("ros2_cli", _read_topics_from_ros2_cli),
        ("rosbag2_py", _read_topics_from_rosbag2_py),
        ("metadata_yaml", lambda _: _read_topics_from_metadata(metadata_path)),
    ):
        topics = reader(bag_dir)
        if not topics:
            continue
        ranked = sorted(topics, key=lambda x: _score_topic(x[0], x[1]), reverse=True)
        if ranked and ranked[0][1] == "sensor_msgs/msg/Image":
            return ranked[0][0], topics, source_name
    return "", [], "none"


def shutil_which(name: str) -> str | None:
    from shutil import which

    return which(name)


def _mono_to_bgr(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)


def ros_image_to_bgr(msg: Any) -> np.ndarray:
    h = int(msg.height)
    w = int(msg.width)
    enc = str(msg.encoding).lower()
    raw = bytes(msg.data)
    step = int(msg.step)

    if enc in {"bgr8"}:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, step)[:, : 3 * w]
        return arr.reshape(h, w, 3).copy()
    if enc in {"rgb8"}:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, step)[:, : 3 * w]
        rgb = arr.reshape(h, w, 3)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if enc in {"bgra8"}:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, step)[:, : 4 * w]
        return cv2.cvtColor(arr.reshape(h, w, 4), cv2.COLOR_BGRA2BGR)
    if enc in {"rgba8"}:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, step)[:, : 4 * w]
        return cv2.cvtColor(arr.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    if enc in {"mono8", "8uc1"}:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, step)[:, :w]
        return _mono_to_bgr(arr)
    if enc in {"mono16", "16uc1"}:
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(h, step // 2)[:, :w]
        return _mono_to_bgr(arr)

    # Generic fallback: try 3-channel uint8.
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size >= h * w * 3:
        return arr[: h * w * 3].reshape(h, w, 3).copy()
    raise ValueError(f"Unsupported image encoding: {msg.encoding}")


def extract_with_rosbag2_py(
    bag_dir: Path,
    topic: str,
    out_images: Path,
    index_csv: Path,
    stride: int,
    max_frames: int,
    start_index: int,
    jpeg_quality: int,
) -> tuple[int, int]:
    rosbag2_py = _safe_import("rosbag2_py")
    cv_bridge = _safe_import("cv_bridge")
    rclpy_ser = _safe_import("rclpy.serialization")
    sensor_msgs = _safe_import("sensor_msgs.msg")
    if None in (rosbag2_py, cv_bridge, rclpy_ser, sensor_msgs):
        raise RuntimeError("ROS2 stack incomplete for rosbag2_py path")

    bridge = cv_bridge.CvBridge()
    deserialize = getattr(rclpy_ser, "deserialize_message")
    Image = getattr(sensor_msgs, "Image")

    storage_options = rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id="sqlite3")
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    out_images.mkdir(parents=True, exist_ok=True)
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[Any]] = []
    msg_idx = 0
    saved = 0

    while reader.has_next():
        tpc, data, tns = reader.read_next()
        if tpc != topic:
            continue
        if (msg_idx % stride) != 0:
            msg_idx += 1
            continue
        msg = deserialize(data, Image)
        try:
            img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            img = bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        fname = f"{start_index + saved:08d}.jpg"
        fpath = out_images / fname
        cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        rows.append([fname, int(tns), int(msg_idx), topic])
        saved += 1
        msg_idx += 1
        if max_frames > 0 and saved >= max_frames:
            break

    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "timestamp_ns", "original_index", "topic"])
        writer.writerows(rows)
    return saved, msg_idx


def extract_with_rosbags(
    bag_dir: Path,
    topic: str,
    out_images: Path,
    index_csv: Path,
    stride: int,
    max_frames: int,
    start_index: int,
    jpeg_quality: int,
) -> tuple[int, int]:
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    out_images.mkdir(parents=True, exist_ok=True)
    index_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[list[Any]] = []
    msg_idx = 0
    saved = 0

    typestore = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([bag_dir], default_typestore=typestore) as reader:
        conns = [c for c in reader.connections if c.topic == topic]
        if not conns:
            raise RuntimeError(f"Topic not found in bag for rosbags: {topic}")
        for conn, timestamp, rawdata in reader.messages(connections=conns):
            if (msg_idx % stride) != 0:
                msg_idx += 1
                continue
            msg = reader.deserialize(rawdata, conn.msgtype)
            img = ros_image_to_bgr(msg)
            fname = f"{start_index + saved:08d}.jpg"
            fpath = out_images / fname
            cv2.imwrite(str(fpath), img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            rows.append([fname, int(timestamp), int(msg_idx), topic])
            saved += 1
            msg_idx += 1
            if max_frames > 0 and saved >= max_frames:
                break

    with index_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "timestamp_ns", "original_index", "topic"])
        writer.writerows(rows)
    return saved, msg_idx


def main() -> int:
    args = parse_args()

    bag_dir = Path(args.bag_dir) if args.bag_dir else _find_default_bag_dir()
    if bag_dir is None:
        print("[ERROR] no bag found under data/raw_bags/*/metadata.yaml")
        return 2
    metadata = bag_dir / "metadata.yaml"
    if not metadata.exists():
        print(f"[ERROR] metadata.yaml missing in bag dir: {bag_dir}")
        print("[HINT] expected: data/raw_bags/<BAG_DIR>/metadata.yaml")
        return 2

    topic = args.topic
    topics: list[tuple[str, str]] = []
    source = "manual"
    if not topic:
        topic, topics, source = auto_select_topic(bag_dir, metadata)
        if not topic:
            print("[ERROR] failed to auto-detect image topic")
            print("[HINT] pass --topic explicitly")
            return 2

    print(f"[INFO] bag_dir: {bag_dir}")
    print(f"[INFO] selected topic: {topic} (source={source})")
    if topics:
        print("[INFO] discovered topics:")
        for n, t in topics:
            print(f"  - {n} [{t}]")

    out_images = Path(args.out_images)
    index_csv = Path(args.index_csv)

    have_rosbag2 = _safe_import("rosbag2_py") is not None
    have_cv_bridge = _safe_import("cv_bridge") is not None
    have_rosbags = _safe_import("rosbags.highlevel") is not None
    print(f"[INFO] rosbag2_py available: {have_rosbag2}")
    print(f"[INFO] cv_bridge available: {have_cv_bridge}")
    print(f"[INFO] rosbags fallback available: {have_rosbags}")

    saved = 0
    seen = 0
    if have_rosbag2 and have_cv_bridge:
        print("[INFO] extraction backend: rosbag2_py + cv_bridge")
        saved, seen = extract_with_rosbag2_py(
            bag_dir=bag_dir,
            topic=topic,
            out_images=out_images,
            index_csv=index_csv,
            stride=args.stride,
            max_frames=args.max_frames,
            start_index=args.start_index,
            jpeg_quality=args.jpeg_quality,
        )
    elif have_rosbags:
        print("[WARN] ROS2 Python deps missing, using rosbags fallback backend")
        print("[HINT] for ROS2-native path, run: bash scripts/install_ros2_humble.sh")
        saved, seen = extract_with_rosbags(
            bag_dir=bag_dir,
            topic=topic,
            out_images=out_images,
            index_csv=index_csv,
            stride=args.stride,
            max_frames=args.max_frames,
            start_index=args.start_index,
            jpeg_quality=args.jpeg_quality,
        )
    else:
        print("[ERROR] cannot extract bag: missing both ROS2 deps and rosbags fallback")
        print("[HINT] option 1: bash scripts/install_ros2_humble.sh")
        print("[HINT] option 2: python3 -m pip install -U rosbags")
        return 2

    print(f"[INFO] done. frames_saved={saved}, topic_msgs_seen={seen}, stride={args.stride}")
    print(f"[INFO] images_all: {out_images}")
    print(f"[INFO] index_csv: {index_csv}")
    return 0 if saved > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
