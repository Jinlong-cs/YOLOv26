#!/usr/bin/env python3
"""Extract RGB frames from a ROS2 bag topic without resizing."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


SUPPORTED_TYPES = {
    "sensor_msgs/msg/Image",
    "sensor_msgs/msg/CompressedImage",
}


@dataclass
class RosDeps:
    rosbag2_py: Any
    deserialize_message: Any
    cv_bridge_cls: Any
    image_msg_cls: Any
    compressed_image_msg_cls: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from a ROS2 bag image topic as %08d.jpg files."
    )
    parser.add_argument("--bag", required=True, help="Path to ROS2 bag directory")
    parser.add_argument("--topic", required=True, help="Image topic name to extract")
    parser.add_argument("--out_dir", required=True, help="Output directory for JPG frames")
    parser.add_argument("--stride", type=int, default=5, help="Save every Nth image message")
    parser.add_argument("--max_frames", type=int, default=0, help="Max frames to save (0 = unlimited)")
    parser.add_argument("--encoding", default="bgr8", help="cv_bridge desired encoding (default: bgr8)")
    parser.add_argument("--start_index", type=int, default=0, help="Starting output filename index")
    parser.add_argument(
        "--write_index_csv",
        nargs="?",
        const="AUTO",
        default="",
        help="Optional CSV mapping file (filename,timestamp,original_index). Default path: <out_dir>/index.csv",
    )
    return parser.parse_args()


def import_ros_deps() -> RosDeps | None:
    try:
        import rosbag2_py
        from cv_bridge import CvBridge
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import CompressedImage, Image

        return RosDeps(
            rosbag2_py=rosbag2_py,
            deserialize_message=deserialize_message,
            cv_bridge_cls=CvBridge,
            image_msg_cls=Image,
            compressed_image_msg_cls=CompressedImage,
        )
    except Exception as exc:  # noqa: BLE001 - show actionable install tips
        print("[ERROR] Missing ROS2 Python dependencies for bag extraction.")
        print(f"        import failure: {type(exc).__name__}: {exc}")
        print("[ACTION] Install/source ROS2 Humble in the container, then retry.")
        print("         Example:")
        print("         source /opt/ros/humble/setup.bash")
        print(
            "         sudo apt install -y ros-humble-rosbag2 ros-humble-rosbag2-storage-default-plugins ros-humble-cv-bridge"
        )
        return None


def infer_storage_id(bag_path: Path) -> str:
    metadata = bag_path / "metadata.yaml"
    if not metadata.exists():
        return "sqlite3"
    try:
        payload = yaml.safe_load(metadata.read_text(encoding="utf-8")) or {}
        info = payload.get("rosbag2_bagfile_information", {})
        sid = str(info.get("storage_identifier", "sqlite3"))
        return sid or "sqlite3"
    except Exception:  # noqa: BLE001 - fallback safely
        return "sqlite3"


def open_reader(rosbag2_py: Any, bag_path: Path):
    storage_id = infer_storage_id(bag_path)
    reader = rosbag2_py.SequentialReader()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr", output_serialization_format="cdr"
    )
    reader.open(storage_options, converter_options)
    return reader


def decode_image(
    deps: RosDeps,
    topic_type: str,
    serialized_data: bytes,
    encoding: str,
    bridge: Any,
) -> np.ndarray | None:
    if topic_type == "sensor_msgs/msg/Image":
        msg = deps.deserialize_message(serialized_data, deps.image_msg_cls)
        return bridge.imgmsg_to_cv2(msg, desired_encoding=encoding)

    if topic_type == "sensor_msgs/msg/CompressedImage":
        msg = deps.deserialize_message(serialized_data, deps.compressed_image_msg_cls)
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    return None


def resolve_csv_path(out_dir: Path, value: str) -> Path | None:
    if not value:
        return None
    if value == "AUTO":
        return out_dir / "index.csv"
    return Path(value)


def main() -> int:
    args = parse_args()
    if args.stride <= 0:
        print("[ERROR] --stride must be >= 1")
        return 2
    if args.max_frames < 0:
        print("[ERROR] --max_frames must be >= 0")
        return 2
    if args.start_index < 0:
        print("[ERROR] --start_index must be >= 0")
        return 2

    bag_path = Path(args.bag)
    if not bag_path.exists():
        print(f"[ERROR] Bag path not found: {bag_path}")
        return 2

    deps = import_ros_deps()
    if deps is None:
        return 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = resolve_csv_path(out_dir, args.write_index_csv)

    try:
        reader = open_reader(deps.rosbag2_py, bag_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Failed to open bag: {bag_path}")
        print(f"        {type(exc).__name__}: {exc}")
        return 2

    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if args.topic not in topics:
        print(f"[ERROR] Topic not found in bag: {args.topic}")
        if topics:
            print("[INFO] Available topics:")
            for name, ttype in sorted(topics.items()):
                print(f"  - {name} ({ttype})")
        return 2

    topic_type = topics[args.topic]
    if topic_type not in SUPPORTED_TYPES:
        print(f"[ERROR] Unsupported topic type for extraction: {topic_type}")
        print("[INFO] Supported types:")
        for t in sorted(SUPPORTED_TYPES):
            print(f"  - {t}")
        return 2

    bridge = deps.cv_bridge_cls()
    saved = 0
    topic_index = 0
    file_index = args.start_index
    rows: list[tuple[str, int, int]] = []

    while reader.has_next():
        topic_name, serialized_data, timestamp = reader.read_next()
        if topic_name != args.topic:
            continue

        original_index = topic_index
        topic_index += 1

        if original_index % args.stride != 0:
            continue
        if args.max_frames > 0 and saved >= args.max_frames:
            break

        try:
            image = decode_image(deps, topic_type, serialized_data, args.encoding, bridge)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[WARN] Decode failed at topic_index={original_index}: {type(exc).__name__}: {exc}"
            )
            continue

        if image is None:
            print(f"[WARN] Decoded image is None at topic_index={original_index}; skipping")
            continue

        filename = f"{file_index:08d}.jpg"
        output_path = out_dir / filename
        ok = cv2.imwrite(str(output_path), image)
        if not ok:
            print(f"[WARN] Failed to write {output_path}; skipping")
            continue

        rows.append((filename, int(timestamp), original_index))
        saved += 1
        file_index += 1

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "timestamp", "original_index"])
            writer.writerows(rows)
        print(f"[INFO] Wrote index CSV: {csv_path}")

    print(f"[INFO] Topic: {args.topic}")
    print(f"[INFO] Type: {topic_type}")
    print(f"[INFO] Saved frames: {saved}")
    print(f"[INFO] Output dir: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
