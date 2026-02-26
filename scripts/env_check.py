#!/usr/bin/env python3
"""Basic environment checks for the YOLOv26 milestone scaffold."""

from __future__ import annotations

import importlib
import shutil
import sys


REQUIRED_MODULES = [
    ("ultralytics", "ultralytics"),
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
]


def check_python_modules() -> list[str]:
    missing: list[str] = []
    print("Checking Python packages:")
    for module_name, package_name in REQUIRED_MODULES:
        try:
            importlib.import_module(module_name)
            print(f"  [OK] {package_name}")
        except Exception:
            print(f"  [MISSING] {package_name}")
            missing.append(package_name)
    return missing


def check_ros2() -> bool:
    print("Checking ROS2 CLI:")
    ros2_path = shutil.which("ros2")
    if ros2_path:
        print(f"  [OK] ros2 ({ros2_path})")
        return True
    print("  [MISSING] ros2")
    return False


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    missing = check_python_modules()
    ros2_ok = check_ros2()

    if missing:
        print("\nInstall missing Python deps with:")
        print("  pip install -U ultralytics opencv-python numpy pyyaml tqdm")
    if not ros2_ok:
        print("\nInstall ROS2 Humble inside the container before bag extraction.")

    if missing or not ros2_ok:
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

