#!/usr/bin/env python3
"""Environment diagnostics for the YOLOv26 pipeline."""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path
from typing import Any


def read_os_release(path: Path = Path("/etc/os-release")) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip().strip('"')
    return data


def safe_import(module_name: str, attr: str | None = None) -> tuple[Any | None, str | None]:
    try:
        module = importlib.import_module(module_name)
        if attr is None:
            return module, None
        return getattr(module, attr), None
    except Exception as exc:  # noqa: BLE001 - diagnostic script should never crash
        return None, f"{type(exc).__name__}: {exc}"


def print_python_info() -> None:
    print("[Python]")
    print(f"  version: {platform.python_version()} ({sys.version.split()[0]})")
    print(f"  executable: {sys.executable}")


def print_os_info() -> None:
    print("[OS]")
    info = read_os_release()
    if not info:
        print("  /etc/os-release: not found")
        return
    pretty = info.get("PRETTY_NAME") or info.get("NAME", "unknown")
    print(f"  distro: {pretty}")
    print(f"  id/version: {info.get('ID', 'unknown')}/{info.get('VERSION_ID', 'unknown')}")


def print_torch_cuda_info() -> list[str]:
    print("[PyTorch/CUDA]")
    warnings: list[str] = []
    torch_mod, err = safe_import("torch")
    if torch_mod is None:
        print("  torch: missing")
        print("  install tip: use a PyTorch container or install torch matching your CUDA runtime")
        warnings.append(f"torch import failed: {err}")
        return warnings

    print(f"  torch: {getattr(torch_mod, '__version__', 'unknown')}")
    try:
        cuda_ok = bool(torch_mod.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        cuda_ok = False
        warnings.append(f"torch.cuda.is_available failed: {type(exc).__name__}: {exc}")
    print(f"  cuda_available: {cuda_ok}")
    if cuda_ok:
        try:
            count = int(torch_mod.cuda.device_count())
            print(f"  cuda_device_count: {count}")
            for i in range(count):
                name = torch_mod.cuda.get_device_name(i)
                print(f"  gpu[{i}]: {name}")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"CUDA device query failed: {type(exc).__name__}: {exc}")
            print("  gpu query failed (see warnings summary)")
    return warnings


def print_package_info() -> list[str]:
    print("[Python Packages]")
    warnings: list[str] = []

    ultralytics_mod, ul_err = safe_import("ultralytics")
    if ultralytics_mod is None:
        print("  ultralytics: missing")
        print("  install tip: pip install -U ultralytics")
        warnings.append(f"ultralytics import failed: {ul_err}")
    else:
        print(f"  ultralytics: {getattr(ultralytics_mod, '__version__', 'unknown')}")

    cv2_mod, cv_err = safe_import("cv2")
    if cv2_mod is None:
        print("  cv2: missing")
        print("  install tip: pip install -U opencv-python-headless")
        warnings.append(f"cv2 import failed: {cv_err}")
    else:
        print(f"  cv2: {getattr(cv2_mod, '__version__', 'unknown')}")

    onnx_mod, onnx_err = safe_import("onnx")
    if onnx_mod is None:
        print("  onnx: missing")
        print("  install tip: pip install -U onnx")
        warnings.append(f"onnx import failed: {onnx_err}")
    else:
        print(f"  onnx: {getattr(onnx_mod, '__version__', 'unknown')}")

    ort_mod, ort_err = safe_import("onnxruntime")
    if ort_mod is None:
        print("  onnxruntime: missing")
        print("  install tip: pip install -U onnxruntime")
        warnings.append(f"onnxruntime import failed: {ort_err}")
    else:
        print(f"  onnxruntime: {getattr(ort_mod, '__version__', 'unknown')}")

    wandb_mod, wandb_err = safe_import("wandb")
    if wandb_mod is None:
        print("  wandb: missing")
        print("  install tip: pip install -U wandb")
        warnings.append(f"wandb import failed: {wandb_err}")
    else:
        print(f"  wandb: {getattr(wandb_mod, '__version__', 'unknown')} (login optional)")

    _, sam3_err = safe_import("ultralytics.models.sam", "SAM3SemanticPredictor")
    if sam3_err is None:
        print("  SAM3SemanticPredictor: available")
    else:
        print("  SAM3SemanticPredictor: unavailable")
        print("  install tip: upgrade ultralytics; if CLIP conflicts appear:")
        print("               pip uninstall -y clip")
        print("               pip install -U git+https://github.com/ultralytics/CLIP.git")
        warnings.append(f"SAM3SemanticPredictor import failed: {sam3_err}")

    return warnings


def print_ros2_info() -> list[str]:
    print("[ROS2 Dependencies]")
    warnings: list[str] = []

    _, rosbag_err = safe_import("rosbag2_py")
    if rosbag_err is None:
        print("  rosbag2_py: available")
    else:
        print("  rosbag2_py: missing")
        print("  install tip: bash scripts/install_ros2_humble.sh")
        warnings.append(f"rosbag2_py import failed: {rosbag_err}")

    _, cv_bridge_err = safe_import("cv_bridge")
    if cv_bridge_err is None:
        print("  cv_bridge: available")
    else:
        print("  cv_bridge: missing")
        print("  install tip: bash scripts/install_ros2_humble.sh")
        warnings.append(f"cv_bridge import failed: {cv_bridge_err}")

    return warnings


def main() -> int:
    print_python_info()
    print_os_info()
    warnings = []
    warnings.extend(print_torch_cuda_info())
    warnings.extend(print_package_info())
    warnings.extend(print_ros2_info())

    print("[Summary]")
    if warnings:
        print(f"  completed with {len(warnings)} warning(s)")
        for item in warnings:
            print(f"  - {item}")
        print("  status: usable for non-ROS2/self-test workflows; install missing pieces as needed")
    else:
        print("  all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
