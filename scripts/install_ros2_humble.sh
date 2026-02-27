#!/usr/bin/env bash
set -euo pipefail

if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
else
  echo "[install_ros2_humble] /etc/os-release missing"
  exit 1
fi

if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "22.04" ]]; then
  echo "[install_ros2_humble] this script targets Ubuntu 22.04; current: ${ID:-unknown} ${VERSION_ID:-unknown}"
fi

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    echo "[install_ros2_humble] need root or sudo for apt installs"
    exit 1
  fi
fi

ensure_ros2_source_line() {
  local line='source /opt/ros/humble/setup.bash'
  if [[ -f "$HOME/.bashrc" ]] && grep -Fq "$line" "$HOME/.bashrc"; then
    return 0
  fi
  echo "$line" >>"$HOME/.bashrc"
  echo "[install_ros2_humble] appended ROS2 source to ~/.bashrc"
}

echo "[install_ros2_humble] installing prerequisites"
$SUDO apt-get update
$SUDO apt-get install -y software-properties-common curl gnupg2 lsb-release

if ! $SUDO test -f /usr/share/keyrings/ros-archive-keyring.gpg; then
  echo "[install_ros2_humble] adding ROS2 apt key"
  curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | \
    $SUDO gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg
fi

ROS_LIST="/etc/apt/sources.list.d/ros2.list"
if ! $SUDO test -f "$ROS_LIST"; then
  echo "[install_ros2_humble] adding ROS2 apt source"
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" | \
    $SUDO tee "$ROS_LIST" >/dev/null
fi

echo "[install_ros2_humble] installing ROS2 Humble packages"
$SUDO apt-get update
$SUDO apt-get install -y \
  ros-humble-ros-base \
  ros-humble-rosbag2 \
  ros-humble-rosbag2-storage-default-plugins \
  ros-humble-cv-bridge \
  python3-rosbag2-py

ensure_ros2_source_line
echo "[install_ros2_humble] done. run: source /opt/ros/humble/setup.bash"
