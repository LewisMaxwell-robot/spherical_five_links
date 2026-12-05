"""Keep this project venv isolated from ROS PYTHONPATH pollution."""

from __future__ import annotations

import sys

_BLOCK_SUBSTR = (
    "/opt/ros/",
    "/ros/humble/",
    "microsurgical_robot_ws",
)


def _is_blocked(entry: str) -> bool:
    return any(token in entry for token in _BLOCK_SUBSTR)


sys.path[:] = [p for p in sys.path if not _is_blocked(p)]
