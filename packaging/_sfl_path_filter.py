"""Filter ROS / overlay paths out of sys.path for this project venv."""

from __future__ import annotations

import sys

_BLOCK_SUBSTR = (
    "/opt/ros/",
    "/ros/humble/",
    "microsurgical_robot_ws",
)

sys.path[:] = [p for p in sys.path if not any(t in p for t in _BLOCK_SUBSTR)]
