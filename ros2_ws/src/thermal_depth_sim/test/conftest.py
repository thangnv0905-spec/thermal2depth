"""Make `thermal_depth_sim` importable from the source tree, so the tests run without ROS or colcon:

    ~/t2d_venv/bin/python -m pytest ros2_ws/src/thermal_depth_sim/test -q
"""
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]           # ros2_ws/src/thermal_depth_sim
REPO_ROOT = Path(__file__).resolve().parents[4]          # repo root (has liquid_network/, checkpoints/)
sys.path.insert(0, str(PKG_ROOT))
