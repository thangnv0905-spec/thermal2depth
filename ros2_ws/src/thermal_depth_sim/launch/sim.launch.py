"""Launch the thermal-to-depth simulation node and RViz2.

ros2 launch thermal_depth_sim sim.launch.py sequence_dir:=$DATA/dataset/train/no_zoom_dark2
Optional: repo_root:=... checkpoint:=... rate:=5.0 device:=cpu rviz:=false output_dir:=~/t2d_out
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("thermal_depth_sim")
    args = {
        "sequence_dir": "",
        "repo_root": os.environ.get("T2D_REPO", ""),
        "checkpoint": "checkpoints/eff_liq_rat_64/best_model_ema.pt",
        "device": "auto",
        "rate": "5.0",
        "start": "0",
        "end": "-1",
        "loop": "true",
        "cloud_stride": "2",
        "cloud_color": "thermal",
        "publish_gt_cloud": "false",
        "output_dir": "",
        "save_npy": "false",
        "pose_convention": "body",
        "pose_offset": "1",
        "odom": "false",
        "odom_method": "icp",
        "odom_local_map": "3",
        "odom_reanchor": "false",
        "cloud_frame": "gt",
        "encoder_cache": "true",
        "refined_stretch": "true",
        "rviz": "true",
    }
    decls = [DeclareLaunchArgument(k, default_value=v) for k, v in args.items()]
    typed = {"rate": float, "start": int, "end": int, "cloud_stride": int, "pose_offset": int, "odom_local_map": int}

    params = {}
    for k in args:
        if k == "rviz":
            continue
        params[k] = LaunchConfiguration(k)

    from launch_ros.parameter_descriptions import ParameterValue
    params = {k: ParameterValue(v, value_type=typed[k]) if k in typed else
              (ParameterValue(v, value_type=bool) if k in ("loop", "publish_gt_cloud", "save_npy", "odom", "odom_reanchor",
                                                                 "encoder_cache", "refined_stretch") else
               ParameterValue(v, value_type=str))
              for k, v in params.items()}

    node = Node(package="thermal_depth_sim", executable="sim_node", name="thermal_depth_sim",
                output="screen", parameters=[params])
    rviz = Node(package="rviz2", executable="rviz2", name="rviz2", output="screen",
                arguments=["-d", os.path.join(share, "rviz", "thermal_depth.rviz")],
                condition=IfCondition(LaunchConfiguration("rviz")))
    return LaunchDescription(decls + [node, rviz])
