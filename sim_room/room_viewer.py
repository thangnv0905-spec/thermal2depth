"""ROS 2 node: draws the simulated room (scene.json of a recorded sequence) and the robot in RViz2.

  python sim_room/room_viewer.py ~/datasets/sim_room/circle      -> /room/markers, /room/robot
  python sim_room/room_viewer.py --room 02_toi                 only the room of sim_room/rooms/02_toi.yaml + its two paths
"""
import json
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray


def quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()


def color(b):
    if b["kind"] == "hot":
        return 1.0, .55, .1, 1.0
    if b["kind"] == "person":
        return .85, .45, .35, 1.0
    if b["kind"] == "plain":
        return .55, .57, .62, 1.0
    if b["kind"] == "metal":
        return .35, .37, .42, 1.0
    if b["kind"] == "sheet":
        return (.62, .52, .38, 1.0) if b["T"] > 21.2 else (.2, .2, .24, 1.0)
    return .72, .55, .35, 1.0                             # cardboard


def marker(i, ns, frame, pos, size, rgba, R=np.eye(3), kind=Marker.CUBE):
    m = Marker()
    m.header.frame_id, m.ns, m.id, m.type, m.action = frame, ns, i, kind, Marker.ADD
    m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, pos)
    m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, quat(np.array(R)))
    m.scale.x, m.scale.y, m.scale.z = map(float, size)
    m.color.r, m.color.g, m.color.b, m.color.a = map(float, rgba)
    m.frame_locked = True
    return m


def room_markers(scene):
    """Floor, walls and objects of {"size", "boxes"}."""
    X, Y, Z = scene["size"]
    ms = [marker(0, "floor", "world", (0, 0, -.03), (X, Y, .05), (.32, .33, .36, 1))]
    for i, (p, s) in enumerate([((-X / 2, 0, Z / 2), (.04, Y, Z)), ((X / 2, 0, Z / 2), (.04, Y, Z)),
                                ((0, -Y / 2, Z / 2), (X, .04, Z)), ((0, Y / 2, Z / 2), (X, .04, Z))]):
        ms.append(marker(i + 1, "walls", "world", p, s, (.55, .6, .7, .13)))
    for i, b in enumerate(scene["boxes"]):
        ms.append(marker(i, "objects", "world", b["c"], b["size"], color(b), b["R"],
                         Marker.SPHERE if b.get("shape") == "ellipsoid" else Marker.CUBE))
    return ms


def main():
    paths = []
    if sys.argv[1] == "--room":
        import yaml
        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here))
        import thermal_room as tr
        cfg = yaml.safe_load(open(here / "rooms" / f"{sys.argv[2]}.yaml"))
        sc = tr.scene_from_config(cfg)
        scene = {"size": sc.size.tolist(), "boxes": sc.boxes}
        paths = [tr.trajectory(t, 15)[::5, :3, 3] for t in cfg["trajectories"].values()]
    else:
        scene = json.loads((Path(sys.argv[1]).expanduser() / "scene.json").read_text())
    rclpy.init()
    node = rclpy.create_node("room_viewer")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(MarkerArray, "/room/markers", latched)
    rob = node.create_publisher(MarkerArray, "/room/robot", latched)
    ms = room_markers(scene)
    X, Y, Z = scene["size"]
    from geometry_msgs.msg import Point
    for i, P in enumerate(paths):                         # green: long path _a, light green: path _b
        m = marker(i, "paths", "world", (0, 0, 0), (.06, 0, 0), [(.13, .9, .1, 1), (.65, .95, .55, 1)][i % 2], kind=Marker.LINE_STRIP)
        m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in P]
        ms.append(m)
    pub.publish(MarkerArray(markers=ms))
    # robot carrying the camera, attached to the true camera frame (x right, y down, z forward)
    rob.publish(MarkerArray(markers=[
        marker(0, "robot", "thermal_optical", (0, .06, -.12), (.26, .14, .3), (.15, .45, .85, 1)),
        marker(1, "robot", "thermal_optical", (0, 0, .06), (.08, .08, .08), (.05, .05, .05, 1))]))
    node.get_logger().info(f"room {X}x{Y}x{Z} m, {len(scene['boxes'])} boxes")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
