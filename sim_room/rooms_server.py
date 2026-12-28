"""ROS 2 node behind the "pick a room" menu of RViz2: serves every room of sim_room/rooms/ at the same time.

By default the camera stands still at camera_pose of the room file. For each room NN_x:
  /rooms/r<room>/markers   walls, objects, thin green line = ground truth path
  /rooms/r<room>/robot     the robot
  /rooms/r<room>/thermal   what its thermal camera sees
  /rooms/r<room>/depth     the exact depth from the same place
  /rooms/r<room>/pred      the depth the network predicts from the thermal image (<sequence>/pred_depth.npy, same colours)
--move: robots drive along path _a, playing the recorded sequence (rooms without a recording stay still). No GPU.
        The red line is the path estimated from the thermal frames, read from <sequence>/red_path.txt (a copy of
        traj_est.txt written by evaluate.py); it grows with the robot.

  python sim_room/rooms_server.py               (started by ./run_sim_room.sh --rooms)
  python sim_room/rooms_server.py --make_menu   write sim_room/rviz_rooms/<room>.rviz and the still camera views
"""
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ros2_ws/src/thermal_depth_sim")]
import depth_view  # noqa: E402
import thermal_room as tr  # noqa: E402
from thermal_depth_sim import core  # noqa: E402

DATA = Path("~/datasets/sim_dataset").expanduser()
MENU = HERE / "rviz_rooms"


def dock_state(names):
    """Window layout with wide camera panels on the left (RViz2 stores it as a Qt state string)."""
    try:
        from python_qt_binding import QtCore, QtWidgets
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["x", "-platform", "offscreen"])
        w = QtWidgets.QMainWindow()
        w.setCentralWidget(QtWidgets.QWidget())
        w.resize(1600, 900)
        docks = []
        for n in names:
            d = QtWidgets.QDockWidget(n)
            d.setObjectName(n)
            d.setWidget(QtWidgets.QWidget())
            w.addDockWidget(QtCore.Qt.LeftDockWidgetArea, d)
            docks.append(d)
        w.show()
        app.processEvents()
        w.resizeDocks(docks, [400] * len(docks), QtCore.Qt.Horizontal)
        w.resizeDocks(docks, [290] * len(docks), QtCore.Qt.Vertical)
        app.processEvents()
        return bytes(w.saveState().toHex()).decode()
    except ImportError:
        return None


def make_menu():
    MENU.mkdir(exist_ok=True)
    base = yaml.safe_load(open(HERE / "room_only.rviz"))
    vm = base["Visualization Manager"]
    names = ["Camera nhiet", "Do sau mang doan", "Do sau chuan"]
    state = dock_state(names)
    for f in sorted((HERE / "rooms").glob("*.yaml")):
        room = yaml.safe_load(open(f))
        c = copy.deepcopy(base)
        top = lambda t, dur="Volatile": {"Value": t, "Depth": 1, "History Policy": "Keep Last", "Reliability Policy": "Reliable", "Durability Policy": dur}
        ma = lambda n, t, dur: {"Class": "rviz_default_plugins/MarkerArray", "Name": n, "Enabled": True, "Topic": top(t, dur)}
        r = f"/rooms/r{f.stem}"                            # ROS names cannot start with a digit
        c["Visualization Manager"]["Displays"] = [ma("Room", f"{r}/markers", "Transient Local"), ma("Robot", f"{r}/robot", "Volatile")] + [
            {"Class": "rviz_default_plugins/Image", "Name": n, "Enabled": True, "Topic": top(f"{r}/{t}"), "Normalize Range": False}
            for n, t in zip(names, ("thermal", "pred", "depth"))]
        X = max(room["room"]["size"][:2])
        c["Visualization Manager"]["Views"]["Current"].update({"Distance": round(1.05 * X, 1)})
        c["Window Geometry"] = {"Width": 1600, "Height": 950, "X": 60, "Y": 40, **({"QMainWindow State": state} if state else {}),
                                **{n: {"collapsed": False} for n in names}}
        yaml.safe_dump(c, open(MENU / f"{f.stem}.rviz", "w"), sort_keys=False)
        still(f)
    print(f"{len(list(MENU.glob('*.rviz')))} rooms -> {MENU}")


def still_pose(cfg):
    p = cfg.get("camera_pose")
    if not p:                                             # start of the path
        t = next(iter(cfg["trajectories"].values()))
        T = tr.trajectory(t, 15)[0].copy()
        T[2, 3] = t.get("height", 1.1)
        return T
    return tr.look([*p["pos"], p.get("height", 1.3)], np.radians(p.get("yaw", 0)), np.radians(p.get("pitch", -8)))


def smooth(P):
    """Path to draw: ground truth positions without the hand tremor in z, so the line looks clean."""
    q = P[:, :3, 3].copy()
    k = 31
    q[:, 2] = np.convolve(np.pad(np.median(q[:, 2]) * .7 + q[:, 2] * .3, k // 2, mode="edge"), np.ones(k) / k, "valid")
    return q[::3]


def still(f):
    """Thermal + depth view from camera_pose, rendered again only when the room or the camera file changed."""
    out = MENU / "views" / f"{f.stem}.png"
    if out.is_file() and out.stat().st_mtime > max(f.stat().st_mtime, (HERE / "camera.yaml").stat().st_mtime):
        return
    from record import views
    cfg = yaml.safe_load(open(f))
    cam = tr.Camera(seed=1, **{**yaml.safe_load(open(HERE / "camera.yaml")), **(cfg.get("camera") or {})})
    sc, T = tr.scene_from_config(cfg), still_pose(cfg)
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.hstack(views(cam.shoot(sc, T)[0], cam.depth(sc, T))))


class Player:
    """What the camera of one room shows: a still view, or the recorded sequence of path _a."""

    def __init__(self, room, cfg, move):
        self.view = cv2.imread(str(MENU / "views" / f"{room}.png"))
        self.T, self.cap, self.k = still_pose(cfg), None, 0
        d = DATA / f"{room}_a"
        self.video = str(d / "video.webm") if move and (d / "map.png").is_file() else None
        f = d / "red_path.txt"
        g = d / "pred_depth.npy"
        self.pred = np.load(g, mmap_mode="r") if g.is_file() else None
        self.seq = core.ThermalSequence(d, pose_offset=1) if self.pred is not None else None
        self.moving = bool(self.video)
        self.start_view = not cfg.get("camera_pose")      # the still view is the first frame of the path
        self.red = np.loadtxt(f)[:, 1:4] if self.video and f.is_file() else None

    def predicted(self):
        """Network depth of the frame on screen, coloured like the exact depth (dark = near, bright = far)."""
        if self.pred is None or not (self.moving or self.start_view):
            x = np.zeros((256, 320, 3), np.uint8)
            return cv2.putText(x, "chua co ket qua mang", (42, 132), cv2.FONT_HERSHEY_SIMPLEX, .6, (170, 170, 170), 1, cv2.LINE_AA)
        return depth_view.colour(self.pred[self.frame()])

    def frame(self):
        return int(np.clip(self.k - 1, 0, (len(self.pred) if self.pred is not None else 1) - 1))

    def metres(self):
        """Depth at the image centre of the frame on screen: (network, exact), None where it is not known."""
        if not (self.moving or self.start_view) or self.seq is None:
            return None, None
        i = self.frame()
        return depth_view.centre(self.pred[i]), depth_view.centre(self.seq.read_gt(i))

    def next(self, P):
        if self.video:
            if self.cap is None:
                self.cap, self.k = cv2.VideoCapture(self.video), 0
            ok, x = self.cap.read()
            if ok:
                self.k += 1
                w = x.shape[1] // 2
                return P[min(self.k - 1, len(P) - 1)], x[:, :w], x[:, w:]
            self.cap, self.k = None, 0
        w = self.view.shape[1] // 2
        return self.T, self.view[:, :w], self.view[:, w:]


def main():
    import rclpy
    from geometry_msgs.msg import Point
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import Image
    from visualization_msgs.msg import Marker, MarkerArray

    from room_viewer import marker, room_markers
    rclpy.init()
    node = rclpy.create_node("rooms_server")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    keep, plays, move = [], [], "--move" in sys.argv
    for f in sorted((HERE / "rooms").glob("*.yaml")):
        cfg = yaml.safe_load(open(f))
        sc = tr.scene_from_config(cfg)
        ms = room_markers({"size": sc.size.tolist(), "boxes": sc.boxes})
        fps = yaml.safe_load(open(HERE / "camera.yaml"))["fps"]
        paths = [tr.trajectory(t, fps) for t in cfg["trajectories"].values()]
        player = Player(f.stem, cfg, move)
        for i, P in enumerate(paths):
            if i == 0 and player.red is not None:         # driving: the true path grows together with the red one, see tick()
                continue
            m = marker(i, "paths", "world", (0, 0, 0), (.028, 0, 0), [(.13, .9, .1, 1), (.65, .95, .55, 1)][i % 2], kind=Marker.LINE_STRIP)
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in smooth(P)]
            ms.append(m)
            for j, (q, c) in enumerate(((P[0], (.13, .9, .1, 1)), (P[-1], (1., 1., 1., 1)))):   # green dot: start, white dot: end
                ms.append(marker(10 + 2 * i + j, "paths", "world", (*q[:2, 3], P[len(P) // 2, 2, 3]), (.13, .13, .13), c, kind=Marker.SPHERE))
        r = f"/rooms/r{f.stem}"
        pubs = [node.create_publisher(MarkerArray, f"{r}/robot", 1)] + [node.create_publisher(Image, f"{r}/{x}", 1) for x in ("thermal", "pred", "depth")]
        plays.append((player, paths[0], pubs))
        p = node.create_publisher(MarkerArray, f"/rooms/r{f.stem}/markers", latched)
        p.publish(MarkerArray(markers=ms))
        keep.append(p)

    def image(x, scale=False, metres=None):
        x = cv2.resize(x, (640, 512), interpolation=cv2.INTER_CUBIC)
        if scale:
            x = depth_view.annotate(x, metres)
        m = Image(height=x.shape[0], width=x.shape[1], encoding="bgr8", step=x.shape[1] * 3)
        m.header.frame_id = "world"
        m.data = x.tobytes()
        return m

    def tick():
        for pl, P, (rob, th, pr, dp) in plays:
            if not any(p.get_subscription_count() for p in (rob, th, pr, dp)):
                continue
            T, a, b = pl.next(P)
            R, c = T[:3, :3], T[:3, 3]
            ms = [
                marker(0, "robot", "world", c + R @ [0, .06, -.12], (.26, .14, .3), (.15, .45, .85, 1), R),
                marker(1, "robot", "world", c + R @ [0, 0, .06], (.08, .08, .08), (.05, .05, .05, 1), R),
                marker(2, "robot", "world", (c[0], c[1], c[2] / 2), (.3, .3, c[2] - .15), (.12, .3, .55, .8), kind=Marker.CYLINDER)]
            if pl.red is not None and pl.cap is not None:
                for j, (path, col) in enumerate(((P[:, :3, 3], (.13, .9, .1, 1)), (pl.red, (.95, .1, .1, 1)))):      # green: truth, red: network
                    q = path[:max(2, pl.k)]
                    m = marker(5 + 2 * j, "paths_now", "world", (0, 0, 0), (.035, 0, 0), col, kind=Marker.LINE_STRIP)
                    m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in np.r_[q[::3], q[-1:]]]
                    ms += [m, marker(6 + 2 * j, "paths_now", "world", q[-1], (.12, .12, .12), col, kind=Marker.SPHERE)]
            rob.publish(MarkerArray(markers=ms))
            th.publish(image(a))
            mp, mt = pl.metres()
            pr.publish(image(pl.predicted(), pl.pred is not None, mp))
            dp.publish(image(b, True, mt))
    node.create_timer(1 / 15 if move else .5, tick)
    node.get_logger().info(f"{len(keep)} rooms ready")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass


if __name__ == "__main__":
    make_menu() if "--make_menu" in sys.argv else main()
