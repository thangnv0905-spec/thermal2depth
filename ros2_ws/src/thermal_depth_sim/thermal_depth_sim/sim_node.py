"""ROS 2 node: plays a dataset sequence through T-RefNet + depth network and publishes the results.

Published topics (defaults):
  /thermal/image             sensor_msgs/Image        mono8   raw thermal, percentile-stretched for viewing
  /thermal/image_raw         sensor_msgs/Image        mono16  original 14/16-bit frame
  /thermal/refined           sensor_msgs/Image        mono8   T-RefNet (PreNormalizeNet) output, contrast-stretched
                                                     (refined_stretch:=false: raw value x255, nearly flat grey)
  /depth/predicted           sensor_msgs/Image        32FC1   predicted depth, metres
  /depth/predicted_color     sensor_msgs/Image        bgr8    predicted depth, inferno colour map
  /depth/ground_truth        sensor_msgs/Image        32FC1   Depth_T, metres (evaluation only)
  /depth/ground_truth_color  sensor_msgs/Image        bgr8
  /depth/error_color         sensor_msgs/Image        bgr8    |GT - pred|
  /camera_info               sensor_msgs/CameraInfo
  /camera/points             sensor_msgs/PointCloud2  XYZRGB from predicted depth (frame: thermal_optical)
  /camera/points_gt          sensor_msgs/PointCloud2  XYZRGB from Depth_T (optional)
  /camera/path               nav_msgs/Path            ground-truth trajectory from poses_T.txt
  /odom/path                 nav_msgs/Path            trajectory computed from the depth maps (odom:=true)
  /odom/segments             visualization_msgs/MarkerArray  finished odometry segments + re-anchor points
                                                     (odom_reanchor:=true)
  /tf                        world -> thermal_optical (from poses_T.txt, identity if missing)
                             world -> thermal_odom    (odometry, odom:=true)
"""
import csv
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from thermal_depth_sim import core


def odometry_is_duplicate(raw, prev_raw):
    return prev_raw is not None and raw.shape == prev_raw.shape and np.array_equal(raw, prev_raw)


def rot_to_quat(R):
    """3x3 rotation -> (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / np.linalg.norm(q)


def image_msg(header, array, encoding):
    msg = Image()
    msg.header = header
    msg.height, msg.width = int(array.shape[0]), int(array.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    array = np.ascontiguousarray(array)
    msg.step = int(array.strides[0])
    msg.data = array.tobytes()
    return msg


def cloud_msg(header, xyz, bgr):
    """PointCloud2 with x, y, z (float32) and rgb packed as float32 (what RViz expects)."""
    n = xyz.shape[0]
    rgb = (bgr[:, 2].astype(np.uint32) << 16) | (bgr[:, 1].astype(np.uint32) << 8) | bgr[:, 0].astype(np.uint32)
    buf = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf["x"], buf["y"], buf["z"], buf["rgb"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], rgb
    msg = PointCloud2()
    msg.header = header
    msg.height, msg.width = 1, n
    msg.fields = [PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                  PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                  PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                  PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1)]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.is_dense = True
    msg.data = buf.tobytes()
    return msg


class ThermalDepthSim(Node):
    def __init__(self):
        super().__init__("thermal_depth_sim")
        p = self.declare_parameter
        p("sequence_dir", "")
        p("repo_root", core.default_repo_root())
        p("checkpoint", "checkpoints/eff_liq_rat_64/best_model_ema.pt")
        p("device", "auto")
        p("rate", 5.0)                 # frames per second to publish (0 = as fast as possible)
        p("start", 0)
        p("end", -1)
        p("loop", True)
        p("seq_len", 5)
        p("height", 256)
        p("width", 320)
        p("temporal_ch", 128)
        p("liquid_hidden", 64)
        p("encoder_cache", True)       # encode only the newest frame, reuse the others (same output, ~2.5x faster)
        p("refined_stretch", True)     # percentile-stretch the T-RefNet image for viewing
        p("cloud_stride", 2)           # take every N-th pixel for the point cloud
        p("cloud_color", "thermal")    # thermal | depth
        p("max_depth", 10.0)
        p("publish_gt_cloud", False)
        p("pose_offset", 1)           # poses_T.txt row k belongs to frame k+1 (best fit to the odometry)
        p("world_frame", "world")
        p("camera_frame", "thermal_optical")
        p("depth_vis_min", 0.5)
        p("depth_vis_max", 6.0)
        p("output_dir", "")            # if set: metrics.csv (+ .npy if save_npy)
        p("save_npy", False)
        p("pose_convention", "body")   # body: calibrated body->optical extrinsic; body_axes: axis swap only; optical: as stored
        p("odom", False)               # compute the trajectory from the predicted depth (visual odometry)
        p("odom_method", "icp")        # icp | rgbd | features (corners on the thermal image + depth)
        p("odom_voxel", 0.05)
        p("odom_max_corr", 0.08)
        p("odom_local_map", 3)         # keyframes in the local map (1 = frame-to-keyframe)
        p("odom_reanchor", False)      # after a recording gap (dropped frames / VICON lost) restart the odometry
                                       # from VICON and draw each continuous segment separately (viewing aid)
        p("odom_frame", "thermal_odom")
        p("cloud_frame", "gt")         # gt: cloud follows the VICON pose; odom: cloud follows the odometry pose
        g = lambda n: self.get_parameter(n).value

        seq_dir = g("sequence_dir")
        if not seq_dir:
            raise RuntimeError("Parameter 'sequence_dir' is required (folder containing Thermal/ and Depth_T/).")
        repo = Path(os.path.expanduser(g("repo_root") or core.default_repo_root()))
        if not (repo / "liquid_network").is_dir():
            raise RuntimeError(f"repo_root '{repo}' has no liquid_network/ folder; pass repo_root:=<path to repo>.")
        ckpt = Path(os.path.expanduser(g("checkpoint")))
        if not ckpt.is_absolute():
            ckpt = repo / ckpt

        self.seq = core.ThermalSequence(os.path.expanduser(seq_dir), pose_offset=g("pose_offset"),
                                        pose_convention=g("pose_convention"))
        self.H, self.W = int(g("height")), int(g("width"))
        if self.seq.K is None:
            self.get_logger().warn("cam_T.txt not found: using a guessed 68 deg HFOV pinhole model.")
            f = self.W / (2 * np.tan(np.radians(34)))
            self.K = np.array([[f, 0, self.W / 2], [0, f, self.H / 2], [0, 0, 1]])
        else:
            self.K = core.scale_intrinsics(self.seq.K, (self.seq.height, self.seq.width), (self.H, self.W))

        self.get_logger().info(f"Loading model {ckpt} ...")
        self.est = core.DepthEstimator(repo, ckpt, device=g("device"), seq_len=g("seq_len"),
                                       height=self.H, width=self.W, temporal_ch=g("temporal_ch"),
                                       liquid_hidden=g("liquid_hidden"), cache=bool(g("encoder_cache")))
        self.refined_stretch = bool(g("refined_stretch"))
        self.get_logger().info(
            f"Sequence {self.seq.dir.name}: {len(self.seq)} frames, poses={'yes' if self.seq.poses is not None else 'no'}, "
            f"device={self.est.device}, K=fx {self.K[0, 0]:.1f} fy {self.K[1, 1]:.1f} cx {self.K[0, 2]:.1f} cy {self.K[1, 2]:.1f}")

        self.start = max(0, int(g("start")))
        end = int(g("end"))
        self.end = len(self.seq) if end < 0 else min(end, len(self.seq))
        self.idx = self.start
        self.loop = bool(g("loop"))
        self.world, self.cam = g("world_frame"), g("camera_frame")
        self.cloud_stride, self.cloud_color = int(g("cloud_stride")), g("cloud_color")
        self.max_depth = float(g("max_depth"))
        self.vis_min, self.vis_max = float(g("depth_vis_min")), float(g("depth_vis_max"))
        self.publish_gt_cloud = bool(g("publish_gt_cloud"))
        self.odo = None
        self.odom_frame = g("odom_frame")
        if bool(g("odom")):
            from thermal_depth_sim import odometry
            if g("odom_method") == "features":
                from thermal_depth_sim.feature_odometry import FeatureOdometry
                self.odo = FeatureOdometry(self.K, self.H, self.W)
            else:
                self.odo = odometry.DepthOdometry(self.K, self.H, self.W, method=g("odom_method"),
                                              voxel=float(g("odom_voxel")), max_corr=float(g("odom_max_corr")),
                                              max_depth=min(self.max_depth, 5.0),
                                              local_map_kf=int(g("odom_local_map")))
            self.get_logger().info(f"Visual odometry on: method={g('odom_method')}, publishing /odom/path "
                                   f"and TF {self.world} -> {self.odom_frame}")
        self.prev_raw = None
        # VICON validity and recording gaps (used for the odometry start pose and for odom_reanchor)
        self.vicon_ok, self.gap_events = None, []
        if self.seq.poses is not None and self.odo is not None:     # odometry module needs open3d
            from thermal_depth_sim import odometry as _odo
            G = np.array([self.seq.pose(i) for i in range(len(self.seq))])
            self.vicon_ok = _odo.valid_gt_mask(G[:, :3, 3], rotations=G[:, :3, :3])
            self.gap_events = _odo.detect_gaps(G, self.vicon_ok)
        self.reanchor_at = ({a for _, a in self.gap_events if self.start < a < self.end}
                            if (self.odo is not None and bool(g("odom_reanchor"))) else set())
        if self.reanchor_at:
            self.get_logger().info(f"odom_reanchor: {len(self.reanchor_at)} recording gaps in this range, the red path "
                                   f"restarts from VICON at frames {sorted(int(self.seq.stems[a]) if self.seq.stems[a].isdigit() else a for a in self.reanchor_at)}")
        self.segment = 0
        self.cloud_frame = self.odom_frame if (self.odo is not None and g("cloud_frame") == "odom") else self.cam

        qos = 5
        self.pub = {name: self.create_publisher(Image, topic, qos) for name, topic in [
            ("thermal", "/thermal/image"), ("thermal_raw", "/thermal/image_raw"), ("refined", "/thermal/refined"),
            ("depth", "/depth/predicted"), ("depth_color", "/depth/predicted_color"),
            ("gt", "/depth/ground_truth"), ("gt_color", "/depth/ground_truth_color"), ("err", "/depth/error_color")]}
        self.pub_info = self.create_publisher(CameraInfo, "/camera_info", qos)
        self.pub_cloud = self.create_publisher(PointCloud2, "/camera/points", qos)
        self.pub_cloud_gt = self.create_publisher(PointCloud2, "/camera/points_gt", qos)
        self.pub_path = self.create_publisher(PathMsg, "/camera/path", qos)
        self.pub_odom_path = self.create_publisher(PathMsg, "/odom/path", qos)
        self.pub_segments = self.create_publisher(MarkerArray, "/odom/segments", qos)
        self.markers = MarkerArray()
        self.tf = TransformBroadcaster(self)
        self.path = PathMsg()
        self.path.header.frame_id = self.world
        self.odom_path = PathMsg()
        self.odom_path.header.frame_id = self.world
        self.reset_odometry()

        self.csv = None
        out = os.path.expanduser(g("output_dir")) if g("output_dir") else ""
        self.save_npy = bool(g("save_npy")) and bool(out)
        if out:
            self.out_dir = Path(out)
            (self.out_dir / "depth_pred").mkdir(parents=True, exist_ok=True)
            self.csv_file = open(self.out_dir / "metrics.csv", "w", newline="")
            self.csv = csv.writer(self.csv_file)
            self.csv.writerow(["frame", "abs_rel", "rmse", "mae", "delta1", "infer_ms", "total_ms",
                               "odom_ok", "odom_ms", "odom_x", "odom_y", "odom_z", "gt_x", "gt_y", "gt_z", "odom_segment"])

        self.stats = {"n": 0, "infer": 0.0, "total": 0.0, "odom": 0.0, "abs_rel": [], "odom_err": None,
                      "t0": time.time()}
        rate = float(g("rate"))
        self.timer = self.create_timer(1.0 / rate if rate > 0 else 0.001, self.tick)

    # ------------------------------------------------------------------
    def tick(self):
        if self.idx >= self.end:
            if not self.loop:
                self.get_logger().info("Sequence finished.")
                self.timer.cancel()
                self.report(final=True)
                return
            self.idx = self.start
            self.est.reset()
            self.path.poses.clear()
            self.reset_odometry()
            self.prev_raw = None
            self.get_logger().info("Restarting sequence.")
        t_total = time.perf_counter()
        i = self.idx
        self.idx += 1

        raw = self.seq.read_raw(i)
        frame01 = core.normalize_thermal(raw, self.H, self.W)
        t_inf = time.perf_counter()
        refined, depth = self.est.step(frame01)
        infer_ms = (time.perf_counter() - t_inf) * 1000

        odom = None
        t_odo = time.perf_counter()
        if self.odo is not None:
            if i in self.reanchor_at:
                self.reanchor(i)
            # repeated thermal frames carry no new motion: hold the pose
            dup = odometry_is_duplicate(raw, self.prev_raw)
            self.prev_raw = raw
            odom = self.odo.step(depth, frame01, duplicate=dup)
        odom_ms = (time.perf_counter() - t_odo) * 1000

        stamp = self.get_clock().now().to_msg()
        hdr = Header(stamp=stamp, frame_id=self.cam)
        raw_rs = raw if raw.shape == (self.H, self.W) else core.cv2.resize(raw, (self.W, self.H), interpolation=core.cv2.INTER_AREA)
        thermal_u8 = core.to_u8_percentile(frame01)
        self.pub["thermal"].publish(image_msg(hdr, thermal_u8, "mono8"))
        self.pub["thermal_raw"].publish(image_msg(hdr, raw_rs.astype(np.uint16), "mono16"))
        refined_u8 = (core.refined_to_u8(refined) if self.refined_stretch
                      else (np.clip(refined, 0, 1) * 255).astype(np.uint8))
        self.pub["refined"].publish(image_msg(hdr, refined_u8, "mono8"))
        self.pub["depth"].publish(image_msg(hdr, depth, "32FC1"))
        self.pub["depth_color"].publish(image_msg(hdr, core.colorize_depth(depth, self.vis_min, self.vis_max), "bgr8"))
        self.pub_info.publish(self.camera_info(hdr))

        metrics = None
        gt = self.seq.read_gt(i)
        if gt is not None:
            if gt.shape != (self.H, self.W):
                gt = core.cv2.resize(gt, (self.W, self.H), interpolation=core.cv2.INTER_NEAREST)
            metrics = core.depth_metrics(gt, depth)
            self.pub["gt"].publish(image_msg(hdr, gt, "32FC1"))
            self.pub["gt_color"].publish(image_msg(hdr, core.colorize_depth(gt, self.vis_min, self.vis_max), "bgr8"))
            self.pub["err"].publish(image_msg(hdr, core.colorize_error(gt, depth), "bgr8"))

        xyz, (rows, cols) = core.backproject(depth, self.K, self.cloud_stride, max_depth=self.max_depth)
        if self.cloud_color == "depth":
            colors = core.colorize_depth(depth, self.vis_min, self.vis_max)[rows, cols]
        else:
            colors = np.repeat(thermal_u8[rows, cols][:, None], 3, axis=1)
        self.pub_cloud.publish(cloud_msg(Header(stamp=stamp, frame_id=self.cloud_frame), xyz, colors))
        if self.publish_gt_cloud and gt is not None:
            xyz_g, (rg, cg) = core.backproject(gt, self.K, self.cloud_stride, max_depth=self.max_depth)
            self.pub_cloud_gt.publish(cloud_msg(hdr, xyz_g, np.tile(np.array([[80, 200, 80]], np.uint8), (len(xyz_g), 1))))

        gt_T = self.publish_pose(stamp, i)
        if odom is not None:
            self.publish_odom(stamp, odom["pose"])
            if gt_T is not None and self.seq.poses is not None:
                self.stats["odom_err"] = float(np.linalg.norm(odom["pose"][:3, 3] - gt_T[:3, 3]))

        total_ms = (time.perf_counter() - t_total) * 1000
        s = self.stats
        s["n"] += 1
        s["infer"] += infer_ms
        s["total"] += total_ms
        s["odom"] += odom_ms
        if metrics:
            s["abs_rel"].append(metrics["abs_rel"])
        if self.csv:
            m = metrics or {}
            op = odom["pose"][:3, 3] if odom is not None else ("", "", "")
            gp = gt_T[:3, 3] if (gt_T is not None and self.seq.poses is not None) else ("", "", "")
            fmt = lambda v: v if v == "" else f"{v:.4f}"
            self.csv.writerow([self.seq.stems[i], m.get("abs_rel", ""), m.get("rmse", ""), m.get("mae", ""),
                               m.get("delta1", ""), f"{infer_ms:.1f}", f"{total_ms:.1f}",
                               "" if odom is None else int(odom["ok"]), f"{odom_ms:.1f}" if odom is not None else "",
                               *map(fmt, op), *map(fmt, gp), self.segment if odom is not None else ""])
            if self.save_npy:
                np.save(self.out_dir / "depth_pred" / f"{self.seq.stems[i]}.npy", depth)
        if s["n"] % 20 == 0:
            self.report()

    def camera_info(self, hdr):
        info = CameraInfo()
        info.header = hdr
        info.height, info.width = self.H, self.W
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [float(v) for v in self.K.reshape(-1)]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        P = np.zeros((3, 4))
        P[:3, :3] = self.K
        info.p = [float(v) for v in P.reshape(-1)]
        return info

    def publish_pose(self, stamp, i):
        T = self.seq.pose(i)
        if T is None:
            T = np.eye(4)
        q = rot_to_quat(T[:3, :3])
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.world
        tf.child_frame_id = self.cam
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, T[:3, 3])
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = map(float, q)
        self.tf.sendTransform(tf)

        if self.seq.poses is not None:
            ps = PoseStamped()
            ps.header.stamp, ps.header.frame_id = stamp, self.world
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = map(float, q)
            self.path.poses.append(ps)
            self.path.header.stamp = stamp
            self.pub_path.publish(self.path)
        return T

    def _first_valid(self, i):
        if self.vicon_ok is None:
            return i
        ok = np.flatnonzero(self.vicon_ok[i:self.end])
        return i + int(ok[0]) if len(ok) else i

    def reset_odometry(self):
        if self.odo is None:
            return
        init = self.seq.pose(self._first_valid(self.start))
        self.odo.reset(np.eye(4) if init is None else init)   # start where VICON starts, so both paths overlap
        self.odom_path.poses.clear()
        self.segment = 0
        self.markers = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        self.pub_segments.publish(MarkerArray(markers=[clear]))

    def reanchor(self, i):
        """Recording gap before frame i: keep the finished red segment as a marker, restart from VICON."""
        stamp = self.get_clock().now().to_msg()
        if self.odom_path.poses:
            line = Marker()
            line.header.frame_id, line.header.stamp = self.world, stamp
            line.ns, line.id, line.type, line.action = "odom_segments", self.segment, Marker.LINE_STRIP, Marker.ADD
            line.scale.x = 0.02
            line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.16, 0.16, 0.9
            line.pose.orientation.w = 1.0
            line.points = [ps.pose.position for ps in self.odom_path.poses]
            self.markers.markers.append(line)
        T = self.seq.pose(i)
        dot = Marker()
        dot.header.frame_id, dot.header.stamp = self.world, stamp
        dot.ns, dot.id, dot.type, dot.action = "reanchor", self.segment, Marker.SPHERE, Marker.ADD
        dot.scale.x = dot.scale.y = dot.scale.z = 0.12
        dot.color.r, dot.color.g, dot.color.b, dot.color.a = 1.0, 0.75, 0.1, 1.0
        dot.pose.position.x, dot.pose.position.y, dot.pose.position.z = map(float, T[:3, 3])
        dot.pose.orientation.w = 1.0
        self.markers.markers.append(dot)
        self.pub_segments.publish(self.markers)
        err = (float(np.linalg.norm(self.odo.pose[:3, 3] - T[:3, 3])) if self.odom_path.poses else 0.0)
        self.segment += 1
        self.get_logger().info(f"Recording gap before frame {self.seq.stems[i]}: red path re-anchored to VICON "
                               f"(segment {self.segment}, it was {err:.2f} m off)")
        self.odo.reset(T)
        self.odom_path.poses.clear()
        self.prev_raw = None

    def publish_odom(self, stamp, T):
        q = rot_to_quat(T[:3, :3])
        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.world
        tf.child_frame_id = self.odom_frame
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, T[:3, 3])
        (tf.transform.rotation.x, tf.transform.rotation.y,
         tf.transform.rotation.z, tf.transform.rotation.w) = map(float, q)
        self.tf.sendTransform(tf)
        ps = PoseStamped()
        ps.header.stamp, ps.header.frame_id = stamp, self.world
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, T[:3, 3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = map(float, q)
        self.odom_path.poses.append(ps)
        self.odom_path.header.stamp = stamp
        self.pub_odom_path.publish(self.odom_path)

    def report(self, final=False):
        s = self.stats
        n = max(1, s["n"])
        wall = time.time() - s["t0"]
        ar = f"{np.mean(s['abs_rel']):.4f}" if s["abs_rel"] else "n/a"
        odo = ""
        if self.odo is not None:
            err = f", distance to VICON {s['odom_err']:.2f} m" if s["odom_err"] is not None else ""
            seg = f", segment {self.segment}" if self.reanchor_at else ""
            odo = f" | odom {s['odom'] / n:.1f} ms, lost {self.odo.n_fail}{seg}{err}"
        self.get_logger().info(
            f"{'FINAL ' if final else ''}frames {s['n']} | infer {s['infer'] / n:.1f} ms "
            f"(max model FPS {1000 * n / max(s['infer'], 1e-6):.1f}) | per-frame total {s['total'] / n:.1f} ms | "
            f"published FPS {s['n'] / max(wall, 1e-6):.2f} | mean AbsRel {ar}{odo}")
        if final and self.csv:
            self.csv_file.flush()

    def destroy_node(self):
        if self.csv:
            self.csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ThermalDepthSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.report(final=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
