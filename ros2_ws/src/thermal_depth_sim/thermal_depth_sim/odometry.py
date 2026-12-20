"""Visual odometry from depth maps (ROS-independent, uses Open3D).

The camera trajectory is computed only from the images: every new depth map (predicted by the
network, or Depth_T for an upper bound) is back-projected to a point cloud and registered against a
local map made of the last few keyframes, already placed in the world frame:

    pose_N = argmin ICP( cloud_N , local_map )      (local_map_kf >= 1)

With local_map_kf = 1 this is classic frame-to-keyframe odometry. Registration is point-to-plane
ICP, coarse-to-fine (a coarse pass with a wide correspondence radius catches fast motion, the fine
pass refines it), with a robust Tukey kernel against wrong depth pixels. Two initial guesses are
tried: the last pose and a constant-velocity prediction; the better fit wins.

Thermal frames that repeat the previous one exactly (the thermal camera is slower than the
recording rate) carry no new information: pass duplicate=True and the pose is held.

Method "rgbd" uses Open3D RGB-D odometry instead (photometric term on the thermal image + depth,
frame-to-keyframe), kept for comparison.

Poses are 4x4 camera-to-world matrices in the optical frame convention (x right, y down, z forward),
the same convention as core.ThermalSequence.pose() and core.backproject().
"""
from collections import deque

import numpy as np
import open3d as o3d

from thermal_depth_sim import core

reg = o3d.pipelines.registration


def rot_angle_deg(T):
    c = (np.trace(T[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class DepthOdometry:
    def __init__(self, K, height, width, method="icp", voxel=0.05, min_depth=0.3, max_depth=5.0,
                 stride=2, max_corr=0.08, kf_trans=0.4, kf_rot_deg=5.0, min_fitness=0.3,
                 max_step_trans=0.15, max_step_rot_deg=10.0, use_velocity=True,
                 local_map_kf=3, coarse=True, coarse_corr=0.25, robust=True, max_fail=3,
                 select=False, select_margin=0.02):
        if method not in ("icp", "rgbd"):
            raise ValueError(f"unknown odometry method '{method}' (icp | rgbd)")
        self.K = np.asarray(K, dtype=np.float64)
        self.H, self.W = int(height), int(width)
        self.method = method
        self.voxel, self.stride = float(voxel), int(stride)
        self.min_depth, self.max_depth = float(min_depth), float(max_depth)
        self.max_corr = float(max_corr)
        self.kf_trans, self.kf_rot = float(kf_trans), float(kf_rot_deg)
        self.min_fitness = float(min_fitness)
        # A hand-held camera moves ~0.5-2 cm per frame (VICON median): larger steps are failures.
        # The limit grows with the number of frames since the last accepted one (held duplicates).
        self.max_step_trans, self.max_step_rot = float(max_step_trans), float(max_step_rot_deg)
        self.use_velocity = bool(use_velocity)
        self.local_map_kf = max(1, int(local_map_kf))
        self.coarse, self.coarse_corr = bool(coarse), float(coarse_corr)
        self.robust = bool(robust)
        self.max_fail = max(1, int(max_fail))
        # Selector: also run the plain frame-to-keyframe ICP (the first version) every frame and keep
        # whichever pose fits the local map better (fitness, then inlier RMSE).
        self.select, self.select_margin = bool(select), float(select_margin)
        self.intrinsic = o3d.camera.PinholeCameraIntrinsic(
            self.W, self.H, self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2])
        self.rgbd_option = o3d.pipelines.odometry.OdometryOption(
            o3d.utility.IntVector([20, 10, 5]), 0.07, self.min_depth, self.max_depth)
        self.reset()

    def reset(self, init_pose=None):
        self.pose = np.eye(4) if init_pose is None else np.asarray(init_pose, dtype=np.float64).copy()
        self.kf_pose = self.pose.copy()
        self.kfs = deque(maxlen=self.local_map_kf)   # (fine cloud, coarse cloud) in world coordinates
        self.map = None                              # (fine, coarse) union of self.kfs
        self.kf_rgbd = None
        self.velocity = np.eye(4)                    # last accepted per-frame motion (camera frame)
        self.since_ok = 1                            # frames since the last accepted registration
        self.fail_run = 0
        self.n_fail = 0
        self.n_kf = 0
        self.n_dup = 0
        self.n_alt = 0                               # frames where the selector kept the plain ICP
        self.last_kf_cloud = None

    # ------------------------------------------------------------------ clouds
    def _cloud(self, depth):
        xyz, _ = core.backproject(depth, self.K, self.stride, min_depth=self.min_depth, max_depth=self.max_depth)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.astype(np.float64)))
        fine = pcd.voxel_down_sample(self.voxel)
        fine.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * self.voxel, max_nn=30))
        fine.orient_normals_towards_camera_location(np.zeros(3))
        coarse = None
        if self.coarse:
            coarse = pcd.voxel_down_sample(2 * self.voxel)
            coarse.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6 * self.voxel, max_nn=30))
            coarse.orient_normals_towards_camera_location(np.zeros(3))
        return fine, coarse

    def apply_correction(self, C):
        """Move the whole odometry state by the world-frame correction C (after a pose-graph update)."""
        self.pose = C @ self.pose
        self.kf_pose = C @ self.kf_pose
        self.kfs = deque(((o3d.geometry.PointCloud(f).transform(C),
                           o3d.geometry.PointCloud(c).transform(C) if c is not None else None)
                          for f, c in self.kfs), maxlen=self.local_map_kf)
        if self.map is not None:
            mf, mc = self.map
            self.map = (o3d.geometry.PointCloud(mf).transform(C),
                        o3d.geometry.PointCloud(mc).transform(C) if mc is not None else None)

    def _add_keyframe(self, frame, pose):
        fine, coarse = frame
        self.last_kf_cloud = fine                    # camera coordinates, used by LoopClosure
        fw = o3d.geometry.PointCloud(fine).transform(pose)
        cw = o3d.geometry.PointCloud(coarse).transform(pose) if coarse is not None else None
        self.kfs.append((fw, cw))
        self.kf_pose = pose.copy()
        self.n_kf += 1
        if len(self.kfs) == 1:
            self.map = (fw, cw)
            return
        mf = o3d.geometry.PointCloud()
        mc = o3d.geometry.PointCloud()
        for f, c in self.kfs:
            mf += f
            if c is not None:
                mc += c
        mf = mf.voxel_down_sample(self.voxel)
        mf.normalize_normals()
        if self.coarse:
            mc = mc.voxel_down_sample(2 * self.voxel)
            mc.normalize_normals()
        self.map = (mf, mc if self.coarse else None)

    def _icp(self, src, dst, corr, init, iters):
        est = (reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=corr))
               if self.robust else reg.TransformationEstimationPointToPlane())
        return reg.registration_icp(src, dst, corr, init, est,
                                    reg.ICPConvergenceCriteria(max_iteration=iters))

    def _register_map(self, frame, guesses):
        """Best world pose for frame among the initial guesses. Returns (T, fitness, rmse)."""
        fine, coarse = frame
        mf, mc = self.map
        if len(fine.points) < 50 or len(mf.points) < 50:
            return guesses[0], 0.0, np.inf
        best = None
        for g in guesses:
            T = g
            if self.coarse and coarse is not None and len(coarse.points) >= 50:
                T = self._icp(coarse, mc, self.coarse_corr, T, 15).transformation
            r = self._icp(fine, mf, self.max_corr, T, 30)
            key = (r.fitness, -r.inlier_rmse)
            if best is None or key > best[0]:
                best = (key, r.transformation, r.fitness, r.inlier_rmse)
        return best[1], best[2], best[3]

    def _select(self, frame, T, fitness, rmse):
        """Compare the map registration with plain point-to-plane ICP against the last keyframe."""
        fine = frame[0]
        kf = self.kfs[-1][0]
        if len(fine.points) < 50 or len(kf.points) < 50:
            return T, fitness
        r = reg.registration_icp(fine, kf, self.max_corr, self.pose, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=30))
        T2 = r.transformation
        if not np.all(np.isfinite(T2)):
            return T, fitness
        # Score both candidates on the same target: the local map, fine resolution.
        ev = reg.evaluate_registration(fine, self.map[0], self.max_corr, T2)
        if ev.fitness > fitness + self.select_margin or (
                ev.fitness > fitness - self.select_margin and ev.inlier_rmse < rmse):
            self.n_alt += 1
            return T2, ev.fitness
        return T, fitness

    # ------------------------------------------------------------------ main step
    def step(self, depth, intensity=None, duplicate=False):
        """Feed one frame. Returns dict(pose=4x4 camera-to-world, ok, quality, keyframe)."""
        if duplicate and (self.map is not None or self.kf_rgbd is not None):
            self.n_dup += 1
            self.since_ok += 1
            return {"pose": self.pose.copy(), "ok": True, "quality": 1.0, "keyframe": False}
        depth = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        if self.method == "rgbd":
            return self._step_rgbd(depth, intensity)

        frame = self._cloud(depth)
        if self.map is None:
            self._add_keyframe(frame, self.pose)
            return {"pose": self.pose.copy(), "ok": True, "quality": 1.0, "keyframe": True}

        guesses = [self.pose]
        if self.use_velocity and not np.allclose(self.velocity, np.eye(4)):
            v = self.velocity
            for _ in range(self.since_ok - 1):           # held duplicates: the camera kept moving
                v = v @ self.velocity
            guesses.append(self.pose @ v)
        T, fitness, rmse = self._register_map(frame, guesses)
        if self.select:
            T, fitness = self._select(frame, T, fitness, rmse)

        step = np.linalg.inv(self.pose) @ T
        ok = bool(np.all(np.isfinite(T))) and fitness >= self.min_fitness
        k = self.since_ok
        kk = min(k, 3)                                       # repeated frames hide motion, but cap the slack
        if ok and (np.linalg.norm(step[:3, 3]) > self.max_step_trans * kk or rot_angle_deg(step) > self.max_step_rot * kk):
            ok = False                                       # implausible jump
        if not ok:
            self.n_fail += 1
            self.fail_run += 1
            self.since_ok += 1
            if self.fail_run >= self.max_fail:
                # Lost for several frames: restart the local map from this frame at the held pose.
                self.kfs.clear()
                self._add_keyframe(frame, self.pose)
                self.velocity = np.eye(4)
                self.fail_run, self.since_ok = 0, 1
                return {"pose": self.pose.copy(), "ok": False, "quality": fitness, "keyframe": True}
            return {"pose": self.pose.copy(), "ok": False, "quality": fitness, "keyframe": False}

        # per-frame velocity (spread over the frames since the last accepted one)
        self.velocity = step if k == 1 else _fractional(step, 1.0 / k)
        self.pose = T
        self.fail_run, self.since_ok = 0, 1
        rel = np.linalg.inv(self.kf_pose) @ T
        new_kf = (np.linalg.norm(rel[:3, 3]) > self.kf_trans or rot_angle_deg(rel) > self.kf_rot
                  or fitness < 2 * self.min_fitness)
        if new_kf:
            self._add_keyframe(frame, T)
        return {"pose": T.copy(), "ok": True, "quality": fitness, "keyframe": new_kf}

    def _step_rgbd(self, depth, intensity):
        gray = intensity.astype(np.float32)
        lo, hi = np.percentile(gray, 1), np.percentile(gray, 99)
        gray = np.clip((gray - lo) / (hi - lo + 1e-8), 0, 1)
        color = o3d.geometry.Image(np.ascontiguousarray(np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)))
        frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color, o3d.geometry.Image(depth), depth_scale=1.0, depth_trunc=self.max_depth,
            convert_rgb_to_intensity=True)
        if self.kf_rgbd is None:
            self.kf_rgbd, self.kf_pose, self.n_kf = frame, self.pose.copy(), self.n_kf + 1
            return {"pose": self.pose.copy(), "ok": True, "quality": 1.0, "keyframe": True}
        kf_inv = np.linalg.inv(self.kf_pose)
        ok, T, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
            frame, self.kf_rgbd, self.intrinsic, kf_inv @ self.pose,
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(), self.rgbd_option)
        new_pose = self.kf_pose @ T
        step = np.linalg.inv(self.pose) @ new_pose
        k = self.since_ok
        if not ok or not np.all(np.isfinite(T)) or np.linalg.norm(step[:3, 3]) > self.max_step_trans * k \
                or rot_angle_deg(step) > self.max_step_rot * k:
            self.n_fail += 1
            self.kf_rgbd, self.kf_pose, self.n_kf = frame, self.pose.copy(), self.n_kf + 1
            self.since_ok = 1
            return {"pose": self.pose.copy(), "ok": False, "quality": 0.0, "keyframe": True}
        self.pose, self.since_ok = new_pose, 1
        rel = kf_inv @ new_pose
        new_kf = np.linalg.norm(rel[:3, 3]) > self.kf_trans or rot_angle_deg(rel) > self.kf_rot
        if new_kf:
            self.kf_rgbd, self.kf_pose, self.n_kf = frame, new_pose.copy(), self.n_kf + 1
        return {"pose": new_pose.copy(), "ok": True, "quality": 1.0, "keyframe": new_kf}


class LoopClosure:
    """Pose graph over the odometry keyframes with ICP loop closures (Open3D global optimisation).

    Wraps a DepthOdometry: every keyframe becomes a node, consecutive keyframes are linked by the
    odometry, and when the camera comes back near an old keyframe (estimated distance < radius,
    viewing directions within max_angle) the two keyframe clouds are registered; a good fit adds a
    loop edge and the graph is optimised. The odometry state is then moved onto the corrected graph,
    so the output stays causal (usable online, frame by frame).
    """

    def __init__(self, odo, min_gap=15, radius=1.5, max_angle=45.0, min_fitness=0.5,
                 max_candidates=3, max_correction=(1.5, 30.0)):
        self.odo = odo
        self.min_gap, self.radius, self.max_angle = int(min_gap), float(radius), float(max_angle)
        self.min_fitness, self.max_candidates = float(min_fitness), int(max_candidates)
        self.max_correction = max_correction
        self.done = []            # optimised poses of the segments closed by earlier resets
        self.frame_kf = []
        self.reset()

    def reset(self, init_pose=None):
        """Start a new segment (the finished one keeps its optimised trajectory)."""
        if self.frame_kf:
            self.done.extend(self.final_trajectory(current_only=True))
        self.odo.reset(init_pose)
        self.graph = reg.PoseGraph()
        self.clouds = []          # camera-frame keyframe clouds
        self.n_loops = 0
        self.frame_kf = []        # per frame: (keyframe id, pose relative to that keyframe)

    @property
    def pose(self):
        return self.odo.pose

    def _node_pose(self, k):
        return np.asarray(self.graph.nodes[k].pose)

    def _icp_pair(self, src, dst, init):
        corr = self.odo.max_corr
        T = init
        for c, it in ((4 * corr, 20), (2 * corr, 20), (corr, 30)):
            r = reg.registration_icp(src, dst, c, T,
                                     reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=c)),
                                     reg.ICPConvergenceCriteria(max_iteration=it))
            T = r.transformation
        return r

    def _info(self, src, dst, T):
        return reg.get_information_matrix_from_point_clouds(src, dst, self.odo.max_corr, T)

    def step(self, depth, intensity=None, duplicate=False):
        r = self.odo.step(depth, intensity, duplicate)
        if r["keyframe"] and self.odo.last_kf_cloud is not None:
            self._add_keyframe(r)
            r["pose"] = self.odo.pose.copy()
        k = len(self.clouds) - 1
        self.frame_kf.append((k, np.linalg.inv(self._node_pose(k)) @ r["pose"]))
        return r

    def _add_keyframe(self, r):
        cloud = self.odo.last_kf_cloud
        pose = self.odo.kf_pose.copy()
        k = len(self.clouds)
        self.graph.nodes.append(reg.PoseGraphNode(pose))
        self.clouds.append(cloud)
        if k == 0:
            return
        prev = self._node_pose(k - 1)
        T = np.linalg.inv(prev) @ pose                       # node k expressed in node k-1
        if r["ok"]:
            info = self._info(cloud, self.clouds[k - 1], T)
        else:
            info = np.eye(6) * 1e-2                          # tracking was lost: the link is a guess
        self.graph.edges.append(reg.PoseGraphEdge(k, k - 1, T, info, uncertain=False))
        if self._detect_loops(k, pose):
            self._optimise()

    def _detect_loops(self, k, pose):
        if k <= self.min_gap:
            return False
        P = np.array([np.asarray(n.pose) for n in list(self.graph.nodes)[: k - self.min_gap]])
        d = np.linalg.norm(P[:, :3, 3] - pose[:3, 3], axis=1)
        cos = P[:, :3, 2] @ pose[:3, 2]                      # optical axes
        cand = np.flatnonzero((d < self.radius) & (cos > np.cos(np.radians(self.max_angle))))
        cand = cand[np.argsort(d[cand])][: self.max_candidates]
        found = False
        for i in cand:
            init = np.linalg.inv(P[i]) @ pose
            res = self._icp_pair(self.clouds[k], self.clouds[i], init)
            if res.fitness < self.min_fitness:
                continue
            corr = np.linalg.inv(init) @ res.transformation
            if (np.linalg.norm(corr[:3, 3]) > self.max_correction[0]
                    or rot_angle_deg(corr) > self.max_correction[1]):
                continue
            info = self._info(self.clouds[k], self.clouds[i], res.transformation)
            self.graph.edges.append(reg.PoseGraphEdge(k, int(i), res.transformation, info, uncertain=True))
            self.n_loops += 1
            found = True
        return found

    def _optimise(self):
        k = len(self.clouds) - 1
        before = self._node_pose(k)
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
        reg.global_optimization(
            self.graph, reg.GlobalOptimizationLevenbergMarquardt(),
            reg.GlobalOptimizationConvergenceCriteria(),
            reg.GlobalOptimizationOption(max_correspondence_distance=self.odo.max_corr,
                                         edge_prune_threshold=0.25, preference_loop_closure=1.0,
                                         reference_node=0))
        C = self._node_pose(k) @ np.linalg.inv(before)
        self.odo.apply_correction(C)

    def final_trajectory(self, current_only=False):
        """Every frame re-attached to its optimised keyframe (smoothed, non-causal)."""
        cur = [self._node_pose(k) @ rel for k, rel in self.frame_kf]
        return np.array(cur if current_only else self.done + cur)


def _fractional(T, f):
    """T**f for a rigid transform (rotation by axis-angle scaling, translation scaled)."""
    from scipy.spatial.transform import Rotation
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(Rotation.from_matrix(T[:3, :3]).as_rotvec() * f).as_matrix()
    out[:3, 3] = T[:3, 3] * f
    return out


def is_duplicate(raw, prev_raw):
    """True when a thermal frame repeats the previous one exactly (camera slower than the recording)."""
    return prev_raw is not None and raw.shape == prev_raw.shape and np.array_equal(raw, prev_raw)


# --------------------------------------------------------------------------------------------
# Trajectory evaluation helpers
# --------------------------------------------------------------------------------------------
def valid_gt_mask(positions, window=5, max_dev=0.15, rotations=None, max_rot_dev=15.0):
    """Flag VICON samples that jump away from their neighbours (tracking loss / marker swaps).

    A sample is valid when it lies within max_dev metres of the median of the surrounding
    2*window+1 samples and, when rotations (N,3,3) are given, when its orientation is within
    max_rot_dev degrees of more than half of those neighbours (rejects orientation flips).
    """
    n = len(positions)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        lo, hi = max(0, i - window), min(n, i + window + 1)
        med = np.median(positions[lo:hi], axis=0)
        mask[i] = np.linalg.norm(positions[i] - med) <= max_dev
    if rotations is not None:
        R = np.asarray(rotations)
        cos_lim = np.cos(np.radians(max_rot_dev))
        for i in range(n):
            if not mask[i]:
                continue
            lo, hi = max(0, i - window), min(n, i + window + 1)
            # cos(angle) between R_i and R_j = (trace(R_i^T R_j) - 1) / 2
            c = (np.einsum("ij,kij->k", R[i], R[lo:hi]) - 1.0) / 2.0
            mask[i] = (c >= cos_lim).sum() * 2 > (hi - lo)
    return mask


def detect_gaps(gt_T, mask, trans=0.2, rot=20.0, per_frame_trans=0.03, per_frame_rot=4.0, max_invalid=10,
                merge=30):
    """Recording gaps (dropped frames) and VICON drop-outs, as (bad_start, anchor) frame pairs.

    Between two consecutive valid VICON samples a and b (k = b - a frames apart) a hand-held camera
    moves at most ~3 cm and ~5 deg per frame (99th percentile over the dataset). A jump larger than
    trans + per_frame_trans * k metres or rot + per_frame_rot * k degrees, or more than max_invalid
    invalid samples in a row, means the images on both sides do not overlap: odometry cannot bridge it.

    Jumps closer than `merge` frames are one event (a cut is usually followed by VICON flicker):
    VICON is unreliable on [bad_start, anchor) and the odometry can restart from VICON at `anchor`,
    the frame after the last jump of the cluster.
    """
    v = np.flatnonzero(mask)
    jumps = []
    for a, b in zip(v[:-1], v[1:]):
        k = int(b - a)
        d = float(np.linalg.norm(gt_T[b, :3, 3] - gt_T[a, :3, 3]))
        r = rot_angle_deg(np.linalg.inv(gt_T[a]) @ gt_T[b])
        if k > max_invalid or d > trans + per_frame_trans * k or r > rot + per_frame_rot * k:
            jumps.append((int(a) + 1, int(b)))
    events = []
    for start, b in jumps:
        if events and start - events[-1][1] < merge:
            events[-1] = (events[-1][0], b)
        else:
            events.append((start, b))
    return events


def segment_errors(est_T, gt_T, mask, events, first, min_frames=50, min_length=0.5):
    """Per-segment errors of a trajectory re-anchored to VICON after every gap event.

    Segment k runs from anchor_k to the start of the next gap; frames inside a gap event are not
    scored. Only segments with >= min_frames valid frames and a VICON path >= min_length metres count.
    Returns (list of per-segment dicts, aggregate dict).
    """
    n = len(est_T)
    spans, s0 = [], first
    for bad_start, anchor in events:
        if anchor <= first:
            continue
        spans.append((s0, max(s0, min(bad_start, n))))
        s0 = anchor
    spans.append((s0, n))
    segs = []
    for a, b in spans:
        m = np.zeros(n, dtype=bool)
        m[a:b] = mask[a:b]
        idx = np.flatnonzero(m)
        if len(idx) < min_frames:
            continue
        g, e = gt_T[idx, :3, 3], est_T[idx, :3, 3]
        length = sum(np.linalg.norm(g[j + 1] - g[j]) for j in range(len(idx) - 1) if idx[j + 1] - idx[j] == 1)
        if length < min_length:
            continue
        err = np.linalg.norm(e - g, axis=1)
        rpe_t, rpe_r = relative_errors(est_T, gt_T, m)
        segs.append({"start": int(a), "end": int(b), "frames": int(len(idx)), "length": float(length),
                     "ate_rmse": float(np.sqrt(np.mean(err ** 2))), "final_err": float(err[-1]),
                     "drift_pct": float(100 * err[-1] / length),
                     "rot_err_final_deg": rot_angle_deg(np.linalg.inv(gt_T[idx[-1]]) @ est_T[idx[-1]]),
                     "rpe50_trans": rpe_t, "rpe50_rot_deg": rpe_r})
    if not segs:
        return segs, {}
    w = np.array([s["frames"] for s in segs], dtype=float)
    L = np.array([s["length"] for s in segs])
    agg = {
        "segments": len(segs),
        "segment_frames": int(w.sum()),
        "segment_length_m": float(L.sum()),
        "seg_ate_rmse": float(np.sqrt(np.sum(w * np.array([s["ate_rmse"] for s in segs]) ** 2) / w.sum())),
        # drift: final errors summed over segments / VICON length summed over segments
        "seg_drift_pct": float(100 * sum(s["final_err"] for s in segs) / L.sum()),
        "seg_drift_median_pct": float(np.median([s["drift_pct"] for s in segs])),
        "seg_rot_final_deg_mean": float(np.mean([s["rot_err_final_deg"] for s in segs])),
    }
    return segs, agg


def umeyama(src, dst, with_scale=False):
    """Least-squares similarity transform mapping src (N,3) onto dst (N,3). Returns (s, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum()) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def path_length(positions):
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()) if len(positions) > 1 else 0.0


def relative_errors(est_T, gt_T, mask, delta=50):
    """Relative pose error over `delta` frames (both ends valid): median translation (m) and rotation (deg)."""
    te, re = [], []
    for i in range(0, len(est_T) - delta):
        if not (mask[i] and mask[i + delta]):
            continue
        dG = np.linalg.inv(gt_T[i]) @ gt_T[i + delta]
        dE = np.linalg.inv(est_T[i]) @ est_T[i + delta]
        e = np.linalg.inv(dG) @ dE
        te.append(np.linalg.norm(e[:3, 3]))
        re.append(rot_angle_deg(e))
    if not te:
        return float("nan"), float("nan")
    return float(np.median(te)), float(np.median(re))


def trajectory_errors(est, gt, mask, est_T=None, gt_T=None):
    """ATE (m) of est vs gt on frames where mask is True.

    Returns raw ATE (both trajectories start at the same pose), ATE after rigid alignment,
    the scale found by a similarity alignment, path lengths and, when full poses are given,
    the final orientation error and the relative pose error over 50 frames.
    """
    e, g = est[mask], gt[mask]
    raw = np.linalg.norm(e - g, axis=1)
    _, R, t = umeyama(e, g)
    aligned = (R @ e.T).T + t
    al = np.linalg.norm(aligned - g, axis=1)
    s, _, _ = umeyama(e, g, with_scale=True)
    # GT path length without the jumps: sum steps only between consecutive valid samples.
    idx = np.flatnonzero(mask)
    gt_len = sum(np.linalg.norm(gt[b] - gt[a]) for a, b in zip(idx[:-1], idx[1:]) if b - a == 1)
    out = {
        "frames": int(mask.sum()),
        "ate_raw_rmse": float(np.sqrt(np.mean(raw ** 2))),
        "ate_raw_final": float(raw[-1]),
        "ate_aligned_rmse": float(np.sqrt(np.mean(al ** 2))),
        "sim3_scale": s,
        "gt_length": float(gt_len),
        "est_length": path_length(e),
        "align_R": R,
        "align_t": t,
    }
    if est_T is not None and gt_T is not None:
        last = idx[-1]
        out["rot_err_final_deg"] = rot_angle_deg(np.linalg.inv(gt_T[last]) @ est_T[last])
        out["rpe50_trans"], out["rpe50_rot_deg"] = relative_errors(est_T, gt_T, mask)
    return out
