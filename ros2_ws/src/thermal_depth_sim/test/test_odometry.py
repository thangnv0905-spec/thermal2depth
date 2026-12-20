"""Tests of thermal_depth_sim.odometry on synthetic data with a known camera motion."""
import numpy as np
import pytest

pytest.importorskip("open3d")
from thermal_depth_sim import odometry  # noqa: E402

H, W = 128, 160
K = np.array([[100.0, 0, 80.0], [0, 100.0, 64.0], [0, 0, 1]])
# room box in world coordinates (optical convention: x right, y down, z forward)
LO, HI = np.array([-2.0, -1.2, -1.0]), np.array([2.5, 1.0, 3.5])   # back wall inside max_depth (5 m)


def rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def render_depth(T):
    """Depth map (z in the camera frame) of the inside of the room box seen from camera pose T."""
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)  # z = 1
    d = rays @ T[:3, :3].T                                             # world directions
    o = T[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d > 0, (HI - o) / d, (LO - o) / d)                # exit distance per axis
    t = np.where(np.isfinite(t) & (t > 0), t, np.inf).min(-1)
    return t.astype(np.float32)                                       # t along a z=1 ray = depth


def pose(x, z, yaw):
    T = np.eye(4)
    T[:3, :3] = rot_y(yaw)
    T[0, 3], T[2, 3] = x, z
    return T


def test_odometry_follows_a_known_motion():
    gt = [pose(0.008 * k, 0.012 * k, 0.4 * k) for k in range(50)]     # 0.72 m path, 20 deg turn
    odo = odometry.DepthOdometry(K, H, W)
    odo.reset(gt[0])
    for k, T in enumerate(gt):
        r = odo.step(render_depth(T))
        assert r["ok"], f"frame {k} rejected"
    err_t = np.linalg.norm(odo.pose[:3, 3] - gt[-1][:3, 3])
    err_r = odometry.rot_angle_deg(np.linalg.inv(gt[-1]) @ odo.pose)
    assert err_t < 0.03 and err_r < 1.0, (err_t, err_r)
    assert odo.n_kf >= 2                                               # keyframes were added on the way


def test_duplicate_frames_hold_the_pose():
    odo = odometry.DepthOdometry(K, H, W)
    odo.reset(pose(0, 0, 0))
    odo.step(render_depth(pose(0, 0, 0)))
    before = odo.pose.copy()
    r = odo.step(render_depth(pose(0.05, 0, 0)), duplicate=True)
    np.testing.assert_array_equal(r["pose"], before)
    assert odo.n_dup == 1


def test_implausible_jump_is_rejected():
    odo = odometry.DepthOdometry(K, H, W)
    odo.reset(pose(0, 0, 0))
    odo.step(render_depth(pose(0, 0, 0)))
    r = odo.step(render_depth(pose(0.6, 0, 0)))                        # 60 cm in one frame
    assert not r["ok"]
    np.testing.assert_allclose(r["pose"], pose(0, 0, 0))


def test_valid_gt_mask_flags_vicon_jumps():
    p = np.zeros((40, 3))
    p[:, 0] = np.linspace(0, 0.4, 40)
    p[20] += [1.0, 0, 0]                                               # single VICON glitch
    m = odometry.valid_gt_mask(p)
    assert not m[20] and m[:20].all() and m[21:].all()


def test_detect_gaps_finds_a_recording_cut():
    T = np.tile(np.eye(4), (100, 1, 1))
    T[:, 0, 3] = np.linspace(0, 1, 100)
    T[60:, 0, 3] += 2.0                                                # frames dropped: 2 m jump
    events = odometry.detect_gaps(T, np.ones(100, bool))
    assert events == [(60, 60)]


def test_umeyama_recovers_a_rigid_transform():
    rng = np.random.default_rng(0)
    src = rng.random((50, 3))
    R, t = rot_y(30), np.array([1.0, -2.0, 0.5])
    s, R_est, t_est = odometry.umeyama(src, src @ R.T + t)
    np.testing.assert_allclose(R_est, R, atol=1e-9)
    np.testing.assert_allclose(t_est, t, atol=1e-9)
    assert s == 1.0
