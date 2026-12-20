"""Tests of thermal_depth_sim.core: dataset reading, pose conventions, geometry, metrics, model wrapper."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from thermal_depth_sim import core

REPO_ROOT = Path(__file__).resolve().parents[4]
CKPT = REPO_ROOT / "checkpoints/eff_liq_rat_64/best_model_ema.pt"
K = np.array([[200.0, 0, 160.0], [0, 200.0, 128.0], [0, 0, 1]])


def make_sequence(tmp_path, stems=(1, 2, 10), poses=True):
    (tmp_path / "Thermal").mkdir()
    (tmp_path / "Depth_T").mkdir()
    for s in stems:
        cv2.imwrite(str(tmp_path / "Thermal" / f"{s}.png"), np.full((64, 80), 1000 * s, np.uint16))
        np.save(tmp_path / "Depth_T" / f"{s}.npy", np.full((64, 80), float(s), np.float32))
    np.savetxt(tmp_path / "cam_T.txt", (0.5 * K).reshape(1, -1))      # dataset stores K * 0.5
    if poses:
        rows = []
        for k in range(len(stems) - 1):                                # one row fewer than frames
            T = np.eye(4)
            T[0, 3] = k
            rows.append(T[:3].reshape(-1))
        np.savetxt(tmp_path / "poses_T.txt", np.array(rows))
    return tmp_path


def test_frames_are_ordered_numerically_and_paired(tmp_path):
    seq = core.ThermalSequence(make_sequence(tmp_path))
    assert seq.stems == ["1", "2", "10"]                               # not "1", "10", "2"
    assert seq.read_raw(2)[0, 0] == 10000
    assert seq.read_gt(2)[0, 0] == 10.0


def test_intrinsics_are_normalised(tmp_path):
    seq = core.ThermalSequence(make_sequence(tmp_path))
    assert seq.K[2, 2] == 1.0
    np.testing.assert_allclose(seq.K, K)


def test_pose_offset_and_clamping(tmp_path):
    seq = core.ThermalSequence(make_sequence(tmp_path), pose_offset=1, pose_convention="optical")
    assert seq.pose(0)[0, 3] == 0.0                                    # clamped to the first row
    assert seq.pose(1)[0, 3] == 0.0                                    # row 0 belongs to frame 1
    assert seq.pose(2)[0, 3] == 1.0
    assert seq.pose(99)[0, 3] == 1.0                                   # clamped to the last row


def test_no_poses_gives_none(tmp_path):
    seq = core.ThermalSequence(make_sequence(tmp_path, poses=False))
    assert seq.poses is None and seq.pose(0) is None


def test_unknown_pose_convention_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        core.ThermalSequence(make_sequence(tmp_path), pose_convention="nope")


@pytest.mark.parametrize("name", ["body", "body_axes"])
def test_body_from_optical_is_a_rigid_transform_with_camera_looking_forward(name):
    T = core.POSE_CONVENTIONS[name]
    R = T[:3, :3]
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0)
    z_optical_in_body = R[:, 2]                                       # optical z = viewing direction
    assert z_optical_in_body[0] > 0.99                                # = body x (forward)


def test_normalize_thermal_range_and_size():
    raw = np.linspace(0, 16383, 512 * 640).reshape(512, 640).astype(np.uint16)
    out = core.normalize_thermal(raw, 256, 320)
    assert out.shape == (256, 320) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_scale_intrinsics():
    Ks = core.scale_intrinsics(K, (256, 320), (128, 160))
    np.testing.assert_allclose(Ks, [[100, 0, 80], [0, 100, 64], [0, 0, 1]])


def test_backproject_plane_and_pixel_geometry():
    depth = np.full((256, 320), 2.0, np.float32)
    depth[0, 0] = 0.0                                                  # invalid pixel is dropped
    xyz, (rows, cols) = core.backproject(depth, K, stride=1)
    assert len(xyz) == 256 * 320 - 1
    np.testing.assert_allclose(xyz[:, 2], 2.0)
    k = np.flatnonzero((rows == 28) & (cols == 360 - 160 - 40))[0]     # pixel (u=160, v=28)
    np.testing.assert_allclose(xyz[k], [(160 - 160) * 2 / 200, (28 - 128) * 2 / 200, 2.0], atol=1e-6)


def test_depth_metrics():
    gt = np.full((10, 10), 2.0, np.float32)
    m = core.depth_metrics(gt, gt.copy())
    assert m["abs_rel"] == 0 and m["rmse"] == 0 and m["delta1"] == 1
    m = core.depth_metrics(gt, gt * 1.1)
    assert np.isclose(m["abs_rel"], 0.1) and np.isclose(m["rmse"], 0.2, atol=1e-6)
    assert core.depth_metrics(np.zeros((4, 4), np.float32), gt[:4, :4]) is None


def test_refined_to_u8_stretches_and_ignores_border():
    rng = np.random.default_rng(0)
    refined = 0.57 + 0.01 * rng.random((256, 320)).astype(np.float32)
    refined[:2] = 0.84                                                 # bright padding rows
    u8 = core.refined_to_u8(refined)
    assert u8[10:-10, 10:-10].std() > 50                               # uses the full grey range
    assert (np.clip(refined, 0, 1) * 255).astype(np.uint8)[10:-10, 10:-10].std() < 2   # old display


@pytest.mark.skipif(not CKPT.is_file(), reason="checkpoint not available")
def test_encoder_cache_matches_full_window():
    rng = np.random.default_rng(1)
    a = core.DepthEstimator(REPO_ROOT, CKPT, cache=True)
    b = core.DepthEstimator(REPO_ROOT, CKPT, cache=False)
    base = rng.random((256, 320)).astype(np.float32) * 0.05
    for t in range(8):                                                 # covers the padded start
        frame = np.roll(base, 3 * t, axis=1)
        ra, da = a.step(frame)
        rb, db = b.step(frame)
        np.testing.assert_allclose(ra, rb, atol=1e-5)
        np.testing.assert_allclose(da, db, atol=1e-3)
    a.reset()
    assert len(a.bottlenecks) == 0
