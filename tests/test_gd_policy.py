"""Frame-conversion tests for the RLBench bridge.

These run without torch or RLBench: the conversions are pure numpy, and they
are exactly where a silent convention error would cost a whole evaluation run.
"""
import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace")

from eval import gd_policy as NS_MOD  # noqa: E402

NS = vars(NS_MOD)


def _rand_rot(rng):
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_pose_matrix_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        T = np.eye(4)
        T[:3, :3] = _rand_rot(rng)
        T[:3, 3] = rng.normal(size=3)
        pose = NS["matrix_to_pose"](T)
        back = NS["pose_to_matrix"](pose)
        assert np.allclose(back, T, atol=1e-8), "SE(3) roundtrip drifted"


def test_matrix_to_pose_handles_180_degrees():
    """The naive sqrt(1+trace) formula divides by ~0 here."""
    for axis in range(3):
        R = -np.eye(3)
        R[axis, axis] = 1.0          # 180 deg about `axis`
        T = np.eye(4)
        T[:3, :3] = R
        q = NS["matrix_to_pose"](T)[3:]
        assert np.isfinite(q).all()
        assert abs(np.linalg.norm(q) - 1) < 1e-9
        assert np.allclose(NS["pose_to_matrix"](NS["matrix_to_pose"](T)), T, atol=1e-8)


def test_pose_to_matrix_rejects_degenerate_quaternion():
    with pytest.raises(ValueError):
        NS["pose_to_matrix"]([0, 0, 0, 0, 0, 0, 0])


def test_to_ee_frame_is_inverse_transform():
    rng = np.random.default_rng(1)
    T = np.eye(4)
    T[:3, :3] = _rand_rot(rng)
    T[:3, 3] = rng.normal(size=3)
    pts_ee = rng.normal(size=(50, 3))
    pts_w = pts_ee @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(NS["to_ee_frame"](pts_w, T), pts_ee, atol=1e-6)


def test_subsample_exact_count_and_pads_sparse():
    rng = np.random.default_rng(2)
    assert NS["subsample"](rng.normal(size=(10, 3)), 2048, rng).shape == (2048, 3)
    assert NS["subsample"](rng.normal(size=(5000, 3)), 2048, rng).shape == (2048, 3)
    assert NS["subsample"](np.zeros((0, 3)), 2048, rng).shape == (2048, 3)
