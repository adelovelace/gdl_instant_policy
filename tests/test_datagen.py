"""Extension B tests: the collision-aware generator must actually avoid
collisions, and must stay a controlled comparison against PD-Vanilla."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/src")

from datagen.collision import GripperCollisionChecker, gripper_meshes  # noqa: E402
from datagen.scene import random_scene  # noqa: E402
from datagen.trajectory import (  # noqa: E402
    collision_aware_trajectory,
    interpolate,
    sample_free_endpoints,
    vanilla_trajectory,
)


def test_gripper_geometry_is_a_closed_volume():
    meshes = gripper_meshes()
    assert len(meshes) == 3
    assert all(m.volume > 0 for m in meshes)


def test_interpolation_hits_both_endpoints():
    T0 = np.eye(4)
    T1 = np.eye(4); T1[:3, 3] = [0.1, 0.2, 0.3]
    path = interpolate(T0, T1, 10)
    assert len(path) == 10
    assert np.allclose(path[0], T0, atol=1e-6)
    assert np.allclose(path[-1], T1, atol=1e-6)
    for T in path:
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-6), "SLERP broke orthonormality"


def test_detection_catches_a_pose_inside_an_object():
    """A checker that never reports a collision would make Extension B look
    perfect while doing nothing."""
    rng = np.random.default_rng(0)
    scene = random_scene(rng, num_objects=3)
    checker = GripperCollisionChecker(scene.collision_manager())
    obj = scene.meshes[1]
    T = np.eye(4)
    T[:3, 3] = obj.centroid  # wrist buried in the object
    assert checker.in_collision(T), "collision checker failed to detect an overlap"
    far = np.eye(4); far[:3, 3] = [5.0, 5.0, 5.0]
    assert not checker.in_collision(far), "collision checker reports false positives"


def test_both_variants_share_endpoints_and_shape():
    """The datasets must differ ONLY in collision handling."""
    rng = np.random.default_rng(3)
    scene = random_scene(rng, num_objects=8)
    checker = GripperCollisionChecker(scene.collision_manager())
    targets = [np.array([m.centroid[0], m.centroid[1], m.bounds[1][2]])
               for m, n in zip(scene.meshes, scene.names) if n != "table"]
    ends = sample_free_endpoints(rng, checker, targets=targets)
    assert ends is not None
    T0, T1 = ends
    van = vanilla_trajectory(T0, T1, 10)
    col, _ = collision_aware_trajectory(T0, T1, checker, 10)
    assert len(van) == len(col) == 10, "variants must have identical shapes"
    assert np.allclose(van[0], col[0], atol=1e-6), "start differs"
    assert np.allclose(van[-1], col[-1], atol=1e-6), "goal differs"


def test_collision_aware_is_never_worse_across_many_scenes():
    """Statistical claim, checked rather than asserted in prose."""
    rng = np.random.default_rng(0)
    worse = 0
    van_hits = col_hits = trials = 0
    for _ in range(25):
        scene = random_scene(rng, num_objects=8)
        checker = GripperCollisionChecker(scene.collision_manager())
        targets = [np.array([m.centroid[0], m.centroid[1], m.bounds[1][2]])
                   for m, n in zip(scene.meshes, scene.names) if n != "table"]
        ends = sample_free_endpoints(rng, checker, targets=targets)
        if ends is None:
            continue
        T0, T1 = ends
        v = checker.collision_fraction(vanilla_trajectory(T0, T1, 10))
        path, rep = collision_aware_trajectory(T0, T1, checker, 10)
        c = rep["collision_fraction_after"]
        trials += 1
        van_hits += int(v > 0)
        col_hits += int(c > 0)
        worse += int(c > v + 1e-9)
    assert trials > 0
    assert worse == 0, f"collision-aware was worse on {worse}/{trials} scenes"
    assert col_hits <= van_hits, (
        f"no improvement: vanilla {van_hits}/{trials}, aware {col_hits}/{trials}")


def test_generation_is_deterministic_given_a_seed():
    from datagen.trajectory import sample_endpoints

    a = sample_endpoints(np.random.default_rng(7))
    b = sample_endpoints(np.random.default_rng(7))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_scene_point_cloud_shape_and_finiteness():
    rng = np.random.default_rng(0)
    scene = random_scene(rng, num_objects=4)
    pcd = scene.point_cloud(2048, rng)
    assert pcd.shape == (2048, 3)
    assert np.isfinite(pcd).all()
    assert pcd.dtype == np.float32
