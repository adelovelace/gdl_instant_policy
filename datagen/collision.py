"""Collision checking and avoidance for pseudo-demonstration trajectories.

This is the machinery behind **Extension B**. The paper's pseudo-demonstrations
interpolate geometrically between a start and a goal pose, which can and does
drive the gripper straight through objects. A policy trained on those
trajectories is being taught, implicitly, that passing through solid matter is
normal - so it has no reason to avoid it at test time.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
import trimesh

# A coarse parallel-jaw gripper: a palm and two fingers. Collision geometry
# should be cheap and slightly conservative, not pretty - every pose along
# every candidate path gets tested against it.
GRIPPER_PARTS: Tuple[Tuple[str, Tuple[float, float, float], Tuple[float, float, float]], ...] = (
    ("palm", (0.06, 0.09, 0.03), (0.0, 0.0, 0.015)),
    ("finger_l", (0.02, 0.015, 0.05), (0.0, 0.038, 0.055)),
    ("finger_r", (0.02, 0.015, 0.05), (0.0, -0.038, 0.055)),
)


def gripper_meshes() -> List[trimesh.Trimesh]:
    out = []
    for _, extents, offset in GRIPPER_PARTS:
        m = trimesh.creation.box(extents=extents)
        m.apply_translation(offset)
        out.append(m)
    return out


class GripperCollisionChecker:
    """Tests a gripper pose, or a whole trajectory, against a static scene."""

    def __init__(self, scene_manager: "trimesh.collision.CollisionManager") -> None:
        self.scene = scene_manager
        self._parts = gripper_meshes()
        self._names = [p[0] for p in GRIPPER_PARTS]

    def in_collision(self, T: np.ndarray) -> bool:
        """True if the gripper at pose T overlaps anything in the scene."""
        cm = trimesh.collision.CollisionManager()
        for name, mesh in zip(self._names, self._parts):
            cm.add_object(name, mesh, transform=np.asarray(T, dtype=float))
        return bool(self.scene.in_collision_other(cm))

    def trajectory_collisions(self, poses: Sequence[np.ndarray]) -> np.ndarray:
        """Per-waypoint collision flags for a trajectory."""
        return np.array([self.in_collision(T) for T in poses], dtype=bool)

    def collision_fraction(self, poses: Sequence[np.ndarray]) -> float:
        flags = self.trajectory_collisions(poses)
        return float(flags.mean()) if len(flags) else 0.0


def detour_waypoint(
    T_from: np.ndarray,
    T_to: np.ndarray,
    checker: GripperCollisionChecker,
    lift_steps: Sequence[float] = (0.04, 0.08, 0.12, 0.18),
    lateral_steps: Sequence[float] = (0.0, 0.05, -0.05, 0.09, -0.09),
) -> Optional[np.ndarray]:
    """A collision-free intermediate pose between two poses, or None.

    Deterministic by construction: candidates are tried in a fixed order
    (lift first, then lateral offsets, smallest first) and the first clear one
    wins. A random search would make the dataset unreproducible, and the whole
    point of the PD-Vanilla / PD-Collision comparison is that the two differ
    only in collision handling.

    Lifting is tried before sliding because the scenes are tabletop: going over
    an obstacle is almost always shorter than going around it.
    """
    mid = 0.5 * (np.asarray(T_from, float)[:3, 3] + np.asarray(T_to, float)[:3, 3])
    base = np.asarray(T_from, dtype=float).copy()
    for lift in lift_steps:
        for lateral in lateral_steps:
            cand = base.copy()
            cand[:3, 3] = mid + np.array([0.0, lateral, lift])
            if not checker.in_collision(cand):
                return cand
    return None
