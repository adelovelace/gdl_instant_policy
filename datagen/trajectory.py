"""Pseudo-demonstration trajectories: PD-Vanilla and PD-Collision.

PD-Vanilla reproduces the paper: pick a start and a goal gripper pose and
interpolate between them geometrically (linear in translation, SLERP in
rotation). Cheap, unlimited, and - as Extension B is about - happy to pass
straight through objects.

PD-Collision keeps everything else identical and only repairs the segments
that collide, by inserting detour waypoints and re-interpolating. Holding the
rest constant is what makes the two datasets a controlled comparison: any
difference in a trained policy is attributable to collision handling and not
to a different distribution of start poses, goals or scenes.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np

from datagen.collision import GripperCollisionChecker


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation between quaternions (xyzw)."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:  # take the short way round
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta0 * t
    q2 = q1 - q0 * dot
    q2 /= np.linalg.norm(q2)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def _to_quat(R: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot

    return Rot.from_matrix(R).as_quat()


def _from_quat(q: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation as Rot

    return Rot.from_quat(q).as_matrix()


def interpolate(T0: np.ndarray, T1: np.ndarray, num: int) -> List[np.ndarray]:
    """`num` poses from T0 to T1 inclusive."""
    q0, q1 = _to_quat(T0[:3, :3]), _to_quat(T1[:3, :3])
    out = []
    for i in range(num):
        t = i / max(1, num - 1)
        T = np.eye(4)
        T[:3, 3] = (1 - t) * T0[:3, 3] + t * T1[:3, 3]
        T[:3, :3] = _from_quat(_slerp(q0, q1, t))
        out.append(T)
    return out


def interpolate_through(waypoints: Sequence[np.ndarray], num: int) -> List[np.ndarray]:
    """Interpolate through a list of poses, total length `num`."""
    if len(waypoints) < 2:
        return [np.asarray(waypoints[0])] * num
    segs = len(waypoints) - 1
    per = max(2, num // segs)
    path: List[np.ndarray] = []
    for i in range(segs):
        seg = interpolate(waypoints[i], waypoints[i + 1], per)
        path.extend(seg if i == 0 else seg[1:])
    # Resample to exactly `num` so both datasets have identical shapes.
    idx = np.linspace(0, len(path) - 1, num).round().astype(int)
    return [path[i] for i in idx]


def sample_endpoints(
    rng: np.random.Generator,
    workspace: Tuple[float, float] = (0.4, 0.4),
    targets: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """A start and goal gripper pose, both above the table.

    Args:
        targets: object centroids to reach toward. Pseudo-demonstrations are
            reaches *at objects*, not arbitrary free-space motions, and that is
            precisely where a straight interpolation sweeps through whatever
            stands in between. Sampling endpoints uniformly in free space makes
            collisions rare (~3% of trajectories, measured) and Extension B
            pointless; object-directed endpoints make them common.
    """
    from scipy.spatial.transform import Rotation as Rot

    def one() -> np.ndarray:  # noqa: C901
        T = np.eye(4)
        if targets is not None and len(targets):
            # target = [x, y, top_z] of an object. The wrist sits a gripper
            # length above the object's top, so the fingers straddle it: a
            # plausible grasp pose, and low enough that a straight line to the
            # next one actually passes through the clutter in between.
            c = np.asarray(targets[rng.integers(0, len(targets))], float)
            xy = c[:2] + rng.normal(0, 0.015, 2)
            z = c[2] + rng.uniform(0.085, 0.13)
            T[:3, 3] = [xy[0], xy[1], z]
            T[:3, :3] = Rot.from_euler(
                "xyz", [np.pi + rng.normal(0, 0.2), rng.normal(0, 0.2),
                        rng.uniform(0, 2 * np.pi)]).as_matrix()
            return T
        else:
            xy = np.array([
                rng.uniform(-workspace[0] * 0.7, workspace[0] * 0.7),
                rng.uniform(-workspace[1] * 0.7, workspace[1] * 0.7),
            ])
        T[:3, 3] = [
            xy[0], xy[1],
            # Minimum clearance is set by the gripper itself: the fingers
            # reach ~0.065 m from the wrist and the pose is near top-down, so
            # anything below ~0.09 m puts the fingertips through the table.
            rng.uniform(0.10, 0.35),
        ]
        # Mostly top-down, as a tabletop gripper would be.
        T[:3, :3] = Rot.from_euler(
            "xyz", [np.pi + rng.normal(0, 0.25), rng.normal(0, 0.25),
                    rng.uniform(0, 2 * np.pi)]
        ).as_matrix()
        return T

    return one(), one()


def vanilla_trajectory(T0: np.ndarray, T1: np.ndarray, num_waypoints: int = 10):
    """PD-Vanilla: straight geometric interpolation, collisions and all."""
    return interpolate(T0, T1, num_waypoints)


def collision_aware_trajectory(
    T0: np.ndarray,
    T1: np.ndarray,
    checker: GripperCollisionChecker,
    num_waypoints: int = 10,
    max_depth: int = 3,
    probe: int = 8,
) -> Tuple[List[np.ndarray], dict]:
    """PD-Collision: the same endpoints, with colliding segments repaired.

    Repair is recursive and segment-local: a colliding stretch is split by a
    detour waypoint placed between its own endpoints, and each half is then
    repaired in turn. An earlier version inserted every detour just before the
    goal regardless of where the collision was, which re-interpolation then
    smeared across the whole path - it removed only 9% of collisions. Placing
    the detour where the collision actually is removes most of them.

    Deterministic throughout: candidate detours are tried in a fixed order, so
    the dataset is reproducible from the seed alone.
    """
    T0 = np.asarray(T0, float)
    T1 = np.asarray(T1, float)
    before = checker.collision_fraction(interpolate(T0, T1, num_waypoints))
    counter = {"detours": 0}

    def repair(TA: np.ndarray, TB: np.ndarray, depth: int) -> List[np.ndarray]:
        """Waypoints strictly between TA and TB that keep the path clear."""
        seg = interpolate(TA, TB, probe)
        # Endpoints are handled by the caller; only the interior matters here.
        if not checker.trajectory_collisions(seg[1:-1]).any():
            return []
        if depth <= 0:
            return []
        mid = detour_for(TA, TB, checker)
        if mid is None:
            return []
        counter["detours"] += 1
        return repair(TA, mid, depth - 1) + [mid] + repair(mid, TB, depth - 1)

    waypoints = [T0] + repair(T0, T1, max_depth) + [T1]
    path = interpolate_through(waypoints, num_waypoints)
    after = checker.collision_fraction(path)

    return path, {
        "collision_fraction_before": before,
        "collision_fraction_after": after,
        "detours_inserted": counter["detours"],
        "resolved": bool(after == 0.0),
        "was_colliding": bool(before > 0.0),
    }


def sample_free_endpoints(
    rng: np.random.Generator,
    checker: GripperCollisionChecker,
    workspace: Tuple[float, float] = (0.4, 0.4),
    max_tries: int = 40,
    targets: Optional[Sequence[np.ndarray]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Start and goal poses that are themselves collision-free.

    A pseudo-demonstration whose *endpoint* is inside an object is not a path
    problem and no detour can repair it - it is simply a bad sample, and
    leaving such samples in makes Extension B look far less effective than it
    is. Both variants use the same endpoints, so rejecting them here does not
    bias the comparison.
    """
    found = []
    for _ in range(max_tries):
        T, _ = sample_endpoints(rng, workspace, targets=targets)
        if not checker.in_collision(T):
            found.append(T)
            if len(found) == 2:
                return found[0], found[1]
    return None


def detour_for(T_from, T_to, checker: GripperCollisionChecker) -> Optional[np.ndarray]:
    from datagen.collision import detour_waypoint

    return detour_waypoint(T_from, T_to, checker)
