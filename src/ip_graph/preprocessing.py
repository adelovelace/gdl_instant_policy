"""Demonstration preprocessing, matching the authors' `sample_to_cond_demo`.

Stub signature (3 args) vs deploy.py (called with 2), so `num_points` has a
default of 2048 in the compiled version.
"""

from ip_graph.types import NUM_POINTS, NUM_TRAJ_WAYPOINTS, CondDemo, RawDemo


def sample_to_cond_demo(
    sample: RawDemo,
    num_waypoints: int = NUM_TRAJ_WAYPOINTS,
    num_points: int = NUM_POINTS,
) -> CondDemo:
    """Compress a recorded demonstration into `num_waypoints` conditioning frames.

    Each waypoint's point cloud is subsampled to `num_points` and expressed in
    that waypoint's end-effector frame. `deploy.py` asserts
    `len(result['obs']) == num_waypoints`, so the count is exact, not a maximum.
    """
    raise NotImplementedError("not implemented: deployment path only")
