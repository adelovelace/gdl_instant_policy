"""The data contract, recovered from the authors' released code.

`instant_policy.pyi` is only 12 lines and types the dicts as bare `dict`, so the
actual structure comes from how `deploy.py`, `sim_utils.py` and `utils.py` build
and consume them. Matching it exactly is what lets the released checkpoint and
this reimplementation be evaluated through the same harness - the comparison is
meaningless otherwise.

Conventions throughout (all numpy, not torch):

  T_w_e   [4, 4]  end-effector pose in the world frame
  pcd     [N, 3]  segmented point cloud
  grip    scalar  1.0 open, 0.0 closed   (NB: the *action* uses -1/+1 instead)

The live observation's point cloud is expressed in the **end-effector frame**,
obtained as `transform_pcd(subsample_pcd(pcd_w), inv(T_w_e))`. The pose itself
is still passed in the world frame alongside it.
"""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

try:  # typing_extensions is present via the authors' environment; stdlib on 3.8+
    from typing_extensions import TypedDict
except ImportError:  # pragma: no cover
    from typing import TypedDict  # type: ignore

# Point-cloud size after subsampling (utils.subsample_pcd default).
NUM_POINTS = 2048
# Waypoints each demonstration is compressed to (deploy.py: num_traj_wp).
NUM_TRAJ_WAYPOINTS = 10
# Demonstrations given in context (deploy.py: num_demos).
NUM_DEMOS = 2
# Actions predicted per forward pass (sim_utils: execution_horizon).
PRED_HORIZON = 8
# DDIM steps at inference (deploy.py: set_num_diffusion_steps(4)).
NUM_DIFFUSION_STEPS = 4

# Segmentation hack from sim_utils.get_point_cloud: RLBench mask values above
# this are task objects; below are robot and static scene.
MASK_OBJECT_THRESHOLD = 60

# The three cameras the authors fuse into one point cloud. Note: NOT the wrist
# camera (sim_utils.get_point_cloud).
CAMERAS: Tuple[str, ...] = ("front", "left_shoulder", "right_shoulder")


class RawDemo(TypedDict):
    """A demonstration before compression, as `rl_bench_demo_to_sample` builds it.

    Every list is one entry per timestep of the recorded trajectory.
    """

    pcds: List[np.ndarray]    # each [N_i, 3], world frame, variable N_i
    T_w_es: List[np.ndarray]  # each [4, 4]
    grips: List[float]        # 1.0 open / 0.0 closed


class CondDemo(TypedDict):
    """A demonstration after `sample_to_cond_demo(demo, num_waypoints, num_points)`.

    Compressed to exactly `num_waypoints` entries, point clouds subsampled to
    `num_points` and expressed in each waypoint's end-effector frame.
    """

    obs: List[np.ndarray]     # num_waypoints x [num_points, 3], EE frame
    T_w_es: List[np.ndarray]  # num_waypoints x [4, 4]
    grips: List[float]


class LiveObs(TypedDict):
    """The current observation. Single-element lists, matching the authors'
    format - which is also where a history window would extend (Extension A)."""

    obs: List[np.ndarray]     # [[num_points, 3]] in the EE frame
    T_w_es: List[np.ndarray]  # [[4, 4]] world frame
    grips: List[float]


class FullSample(TypedDict):
    """The single argument to `predict_actions`."""

    demos: List[CondDemo]  # length num_demos
    live: LiveObs


# predict_actions returns (actions, grips):
#   actions [PRED_HORIZON, 4, 4]  RELATIVE EE transforms; the next world pose is
#                                 T_w_e @ actions[j]
#   grips   [PRED_HORIZON, 1]     -1 close, +1 open; executed as
#                                 int((g + 1) / 2 > 0.5)
PredictedActions = Tuple[np.ndarray, np.ndarray]
