"""Observation configuration for evaluation.

The cameras must match the authors', or the policy sees a different scene than
it was trained on. `sim_utils.get_point_cloud` fuses **front + left_shoulder +
right_shoulder**, masked by `mask > 60`, and does **not** use the wrist camera:

    def get_point_cloud(obs, camera_names=('front', 'left_shoulder', 'right_shoulder')):
        ...
        masked_pcd = ordered_pcd[mask > 60]

So this config renders point cloud + mask on those three and nothing else. RGB
and depth stay off because the model reads neither; RGB is switched on only for
the recording camera when `--record` is passed.

Rendering dominates per-step cost, so this is the main performance knob - see
docker/bench_sim.py for measured rates.
"""

from typing import Tuple

from rlbench.observation_config import ObservationConfig

# The cameras the authors fuse. Changing this changes what the policy sees.
POLICY_CAMERAS: Tuple[str, ...] = ("front", "left_shoulder", "right_shoulder")

# Unused by the policy; rendered only to make a watchable video.
RECORD_CAMERA = "front"

# sim_utils.get_point_cloud: RLBench handles above this are task objects.
MASK_OBJECT_THRESHOLD = 60

ALL_CAMERAS = ("left_shoulder", "right_shoulder", "overhead", "front", "wrist")


def make_obs_config(
    record: bool = False,
    image_size: Tuple[int, int] = (128, 128),
) -> ObservationConfig:
    """Build the evaluation observation config.

    Args:
        record: enable RGB on the recording camera. Costs throughput, so it
            defaults to off and belongs on a few illustrative rollouts rather
            than a whole scored suite.
        image_size: per-camera render size (paper: 128x128).
    """
    cfg = ObservationConfig()
    cfg.set_all(False)

    for name in POLICY_CAMERAS:
        cam = getattr(cfg, f"{name}_camera")
        cam.point_cloud = True
        cam.mask = True
        # depth must stay on: RLBench derives the point cloud from it, and with
        # depth=False the point cloud comes back None (verified, not assumed).
        cam.depth = True
        cam.rgb = False
        cam.image_size = image_size

    # Proprioception: the harness needs gripper_pose and gripper_open to build
    # T_w_e and the grip flag (sim_utils.rl_bench_demo_to_sample).
    cfg.joint_positions = True
    cfg.joint_velocities = True
    cfg.gripper_pose = True
    cfg.gripper_open = True
    cfg.gripper_joint_positions = True

    if record:
        getattr(cfg, f"{RECORD_CAMERA}_camera").rgb = True

    return cfg


def describe(cfg: ObservationConfig) -> str:
    """One-line summary, so a run's log records what it actually rendered."""
    parts = []
    for name in ALL_CAMERAS:
        cam = getattr(cfg, f"{name}_camera")
        on = [k for k in ("rgb", "depth", "mask", "point_cloud") if getattr(cam, k)]
        if on:
            parts.append(f"{name}[{'+'.join(on)}]")
    return " ".join(parts) if parts else "(no cameras)"
