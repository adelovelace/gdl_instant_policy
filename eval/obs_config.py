"""Observation configuration for evaluation.

Rendering dominates the simulator's per-step cost, so what the cameras produce
is the main performance knob. Measured on this machine (docker/bench_sim.py):

    set_all(True)                      0.482 s/step  (2.1 steps/s)
    front+wrist, point cloud + mask    0.200 s/step  (5.0 steps/s)

Instant Policy consumes segmented point clouds and never reads RGB, so the fast
configuration is the correct one for producing numbers. RGB is switched on only
when recording video, and only for the camera being recorded.
"""

from typing import Tuple

from rlbench.observation_config import ObservationConfig

# The camera whose RGB is recorded. Third-person: a wrist view makes it hard to
# see what the gripper is doing relative to the scene, which is the thing you
# look at a video to judge.
RECORD_CAMERA = "front"


def make_obs_config(
    record: bool = False,
    image_size: Tuple[int, int] = (128, 128),
) -> ObservationConfig:
    """Build the evaluation observation config.

    Args:
        record: enable RGB on the recording camera. Costs real time - it is the
            difference between the two rows above - so it defaults to off and
            should be enabled for a few illustrative rollouts, not a whole suite.
        image_size: per-camera render size. The paper uses 128x128.
    """
    cfg = ObservationConfig()
    cfg.set_all(True)

    # Three of RLBench's five cameras are unused: not rendering them is most of
    # the 2.4x speedup.
    for cam in (
        cfg.left_shoulder_camera,
        cfg.right_shoulder_camera,
        cfg.overhead_camera,
    ):
        cam.set_all(False)

    for cam in (cfg.front_camera, cfg.wrist_camera):
        cam.rgb = False
        cam.image_size = image_size

    if record:
        getattr(cfg, f"{RECORD_CAMERA}_camera").rgb = True

    return cfg


def describe(cfg: ObservationConfig) -> str:
    """One-line summary, so a run's log says what it actually rendered."""
    parts = []
    for name in ("left_shoulder", "right_shoulder", "overhead", "front", "wrist"):
        cam = getattr(cfg, f"{name}_camera")
        on = [k for k in ("rgb", "depth", "mask", "point_cloud") if getattr(cam, k)]
        if on:
            parts.append(f"{name}[{'+'.join(on)}]")
    return " ".join(parts) if parts else "(no cameras)"
