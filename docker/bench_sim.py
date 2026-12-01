"""Measures simulation throughput: the numbers that decide how many evaluation
rollouts are affordable.

A rollout costs one reset plus N environment steps, and each step runs physics
and re-renders every camera. The smoke test only proves the pipeline works; this
reports the rates, so the evaluation budget is based on measurement rather than
on a guess about emulation speed.

Re-run this on any new host (e.g. the HPC) to re-plan with its own numbers.
"""

import statistics
import sys
import time

N_RESETS = 3
N_STEPS = 60


def main() -> int:
    import numpy as np
    from rlbench.environment import Environment
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.observation_config import ObservationConfig
    from rlbench.tasks import LampOn

    # Rendering dominates the per-step cost, and set_all(True) renders every one
    # of RLBench's five cameras with RGB + depth + mask + point cloud. Instant
    # Policy consumes point clouds from far fewer, so "--minimal" measures the
    # configuration the project would actually run.
    minimal = "--minimal" in sys.argv
    obs_config = ObservationConfig()
    obs_config.set_all(True)
    if minimal:
        for cam in (
            obs_config.left_shoulder_camera,
            obs_config.right_shoulder_camera,
            obs_config.overhead_camera,
        ):
            cam.set_all(False)
        # Keep front + wrist, but only the point cloud and mask that the graph
        # construction needs - RGB is never read.
        for cam in (obs_config.front_camera, obs_config.wrist_camera):
            cam.rgb = False
    print(f"config: {'minimal (front+wrist, pcd+mask)' if minimal else 'set_all(True)'}")

    env = Environment(
        action_mode=MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=obs_config,
        headless=True,
    )
    t0 = time.time()
    env.launch()
    launch_s = time.time() - t0
    task = env.get_task(LampOn)

    reset_times = []
    for _ in range(N_RESETS):
        t = time.time()
        task.reset()
        reset_times.append(time.time() - t)

    # Zero velocity: we are timing physics + rendering, not trying to succeed,
    # and a still arm keeps every step's cost comparable.
    action = np.zeros(env.action_shape, dtype=np.float64)
    step_times = []
    for _ in range(N_STEPS):
        t = time.time()
        try:
            task.step(action)
        except Exception as exc:  # noqa: BLE001 - an IK/collision abort still timed a step
            step_times.append(time.time() - t)
            print(f"  (step raised {type(exc).__name__}, still counted)", flush=True)
            continue
        step_times.append(time.time() - t)

    env.shutdown()

    mean_step = statistics.mean(step_times)
    mean_reset = statistics.mean(reset_times)
    print(f"launch:         {launch_s:6.2f}s")
    print(f"reset:          {mean_reset:6.3f}s  (n={len(reset_times)})")
    print(f"step:           {mean_step:6.3f}s  -> {1.0 / mean_step:6.1f} steps/s")
    print(f"step p95:       {sorted(step_times)[int(0.95 * len(step_times)) - 1]:6.3f}s")

    # What this means for the evaluation plan.
    for horizon in (100, 200):
        rollout = mean_reset + horizon * mean_step
        suite = 4 * 50 * rollout
        print(
            f"\n{horizon}-step rollout: {rollout:6.1f}s"
            f"  ->  4 tasks x 50 rollouts = {suite / 60:6.1f} min"
            f" ({suite / 3600:.2f} h) single-process"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
