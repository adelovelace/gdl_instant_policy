"""Checks that the container can do what the project actually needs:
launch RLBench headless, reset a task, and read back a segmented point cloud.

This is the step that fails on macOS with CoppeliaSim 4.10 (the scene loads with
zero objects, so the Panda handle is missing). If it passes here, the evaluation
pipeline has a working home.
"""

import sys
import time

_T0 = time.time()


def log(msg: str) -> None:
    """Timestamped progress: emulation is slow, so knowing where the time goes
    is what tells us whether a full evaluation run is feasible here."""
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def main() -> int:
    log("importing rlbench")
    from rlbench.environment import Environment
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.observation_config import ObservationConfig
    from rlbench.tasks import LampOn

    log("building environment")
    obs_config = ObservationConfig()
    obs_config.set_all(True)

    env = Environment(
        action_mode=MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=obs_config,
        headless=True,
    )
    log("launching CoppeliaSim (slowest step under emulation)")
    env.launch()
    log("env launched")

    task = env.get_task(LampOn)
    log("task object created")
    descriptions, obs = task.reset()
    log(f"task reset: {descriptions[0]}")

    checks = {
        "front_point_cloud": obs.front_point_cloud,
        "front_mask": obs.front_mask,
        "wrist_point_cloud": obs.wrist_point_cloud,
        "gripper_pose": obs.gripper_pose,
    }
    ok = True
    for name, value in checks.items():
        if value is None:
            print(f"  {name}: MISSING", flush=True)
            ok = False
        else:
            print(f"  {name}: {getattr(value, 'shape', value)}", flush=True)

    # A point cloud of all zeros means rendering silently produced nothing.
    pc = obs.front_point_cloud
    if pc is not None and not pc.any():
        print("  front_point_cloud is all zeros -- rendering produced nothing", flush=True)
        ok = False

    env.shutdown()
    log("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
