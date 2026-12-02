"""Evaluation harness: run rollouts, score them, optionally record video.

Run inside the simulation container:

    ./docker/run.sh python3 -m eval.run_eval --rollouts 50
    ./docker/run.sh python3 -m eval.run_eval --rollouts 5 --record

`--record` is off by default on purpose. RGB rendering roughly halves throughput
(0.200 -> ~0.48 s/step, measured), so the pattern that keeps both the numbers
and the pictures affordable is:

    numbers  -> full suite, no --record
    pictures -> a few rollouts with --record, for the report

Scored results and footage therefore come from separate runs. That is deliberate:
mixing them would make the headline numbers depend on whether video was on.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

# Two groups, on purpose.
#
# MARKOVIAN_TASKS are single-stage: the current point cloud largely determines
# the right action. These are the original four, and all appear in the paper's
# Table 1, so results can be put beside its "PD only" column.
#
# HISTORY_TASKS are multi-stage pick-and-place: the correct action depends on
# what has already happened (approach / grasped / transporting / releasing),
# and the object is often occluded by the gripper mid-task. Extension A can
# only help where a single frame is ambiguous, so evaluating solely on
# Markovian tasks would understate it rather than test it. These are also in
# the paper's Table 1.
MARKOVIAN_TASKS = ["lamp_on", "open_microwave", "press_switch", "push_button"]
HISTORY_TASKS = ["put_rubbish_in_bin", "phone_on_base"]
DEFAULT_TASKS = MARKOVIAN_TASKS + HISTORY_TASKS

# Paper Table 1, "PD only" column (2.5M steps) - reference, NOT a target: this
# project trains to 50k steps, about 2% of that.
PAPER_PD_ONLY = {
    "lamp_on": 0.42, "open_microwave": 0.23, "push_button": 0.60,
    "press_switch": 0.40,          # paper lists this as "Flip switch"
    "put_rubbish_in_bin": 0.97, "phone_on_base": 0.98,
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS,
                   help="RLBench task names, snake_case. Default: 4 Markovian "
                        "+ 2 multi-stage tasks (the latter give Extension A a "
                        "fair test). Use --markovian-only for the original 4.")
    p.add_argument("--markovian-only", action="store_true",
                   help="evaluate only the 4 single-stage tasks")
    p.add_argument("--rollouts", type=int, default=50,
                   help="rollouts per task (default 50, as in the roadmap)")
    p.add_argument("--episode-length", type=int, default=100,
                   help="max steps per rollout before counting it a failure")
    p.add_argument("--policy", default="random",
                   help="policy name; 'random'/'zero' until the model exists")
    p.add_argument("--seed", type=int, default=0,
                   help="base seed. Rollout i uses seed+i for BOTH the policy "
                        "and the environment, so every variant faces the same "
                        "episodes - a paired comparison, which at 50 rollouts "
                        "has far more power than independent samples.")
    p.add_argument("--no-collisions", action="store_true",
                   help="skip collision tracking (it costs a few checks/step)")
    p.add_argument("--action-mode", default="joint_velocity",
                   choices=["joint_velocity", "ee_pose_ik"],
                   help="joint_velocity suits the placeholder policies; "
                        "ee_pose_ik is what the graph-diffusion policy needs "
                        "(sim_utils.create_sim_env uses EndEffectorPoseViaIK, "
                        "with an 8-vector action: 7 pose + 1 gripper)")

    rec = p.add_argument_group("recording (off by default: it costs throughput)")
    rec.add_argument("--record", action="store_true",
                     help="record rollouts as video. Enables RGB rendering.")
    rec.add_argument("--record-n", type=int, default=1, metavar="N",
                     help="record only the first N rollouts per task (default 1). "
                          "Recording every rollout is rarely what you want.")
    rec.add_argument("--record-failures", action="store_true",
                     help="also record every failure, not just the first N. "
                          "Failures are usually the informative ones.")
    rec.add_argument("--fps", type=int, default=10)
    rec.add_argument("--save-frames", action="store_true",
                     help="also write individual PNG frames")
    rec.add_argument("--no-mask", action="store_true",
                     help="record RGB only, without the segmentation panel")

    p.add_argument("--out", default="runs/eval",
                   help="output directory (default runs/eval, gitignored)")
    p.add_argument("--tag", default=None,
                   help="label for this run's subdirectory (default: timestamp)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaIK, JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    from eval.collisions import CollisionTracker
    from eval.metrics import format_rate, wilson_interval
    from eval.obs_config import describe, make_obs_config
    from eval.policies import build_policy
    from eval.recording import Recorder

    if args.markovian_only:
        args.tasks = MARKOVIAN_TASKS
    tag = args.tag or time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_config = make_obs_config(record=args.record)
    print(f"run:      {tag}")
    print(f"policy:   {args.policy}  (action mode: {args.action_mode})")
    print(f"record:   {'ON' if args.record else 'off'}"
          + (f" (first {args.record_n}/task"
             + (", plus failures" if args.record_failures else "") + ")"
             if args.record else ""))
    print(f"cameras:  {describe(obs_config)}")
    print(f"out:      {out_dir}")

    arm_mode = (EndEffectorPoseViaIK() if args.action_mode == "ee_pose_ik"
                else JointVelocity())
    env = Environment(
        action_mode=MoveArmThenGripper(arm_mode, Discrete()),
        obs_config=obs_config,
        headless=True,
    )
    t_launch = time.time()
    env.launch()
    launch_s = time.time() - t_launch

    action_shape = env.action_shape[0] if hasattr(env.action_shape, "__len__") else env.action_shape
    tracker = None if args.no_collisions else CollisionTracker(env)
    if tracker is not None and not tracker.available:
        print("  (collision tracking unavailable on this environment)")
        tracker = None
    results = {}
    step_times = []
    t_start = time.time()

    try:
        for task_name in args.tasks:
            try:
                task_cls = name_to_task_class(task_name)
            except Exception as exc:
                print(f"\n{task_name}: SKIPPED ({type(exc).__name__}) - not an RLBench task name")
                results[task_name] = {"error": f"{type(exc).__name__}"}
                continue

            task = env.get_task(task_cls)
            successes = 0
            attempted = 0
            errors = 0
            print(f"\n{task_name}:")

            arm_collisions, grip_contacts, coll_rows = 0, 0, []
            for i in range(args.rollouts):
                policy = build_policy(args.policy, action_shape, seed=args.seed + i)
                # Seed the environment too, not just the policy. RLBench draws
                # object placements from numpy's global RNG, so fixing it here
                # makes rollout i identical across every variant and turns the
                # comparison into a paired one.
                np.random.seed(args.seed + i)
                try:
                    descriptions, obs = task.reset()
                except Exception as exc:
                    print(f"  rollout {i}: reset failed ({type(exc).__name__})")
                    errors += 1
                    continue
                policy.reset()
                attempted += 1
                if tracker is not None:
                    tracker.reset()
                    tracker.refresh_objects()  # handles are rebuilt each reset

                # Record the first N, and optionally any failure. Whether a
                # rollout fails is only known at the end, so when
                # --record-failures is set every rollout is captured and the
                # successful ones past N are discarded at save time.
                recording = args.record and (i < args.record_n or args.record_failures)
                rec = Recorder(fps=args.fps, with_mask=not args.no_mask,
                               save_frames=args.save_frames) if recording else None
                if rec is not None:
                    rec.add(obs)

                success = False
                steps = 0
                for steps in range(1, args.episode_length + 1):
                    action = policy.act(obs)
                    t0 = time.time()
                    try:
                        obs, reward, terminate = task.step(action)
                    except Exception:
                        # IK failures and invalid actions are ordinary outcomes
                        # for a bad policy, not harness bugs: end the episode.
                        step_times.append(time.time() - t0)
                        errors += 1
                        break
                    step_times.append(time.time() - t0)
                    if tracker is not None:
                        tracker.step()
                    if rec is not None:
                        rec.add(obs)
                    if reward is not None and reward > 0:
                        success = True
                    if terminate or success:
                        break

                successes += int(success)
                if tracker is not None:
                    cs = tracker.summary()
                    arm_collisions += cs["arm_collision_steps"]
                    grip_contacts += cs["gripper_contact_steps"]
                    coll_rows.append({"rollout": i, "success": success, **{
                        k: v for k, v in cs.items() if k != "arm_collision_objects"}})

                if rec is not None and len(rec):
                    keep = i < args.record_n or (args.record_failures and not success)
                    if keep:
                        stem = f"{task_name}_{i:03d}_{'success' if success else 'fail'}"
                        rec.save(out_dir, stem, meta={
                            "task": task_name, "rollout": i, "success": success,
                            "steps": steps, "description": descriptions[0] if descriptions else None,
                        })
                    if rec.skipped_no_rgb:
                        print(f"  warning: {rec.skipped_no_rgb} frames had no RGB "
                              f"(obs config and --record disagree)")

                mark = "o" if success else "."
                print(mark, end="", flush=True)
                if (i + 1) % 50 == 0:
                    print()

            lo, hi = wilson_interval(successes, attempted)
            entry = {
                "successes": successes, "attempted": attempted, "errors": errors,
                "success_rate": successes / attempted if attempted else None,
                "wilson95": [lo, hi],
            }
            if tracker is not None and attempted:
                sampled = sum(r["steps_sampled"] for r in coll_rows) or 1
                entry.update({
                    "arm_collision_steps": arm_collisions,
                    "arm_collision_rate": arm_collisions / sampled,
                    "arm_collision_rollouts": sum(
                        1 for r in coll_rows if r["arm_collision_steps"] > 0),
                    "gripper_contact_rate": grip_contacts / sampled,
                    "per_rollout": coll_rows,
                })
            if task_name in PAPER_PD_ONLY:
                entry["paper_pd_only"] = PAPER_PD_ONLY[task_name]
            entry["task_group"] = ("history" if task_name in HISTORY_TASKS
                                   else "markovian")
            results[task_name] = entry
            print(f"\n  {format_rate(successes, attempted)}"
                  + (f"   [paper PD-only: {PAPER_PD_ONLY[task_name]:.2f} @2.5M steps]"
                     if task_name in PAPER_PD_ONLY else "")
                  + (f"   ({errors} step/reset errors)" if errors else ""))
            if tracker is not None and attempted:
                print(f"  arm collisions: {entry['arm_collision_rollouts']}/{attempted}"
                      f" rollouts, {100*entry['arm_collision_rate']:.1f}% of steps"
                      f"   (gripper contact {100*entry['gripper_contact_rate']:.1f}%)")
    finally:
        env.shutdown()

    total_s = time.time() - t_start
    mean_step = sum(step_times) / len(step_times) if step_times else 0.0
    summary = {
        "tag": tag,
        "policy": args.policy,
        "action_mode": args.action_mode,
        "tasks": args.tasks,
        "rollouts_per_task": args.rollouts,
        "episode_length": args.episode_length,
        "record": args.record,
        "cameras": describe(obs_config),
        "seed": args.seed,
        "launch_s": round(launch_s, 2),
        "wall_s": round(total_s, 1),
        "mean_step_s": round(mean_step, 4),
        "steps_per_s": round(1 / mean_step, 2) if mean_step else None,
        "results": results,
        "host": {"platform": platform.platform(), "python": sys.version.split()[0]},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\nwall {total_s:.1f}s   mean step {mean_step:.3f}s"
          f" ({1 / mean_step:.1f}/s)" if mean_step else "")
    print(f"summary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
