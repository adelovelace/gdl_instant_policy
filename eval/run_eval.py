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
    p.add_argument("--num-demos", type=int, default=2,
                   help="in-context demonstrations per task (paper: 2). They "
                        "are collected once per task and reused for every "
                        "rollout, so the context is fixed while the scene "
                        "varies - that is the generalisation being measured.")
    p.add_argument("--exec-horizon", type=int, default=8,
                   help="how many of the T=8 predicted actions to execute "
                        "before replanning. 8 replans least and is cheapest; "
                        "1 replans every step and reacts fastest.")
    p.add_argument("--diffusion-steps", type=int, default=None,
                   help="override the denoising steps (training default: 4)")
    p.add_argument("--warm-start-history", action="store_true",
                   help="fill the history window with the first observation "
                        "at episode start, instead of letting it fill over the "
                        "first history_len-1 steps. No effect on a "
                        "history_len=1 checkpoint.")
    p.add_argument("--demo-cache", default="runs/demos", metavar="DIR",
                   help="where processed in-context demonstrations are cached "
                        "(default runs/demos). Caching is required for a fair "
                        "comparison, not just for speed: RLBench's demo "
                        "planner is not reproducible from a fixed seed, so "
                        "every variant must be handed the same stored demos.")
    p.add_argument("--refresh-demos", action="store_true",
                   help="re-collect and overwrite the cached demonstrations. "
                        "Changes the context, so results produced before and "
                        "after are no longer paired - use a new --tag.")
    p.add_argument("--resume", action="store_true",
                   help="skip tasks already present in the output's "
                        "summary.json. A six-task sweep runs for hours, so a "
                        "restart should not redo finished work. Seeds are "
                        "derived from --seed alone, so resumed tasks stay "
                        "paired with the ones already done.")
    p.add_argument("--deadband-m", type=float, default=0.004,
                   help="commanded moves smaller than this (metres) are "
                        "skipped rather than sent to the planner, which "
                        "cannot plan a null move (default 4 mm)")
    p.add_argument("--deadband-deg", type=float, default=1.0,
                   help="rotation counterpart of --deadband-m (degrees)")
    p.add_argument("--image-size", type=int, default=128, metavar="PX",
                   help="per-camera render size, square (paper: 128). This is "
                        "NOT a recording-only knob: RLBench derives the point "
                        "cloud from the same render, so raising it changes "
                        "what the policy sees and the rollouts are no longer "
                        "comparable to results recorded at another size. Use "
                        "it for presentable footage, not for scored runs.")
    p.add_argument("--no-collisions", action="store_true",
                   help="skip collision tracking (it costs a few checks/step)")
    p.add_argument("--action-mode", default="joint_velocity",
                   choices=["joint_velocity", "ee_pose_ik", "ee_pose_plan"],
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


def _write_summary(out_dir, tag, args, obs_config, results, launch_s,
                   t_start, step_times, complete: bool, prior=None) -> None:
    """Persist results so far.

    Called after **every task**, not only at the end. A six-task sweep is
    hours long, and writing only at the end meant an interruption - a closed
    laptop, a killed container - destroyed every completed task with it
    (learned the hard way: two finished tasks nearly lost). `complete` records
    whether the sweep reached the end, so a partial file is never mistaken for
    a finished one.

    `prior` carries the timing of the earlier session when --resume is in use.
    Without it, resuming overwrites throughput measured by the session that
    actually did the work: a resumed run that skips every task measures no
    steps at all and would report `mean_step_s` 0.0 over the real figure.
    `wall_s` therefore accumulates across sessions and `mean_step_s` is a
    step-weighted mean, which needs `steps_measured` to be recorded too.
    """
    import json as _json
    import platform as _platform
    import time as _time

    from eval.obs_config import describe as _describe

    prior = prior or {}
    new_n = len(step_times)
    old_n = int(prior.get("steps_measured") or 0)
    old_mean = float(prior.get("mean_step_s") or 0.0)
    total_n = old_n + new_n
    mean_step = (((old_mean * old_n) + sum(step_times)) / total_n
                 if total_n else 0.0)
    wall_s = float(prior.get("wall_s") or 0.0) + (_time.time() - t_start)

    payload = {
        "complete": complete,
        "tag": tag,
        "policy": args.policy,
        "action_mode": args.action_mode,
        "tasks": args.tasks,
        "tasks_done": [k for k in results],
        "rollouts_per_task": args.rollouts,
        "episode_length": args.episode_length,
        "record": args.record,
        "cameras": _describe(obs_config),
        "image_size": args.image_size,
        "seed": args.seed,
        "demo_cache": args.demo_cache,
        "warm_start_history": args.warm_start_history,
        "num_demos": args.num_demos,
        "launch_s": round(launch_s, 2),
        "wall_s": round(wall_s, 1),
        "mean_step_s": round(mean_step, 4),
        "steps_per_s": round(1 / mean_step, 2) if mean_step else None,
        "steps_measured": total_n,
        "resumed": bool(prior),
        "results": results,
        "host": {"platform": _platform.platform(),
                 "python": sys.version.split()[0]},
    }
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(_json.dumps(payload, indent=2))
    tmp.replace(out_dir / "summary.json")   # atomic: never a half-written file


def _sha256(path) -> str:
    """Short checksum of a file, or None if it is not there."""
    import hashlib
    try:
        h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None
    return h[:16]


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _below_deadband(obs, action, tol_m: float, tol_deg: float) -> bool:
    """Is the commanded pose indistinguishable from where the arm already is?"""
    import numpy as _np

    from eval.gd_policy import pose_to_matrix

    try:
        T_now = pose_to_matrix(obs.gripper_pose)
        T_cmd = pose_to_matrix(action[:7])
    except Exception:
        return False
    if _np.linalg.norm(T_cmd[:3, 3] - T_now[:3, 3]) > tol_m:
        return False
    # Rotation angle of the residual, via the trace identity.
    R = T_now[:3, :3].T @ T_cmd[:3, :3]
    cos = _np.clip((_np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(_np.degrees(_np.arccos(cos))) <= tol_deg


def main(argv=None) -> int:
    args = parse_args(argv)

    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import (
        EndEffectorPoseViaIK, EndEffectorPoseViaPlanning, JointVelocity)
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

    obs_config = make_obs_config(record=args.record,
                                 image_size=(args.image_size, args.image_size))
    print(f"run:      {tag}")
    print(f"policy:   {args.policy}  (action mode: {args.action_mode})")
    print(f"record:   {'ON' if args.record else 'off'}"
          + (f" (first {args.record_n}/task"
             + (", plus failures" if args.record_failures else "") + ")"
             if args.record else ""))
    print(f"cameras:  {describe(obs_config)}")
    print(f"out:      {out_dir}")

    # The graph-diffusion policy emits a 7-pose + gripper action, so it only
    # makes sense under EndEffectorPoseViaIK. Selecting it automatically stops
    # a forgotten flag from producing a silent 0% instead of an error.
    # The model predicts WAYPOINT-scale relative transforms: each of the T=8
    # actions spans roughly a tenth of a whole trajectory, because that is how
    # the training targets were built (data.py: inv(T_now) @ q_poses[now+k]
    # over a 10-waypoint path). EndEffectorPoseViaIK solves by Jacobian and
    # rejects a target that far from the current pose - measured: it raises
    # InvalidActionError within ~20 steps. EndEffectorPoseViaPlanning
    # motion-plans to the target instead, which is the executor that matches
    # waypoint-level predictions.
    #
    # collision_checking stays OFF deliberately. With it on, the planner would
    # route around obstacles itself, so a collision-prone policy would score
    # the same as a careful one and Extension B would be unmeasurable. Leaving
    # it off keeps every collision attributable to the policy.
    is_model = args.policy.endswith(".pt") or args.policy.startswith("gd:")
    if is_model and args.action_mode == "joint_velocity":
        print("  (--policy is a checkpoint: forcing --action-mode ee_pose_plan)")
        args.action_mode = "ee_pose_plan"
    if args.action_mode == "ee_pose_plan":
        arm_mode = EndEffectorPoseViaPlanning(collision_checking=False)
    elif args.action_mode == "ee_pose_ik":
        arm_mode = EndEffectorPoseViaIK()
    else:
        arm_mode = JointVelocity()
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
    # Built once: the graph-diffusion policy loads a 1.5 GB checkpoint, so
    # rebuilding it per rollout would cost more than the rollouts themselves.
    pol_kwargs = {}
    if args.policy.endswith(".pt") or args.policy.startswith("gd:"):
        pol_kwargs = dict(exec_horizon=args.exec_horizon,
                          num_demos=args.num_demos,
                          num_diffusion_steps=args.diffusion_steps,
                          warm_start=args.warm_start_history)
    policy = build_policy(args.policy, action_shape, seed=args.seed, **pol_kwargs)
    needs_demos = hasattr(policy, "set_demos")
    print(f"history_len: {getattr(policy, 'history_len', 1)}"
          f"  exec_horizon: {getattr(policy, 'exec_horizon', '-')}")

    results = {}
    prior_timing = None
    if args.resume:
        prior_path = out_dir / "summary.json"
        if prior_path.exists():
            try:
                prev = json.loads(prior_path.read_text())
                done = prev.get("results", {})
                # Keep only tasks that actually produced rollouts; a task that
                # errored is worth retrying.
                results = {k: v for k, v in done.items()
                           if v.get("attempted")}
                if results:
                    # Carry the earlier session's throughput forward, so the
                    # work it measured survives this one (see _write_summary).
                    prior_timing = {
                        k: prev.get(k) for k in
                        ("wall_s", "mean_step_s", "steps_measured")}
                    print(f"resuming: {len(results)} task(s) already done "
                          f"({', '.join(results)})")
            except Exception as exc:
                print(f"  (could not read {prior_path}: {type(exc).__name__}; "
                      "starting fresh)")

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

            if task_name in results:
                r = results[task_name]
                print(f"\n{task_name}: already done "
                      f"({r['successes']}/{r['attempted']}), skipped")
                continue

            task = env.get_task(task_cls)

            # In-context demonstrations, once per task. A fixed seed makes the
            # context identical across variants, so a variant can never win by
            # having drawn easier demos.
            context = None
            demo_sha = None          # the zero/random baselines use no demos
            if needs_demos:
                from eval.gd_policy import (demo_to_context, load_contexts,
                                            save_contexts)

                # Collected once, then reused from disk for every later run and
                # every other variant. RLBench's demo planner does not
                # reproduce from a fixed seed (see save_contexts), so
                # re-collecting would give each variant a different context and
                # a variant could win simply by drawing easier demos. The cache
                # key includes the seed and demo count because those define the
                # context; it deliberately does not include the variant.
                cache = (Path(args.demo_cache)
                         / f"{task_name}_n{args.num_demos}_s{args.seed}.npz")
                if cache.exists() and not args.refresh_demos:
                    context = load_contexts(cache)
                    print(f"  context: {len(context)} demos from cache "
                          f"({cache.name}), "
                          f"{[len(c['obs']) for c in context]} waypoints")
                else:
                    np.random.seed(args.seed + 10_000)
                    try:
                        raw = task.get_demos(args.num_demos, live_demos=True)
                        rng = np.random.default_rng(args.seed)
                        context = [demo_to_context(d, rng) for d in raw]
                    except Exception as exc:
                        print(f"\n{task_name}: SKIPPED - demo collection failed "
                              f"({type(exc).__name__}: {exc})")
                        results[task_name] = {"error": f"demos: {type(exc).__name__}"}
                        continue
                    save_contexts(cache, context)
                    print(f"  context: {len(context)} demos, "
                          f"{[len(c['obs']) for c in context]} waypoints "
                          f"-> cached {cache.name}")
                policy.set_demos(context)
                # Provenance: the cache itself is too large to version, so the
                # checksum travels with the results instead. It is what lets
                # the report assert that two variants were scored against the
                # same demonstrations.
                demo_sha = _sha256(cache)

            successes = 0
            attempted = 0
            errors = 0
            print(f"\n{task_name}:")

            arm_collisions, grip_contacts, coll_rows = 0, 0, []
            err_samples = []
            blocked = 0
            blocked_samples = []
            idle_steps = 0
            idle_rollouts = 0
            for i in range(args.rollouts):
                policy.reseed(args.seed + i)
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
                policy.reset(demos=context)
                attempted += 1
                idle_before = idle_steps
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

                    # Deadband. A stalled policy commands a target a few
                    # millimetres from where the arm already is, and
                    # EndEffectorPoseViaPlanning cannot plan a null move: it
                    # raises "a path could not be found" and the episode dies.
                    # That turned a policy that merely stops into an apparent
                    # harness error (measured: every rollout aborted at step
                    # 18). Below the threshold the step is skipped and counted
                    # as idle, so stalling becomes a number we report instead
                    # of a crash that hides it.
                    if is_model and _below_deadband(obs, action,
                                                    args.deadband_m,
                                                    args.deadband_deg):
                        idle_steps += 1
                        continue

                    t0 = time.time()
                    try:
                        obs, reward, terminate = task.step(action)
                    except Exception as exc:
                        # IK failures and invalid actions are ordinary outcomes
                        # for a bad policy, not harness bugs: end the episode.
                        # The first few messages are kept and printed, though -
                        # "every rollout errored" and "the policy is bad" look
                        # identical in the score alone.
                        step_times.append(time.time() - t0)
                        # An IK or planning failure means the policy commanded
                        # a pose that is unreachable or already in collision.
                        # That is a POLICY outcome, not a harness fault, so it
                        # is counted separately from `errors` (which are reset
                        # and setup failures). Lumping them together made a
                        # policy that drives itself into the table look like a
                        # broken evaluation.
                        if "InvalidActionError" in type(exc).__name__:
                            blocked += 1
                            if len(blocked_samples) < 2:
                                blocked_samples.append(
                                    f"step {steps}: {str(exc)[:160]}")
                        else:
                            errors += 1
                            if len(err_samples) < 3:
                                err_samples.append(
                                    f"step {steps}: {type(exc).__name__}: "
                                    f"{str(exc)[:300]}")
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

                if idle_steps - idle_before > 0.5 * args.episode_length:
                    idle_rollouts += 1

                mark = "o" if success else "."
                print(mark, end="", flush=True)
                if (i + 1) % 50 == 0:
                    print()

            lo, hi = wilson_interval(successes, attempted)
            entry = {
                "demo_sha256": demo_sha,
                "successes": successes, "attempted": attempted, "errors": errors,
                "success_rate": successes / attempted if attempted else None,
                "wilson95": [lo, hi],
                "error_samples": err_samples,
                "idle_steps": idle_steps,
                "idle_rollouts": idle_rollouts,
                "blocked_rollouts": blocked,
                "blocked_samples": blocked_samples,
            }
            for msg in err_samples:
                print(f"\n  error: {msg}")
            if tracker is not None and attempted:
                sampled = sum(r["steps_sampled"] for r in coll_rows) or 1
                entry.update({
                    "arm_collision_steps": arm_collisions,
                    "arm_collision_rate": arm_collisions / sampled,
                    "arm_collision_rollouts": sum(
                        1 for r in coll_rows if r["arm_collision_steps"] > 0),
                    "gripper_contact_rate": grip_contacts / sampled,
                    # Median rather than mean: a single rollout whose arm never
                    # left the home pose contributes a huge distance and would
                    # drag a mean around, while the median reports what a
                    # typical rollout achieved.
                    "min_distance_median": _median(
                        [r["min_distance"] for r in coll_rows
                         if r.get("min_distance") is not None]),
                    "min_distance_best": (
                        min([r["min_distance"] for r in coll_rows
                             if r.get("min_distance") is not None], default=None)),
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
                if entry.get("min_distance_median") is not None:
                    print(f"  closest approach: median "
                          f"{entry['min_distance_median']*100:.1f} cm, "
                          f"best {entry['min_distance_best']*100:.1f} cm")
                if blocked:
                    print(f"  blocked (commanded an unreachable or colliding "
                          f"pose): {blocked}/{attempted} rollouts")
                    for msg in blocked_samples:
                        print(f"    {msg}")
                if entry.get("idle_rollouts"):
                    print(f"  stalled (>50% idle steps): "
                          f"{entry['idle_rollouts']}/{attempted} rollouts")
                _write_summary(out_dir, tag, args, obs_config, results,
                               launch_s, t_start, step_times, complete=False,
                               prior=prior_timing)
                print(f"  arm collisions: {entry['arm_collision_rollouts']}/{attempted}"
                      f" rollouts, {100*entry['arm_collision_rate']:.1f}% of steps"
                      f"   (gripper contact {100*entry['gripper_contact_rate']:.1f}%)")
    finally:
        env.shutdown()

    # One writer for both the per-task and the final summary: two payloads
    # built side by side drift apart, and the end-of-run one used a plain
    # write_text, so a crash mid-write left a truncated file where the
    # per-task path was already atomic.
    _write_summary(out_dir, tag, args, obs_config, results, launch_s,
                   t_start, step_times, complete=True, prior=prior_timing)

    final = json.loads((out_dir / "summary.json").read_text())
    mean_step = final["mean_step_s"]
    if mean_step:
        print(f"\nwall {final['wall_s']:.1f}s   mean step {mean_step:.3f}s"
              f" ({1 / mean_step:.1f}/s)")
    else:
        print(f"\nwall {final['wall_s']:.1f}s   (no steps measured)")
    print(f"summary: {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
