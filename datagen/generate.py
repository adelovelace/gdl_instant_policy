"""Generate PD-Vanilla and PD-Collision pseudo-demonstration datasets.

    ./docker/run.sh python3 -m datagen.generate --n 200 --out data/pd

Both variants are generated from the **same scenes and the same endpoints**,
differing only in whether colliding segments are repaired. That is what makes
the downstream A/B a controlled comparison rather than two unrelated datasets.

The run prints the collision statistics the report needs: how often vanilla
interpolation drives the gripper through an object, and how much of that the
collision-aware generator removes.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=200, help="trajectories per variant")
    p.add_argument("--out", default="data/pd", help="output directory (gitignored)")
    p.add_argument("--waypoints", type=int, default=10, help="L, demo waypoints")
    p.add_argument("--points", type=int, default=2048, help="points per cloud")
    p.add_argument("--objects", type=int, default=8, help="objects per scene")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--demos-per-task", type=int, default=3,
                   help="trajectories sharing one scene and goal. In-context "
                        "learning needs several demonstrations of the SAME "
                        "pseudo-task: N are shown to the model and one is held "
                        "out as the query. Default 3 = 2 demos + 1 query.")
    p.add_argument("--variants", nargs="+", default=["vanilla", "collision"],
                   choices=["vanilla", "collision"])
    p.add_argument("--stats-only", action="store_true",
                   help="measure collision rates without writing the dataset")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    from datagen.collision import GripperCollisionChecker
    from datagen.scene import random_scene
    from datagen.trajectory import (
        collision_aware_trajectory,
        sample_free_endpoints,
        vanilla_trajectory,
    )

    out_dir = Path(args.out)
    if not args.stats_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    stats = {v: {"colliding_trajectories": 0, "collision_fraction": [],
                 "detours": 0, "resolved": 0} for v in args.variants}
    samples = {v: [] for v in args.variants}
    skipped = 0
    generated = 0
    t0 = time.time()

    for i in range(args.n):
        # One scene and one goal define a pseudo-task; the trajectories within
        # it differ only in where they start. That is what makes them
        # demonstrations OF something rather than unrelated motions.
        scene = random_scene(rng, num_objects=args.objects)
        checker = GripperCollisionChecker(scene.collision_manager())
        targets = [np.array([m.centroid[0], m.centroid[1], m.bounds[1][2]])
                   for m, n in zip(scene.meshes, scene.names) if n != "table"]
        endpoints = sample_free_endpoints(rng, checker, targets=targets)
        if endpoints is None:
            skipped += 1
            continue
        _, T_goal = endpoints

        starts = []
        for _ in range(args.demos_per_task):
            e = sample_free_endpoints(rng, checker, targets=targets)
            if e is not None:
                starts.append(e[0])
        if len(starts) < args.demos_per_task:
            skipped += 1
            continue

        pcd = scene.point_cloud(args.points, rng)

        for variant in args.variants:
            task_paths = []
            for T_start in starts:
                if variant == "vanilla":
                    path = vanilla_trajectory(T_start, T_goal, args.waypoints)
                    frac = checker.collision_fraction(path)
                    report = {"collision_fraction_after": frac,
                              "was_colliding": frac > 0, "detours_inserted": 0,
                              "resolved": frac == 0.0}
                else:
                    path, report = collision_aware_trajectory(
                        T_start, T_goal, checker, args.waypoints)
                task_paths.append(np.stack(path))

                st = stats[variant]
                st["collision_fraction"].append(report["collision_fraction_after"])
                st["colliding_trajectories"] += int(report["collision_fraction_after"] > 0)
                st["detours"] += report["detours_inserted"]
                if report["was_colliding"]:
                    st["resolved"] += int(report["resolved"])

            if not args.stats_only:
                samples[variant].append({
                    "pcd": pcd.astype(np.float32),
                    "T_w_es": np.stack(task_paths).astype(np.float32),
                    "grips": np.tile(
                        np.array([1.0] * (args.waypoints // 2)
                                 + [0.0] * (args.waypoints - args.waypoints // 2),
                                 dtype=np.float32),
                        (args.demos_per_task, 1)),
                })

        generated += 1
        if (i + 1) % max(1, args.n // 10) == 0:
            print(f"  {i+1}/{generated}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\ngenerated {generated} scenes in {time.time()-t0:.0f}s"
          f"  ({(time.time()-t0)/max(1,generated)*1000:.0f} ms/scene)"
          f"  [{skipped} scenes skipped: no collision-free endpoints]\n")
    summary = {"n": generated, "skipped": skipped, "seed": args.seed,
               "demos_per_task": args.demos_per_task, "waypoints": args.waypoints,
               "objects_per_scene": args.objects, "variants": {}}
    for variant in args.variants:
        s = stats[variant]
        fracs = np.array(s["collision_fraction"])
        n_traj = max(1, generated * args.demos_per_task)
        rate = s["colliding_trajectories"] / n_traj
        entry = {
            "colliding_trajectories": s["colliding_trajectories"],
            "colliding_rate": rate,
            "mean_collision_fraction": float(fracs.mean()),
            "detours_inserted": s["detours"],
        }
        summary["variants"][variant] = entry
        print(f"{variant:10s} trajectories with any collision: "
              f"{s['colliding_trajectories']:4d}/{n_traj} ({100*rate:5.1f}%)   "
              f"mean colliding waypoints: {100*fracs.mean():5.1f}%   "
              f"detours: {s['detours']}")

    if {"vanilla", "collision"} <= set(args.variants):
        v = summary["variants"]["vanilla"]["colliding_rate"]
        c = summary["variants"]["collision"]["colliding_rate"]
        removed = (v - c) / v if v else 0.0
        summary["collisions_removed_fraction"] = removed
        print(f"\nExtension B removes {100*removed:.1f}% of colliding trajectories "
              f"({100*v:.1f}% -> {100*c:.1f}%)")

    if not args.stats_only:
        for variant in args.variants:
            path = out_dir / f"pd_{variant}.npz"
            np.savez_compressed(
                path,
                pcds=np.stack([s["pcd"] for s in samples[variant]]),
                T_w_es=np.stack([s["T_w_es"] for s in samples[variant]]),
                grips=np.stack([s["grips"] for s in samples[variant]]),
            )
            print(f"wrote {path}  ({path.stat().st_size/1e6:.1f} MB)")
        (out_dir / "stats.json").write_text(json.dumps(summary, indent=2))
        print(f"wrote {out_dir/'stats.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
