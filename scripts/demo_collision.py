"""Extension B, made visible: one pseudo-task, both generators, side by side.

    ./docker/run.sh python3 scripts/demo_collision.py --out figures

The dataset statistics (13.76% -> 1.49% colliding trajectories) are the real
evidence for Extension B, but they are a table, and a table does not show what
"colliding" means. This renders a single pseudo-task twice from the *same*
scene and the *same* endpoints - which is the whole point of the controlled
A/B - so the only difference on screen is the repair:

    left   PD-Vanilla     straight interpolation, driving the gripper through
                          whatever is in the way
    right  PD-Collision   the same endpoints, with colliding stretches split
                          by detour waypoints until the path is clear

Colliding waypoints are marked, and the gripper is drawn at the worst one in
each panel, so the penetration is literal rather than implied.

Scenes are searched rather than assumed: most random scenes produce a clean
straight path, and a demo of a trajectory that never collided would show
nothing. --seed fixes the search, so the figure is reproducible.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

from datagen.collision import GripperCollisionChecker, gripper_meshes  # noqa: E402
from datagen.scene import random_scene  # noqa: E402
from datagen.trajectory import (collision_aware_trajectory,  # noqa: E402
                                sample_free_endpoints, vanilla_trajectory)

# The project palette, so the demo reads as part of the same system as the
# report figures and the deck.
INK = "#11182A"
BLUE = "#2F6FED"
ORANGE = "#E8833A"
SURFACE = "#F7F8F4"
GREY = "#B9BFB4"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0,
                   help="base seed for the scene search")
    p.add_argument("--objects", type=int, default=8,
                   help="objects per scene (dataset default: 8)")
    p.add_argument("--waypoints", type=int, default=10, help="L")
    p.add_argument("--tries", type=int, default=400,
                   help="scenes to search for one whose straight-line path "
                        "collides and whose repair succeeds")
    p.add_argument("--min-collisions", type=int, default=2,
                   help="require at least this many colliding waypoints, so "
                        "the figure shows a stretch rather than a graze")
    p.add_argument("--out", default="figures", help="output directory")
    p.add_argument("--stem", default="fig4_collision_demo")
    return p.parse_args(argv)


def find_example(args):
    """Search for a scene that actually exercises the repair.

    Returns the first scene whose vanilla path collides on >= --min-collisions
    waypoints AND whose collision-aware path is clean. Both halves matter: a
    scene the repair cannot fix would misrepresent the extension, and one that
    never collided would not show it at all.
    """
    for i in range(args.tries):
        rng = np.random.default_rng(args.seed + i)
        scene = random_scene(rng, num_objects=args.objects)
        checker = GripperCollisionChecker(scene.collision_manager())
        targets = [np.array([m.centroid[0], m.centroid[1], m.bounds[1][2]])
                   for m, n in zip(scene.meshes, scene.names) if n != "table"]
        ends = sample_free_endpoints(rng, checker, targets=targets)
        if ends is None:
            continue
        T0, T1 = ends
        van = vanilla_trajectory(T0, T1, args.waypoints)
        hits_v = checker.trajectory_collisions(van)
        if int(hits_v.sum()) < args.min_collisions:
            continue
        col, stats = collision_aware_trajectory(T0, T1, checker,
                                                num_waypoints=args.waypoints)
        hits_c = checker.trajectory_collisions(col)
        if int(hits_c.sum()) == 0:
            return dict(scene=scene, checker=checker, seed=args.seed + i,
                        van=van, hits_v=hits_v, col=col, hits_c=hits_c,
                        detours=stats["detours_inserted"],
                        frac_before=stats["collision_fraction_before"],
                        frac_after=stats["collision_fraction_after"])
    return None


def _hull(points):
    """2D convex hull (monotone chain). scipy is not in the image, and a hull
    of projected vertices is all a silhouette needs."""
    pts = sorted(map(tuple, np.round(points, 6)))
    if len(pts) <= 2:
        return np.asarray(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                (ax_, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax_) * (p[1] - ay) - (by - ay) * (p[0] - ax_) > 0:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.asarray(half(pts) + half(pts[::-1]))


# The two orthographic views. Index pairs select which world axes each uses.
VIEWS = (("top view", 0, 1, "x", "y"), ("side view", 0, 2, "x", "z"))


def draw_scene_2d(ax, scene, i, j, hit_names=()):
    for mesh, name in zip(scene.meshes, scene.names):
        if name == "table":
            continue
        h = _hull(mesh.vertices[:, [i, j]])
        struck = name in hit_names
        ax.fill(h[:, 0], h[:, 1],
                facecolor=ORANGE if struck else "#D8DCD3",
                edgecolor=ORANGE if struck else GREY,
                alpha=0.35 if struck else 0.95, linewidth=0.9, zorder=2)


def draw_gripper_2d(ax, T, i, j, colour, ls="-"):
    for mesh in gripper_meshes():
        m = mesh.copy()
        m.apply_transform(np.asarray(T, float))
        h = _hull(m.vertices[:, [i, j]])
        ax.plot(np.append(h[:, 0], h[0, 0]), np.append(h[:, 1], h[0, 1]),
                color=colour, linewidth=1.3, linestyle=ls, zorder=6)


def struck_objects(scene, checker, poses):
    """Which objects the straight path actually hits, so they can be tinted."""
    import trimesh
    names = []
    for mesh, name in zip(scene.meshes, scene.names):
        if name == "table":
            continue
        mgr = trimesh.collision.CollisionManager()
        mgr.add_object(name, mesh)
        one = GripperCollisionChecker(mgr)
        if one.trajectory_collisions(poses).any():
            names.append(name)
    return names


def panel_2d(ax, scene, poses, hits, view, lim, hit_names=(), straight=None):
    _, i, j, xl, yl = view
    draw_scene_2d(ax, scene, i, j, hit_names)
    pts = np.array([T[:3, 3] for T in poses])[:, [i, j]]

    ax.plot(pts[:, 0], pts[:, 1], color=BLUE, lw=2.0, zorder=4,
            solid_capstyle="round")
    ax.scatter(pts[~hits, 0], pts[~hits, 1], s=26, color=BLUE, zorder=5)
    if hits.any():
        ax.scatter(pts[hits, 0], pts[hits, 1], s=80, color=ORANGE,
                   edgecolor=INK, linewidth=.6, zorder=7)
        draw_gripper_2d(ax, poses[int(np.argmax(hits))], i, j, ORANGE)
    elif straight is not None:
        s_ = np.array([T[:3, 3] for T in straight])[:, [i, j]]
        off = np.array([np.min(np.linalg.norm(s_ - p, axis=1)) for p in pts])
        worst = int(np.argmax(off))
        new = off > 0.015
        if new.any():
            ax.scatter(pts[new, 0], pts[new, 1], s=80, facecolor="none",
                       edgecolor=ORANGE, linewidth=1.8, zorder=7)
        draw_gripper_2d(ax, poses[worst], i, j, BLUE)

    ax.set_xlim(*lim[i]); ax.set_ylim(*lim[j])
    ax.set_aspect("equal")
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GREY); ax.spines[side].set_linewidth(.6)
    ax.tick_params(colors=INK, labelsize=6, length=2, width=.6)
    ax.set_xlabel(f"{xl} (m)", fontsize=7, color=INK, labelpad=1)
    ax.set_ylabel(f"{yl} (m)", fontsize=7, color=INK, labelpad=1)


def content_limits(scene, paths, margin=0.045):
    pts = [np.asarray([T[:3, 3] for T in p]) for p in paths]
    pts += [m.vertices for m, n in zip(scene.meshes, scene.names)
            if n != "table"]
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0) - margin, allp.max(axis=0) + margin
    lo[2] = min(lo[2], 0.0)
    return [(lo[k], hi[k]) for k in range(3)]


def main(argv=None) -> int:
    args = parse_args(argv)
    ex = find_example(args)
    if ex is None:
        print(f"no colliding example in {args.tries} scenes from seed "
              f"{args.seed}; raise --tries or lower --min-collisions")
        return 1

    nv, nc = int(ex["hits_v"].sum()), int(ex["hits_c"].sum())
    hit_names = struck_objects(ex["scene"], ex["checker"], ex["van"])
    print(f"scene seed {ex['seed']}: {args.objects} objects, "
          f"{args.waypoints} waypoints")
    print(f"  PD-Vanilla   {nv}/{len(ex['van'])} waypoints in collision "
          f"with {', '.join(hit_names) or 'nothing'}")
    print(f"  PD-Collision {nc}/{len(ex['col'])} waypoints in collision, "
          f"{ex['detours']} detour(s) inserted")
    print(f"  colliding fraction {ex['frac_before']:.3f} -> "
          f"{ex['frac_after']:.3f}")

    lim = content_limits(ex["scene"], [ex["van"], ex["col"]])
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4), dpi=200,
                             facecolor=SURFACE)
    rows = (("PD-Vanilla", ex["van"], ex["hits_v"], None),
            ("PD-Collision", ex["col"], ex["hits_c"], ex["van"]))
    for r, (name, poses, hits, straight) in enumerate(rows):
        for c, view in enumerate(VIEWS):
            panel_2d(axes[r][c], ex["scene"], poses, hits, view, lim,
                     hit_names, straight)
            axes[r][c].set_title(f"{name} — {view[0]}", fontsize=8.5,
                                 color=INK, pad=3,
                                 fontweight="bold" if c == 0 else "normal")

    fig.suptitle(
        f"Same scene, same endpoints: {nv} of {len(ex['van'])} waypoints "
        f"inside an object, repaired by {ex['detours']} detour to {nc}",
        fontsize=9.5, color=INK, y=0.985)
    fig.text(0.5, 0.012,
             "Markers are end-effector poses; the outline is the gripper body "
             "at the worst waypoint, which is what\nthe collision check tests "
             "- it reaches below the pose origin, so a waypoint above an "
             "object can still penetrate it.",
             ha="center", fontsize=6.6, color="#4A5160", linespacing=1.5)
    fig.tight_layout(rect=(0, 0.055, 1, 0.955))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png, svg = out / f"{args.stem}.png", out / f"{args.stem}.svg"
    fig.savefig(png, facecolor=SURFACE)
    fig.savefig(svg, facecolor=SURFACE)
    print(f"wrote {png}\nwrote {svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
