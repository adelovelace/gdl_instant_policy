"""Attention drawn on the graph it was computed over, for both relations.

    ./docker/run.sh python3 scripts/demo_attention.py --out figures

This is the paper's Figure 5 visualisation applied to the weights trained
here: every
`ctx` / `hist` edge drawn between the nodes it connects, coloured by its
attention weight. Each subgraph is shown the way the paper shows it - the
scene nodes in green, the six gripper keypoints in blue - because that is
what the edges actually run between.

Two panels, same layout and the same colour scale:

    ctx    demonstration waypoints -> the current gripper. The in-context
           mechanism. The picture looks structured - late waypoints bright,
           early ones dark - but it is not the model picking out the
           interesting part of the demonstration. Demo waypoints are encoded
           without their pose, so every ctx edge carries identical endpoints
           and identical edge attributes; the gripper bit is the only thing
           that varies. Attention accordingly takes exactly two values, 0 and
           1/60, and the boundary is the grasp. See
           tests/test_context_capacity.py, which pins this, and the report's
           mechanistic section.
    hist   past frames -> the current gripper (Extension A). Near one-hot:
           each destination keypoint reads essentially one source. These
           frames ARE encoded with their relative pose, which is the one
           difference that makes this relation informative and ctx not.

Colour is attention relative to uniform (weight x in-degree), not raw weight,
because the two relations have different in-degrees - 120 against 18 - and raw
weights would not be comparable between the panels. 1.0 means "exactly what
uniform attention would give".

The entropies printed on the panels are for THIS sample. The dataset-wide
figures the report quotes come from `analyse_history.py`, which averages over
160 validation batches.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

INK = "#11182A"
BLUE = "#2F6FED"
GREEN = "#2E7D4F"
ORANGE = "#E8833A"
SURFACE = "#FFFFFF"
GREY = "#B9BFB4"

HIST = ("gripper", "hist", "gripper")
CTX = ("gripper", "ctx", "gripper")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", default="history",
                   help="checkpoint to read; needs history_len>1 for `hist`")
    p.add_argument("--task", type=int, default=0, help="validation task index")
    p.add_argument("--num-demos", type=int, default=2)
    p.add_argument("--vmax", type=float, default=3.0,
                   help="colour-scale top, in multiples of uniform attention")
    p.add_argument("--no-snapshots", action="store_true",
                   help="drop the task-snapshot column on the right")
    p.add_argument("--out", default="figures")
    p.add_argument("--stem", default="fig5_attention_graph")
    return p.parse_args(argv)


def mean_alpha(layers):
    """Average attention over layers and heads for one relation.

    Edge order is identical across layers (the graph is built once), so the
    mean is taken edge-wise. Heads are averaged because the figure shows one
    scalar per edge; per-head structure is what the entropy measure reports.
    """
    ei = layers[0][0]
    per_layer = []
    for e, a in layers:
        assert torch.equal(e, ei), "edge order changed between layers"
        per_layer.append(a if a.dim() > 1 else a.unsqueeze(1))
    return ei, torch.stack(per_layer).mean(dim=0).mean(dim=1)


def norm_entropy(layers):
    """Normalised entropy of the incoming attention, the report's definition.

    0 = one-hot, 1 = uniform. Entropy is taken PER HEAD and per layer and only
    then averaged, exactly as `analyse_history.py` does it - averaging the
    heads first, which is what the figure's colours show, would blur sharp
    per-head distributions into a flat one and report a much higher number
    (0.91 against 0.48 for `ctx` on this sample). Colour and entropy therefore
    answer two different questions: where the attention goes on average, and
    how selectively each individual head reads.
    """
    out = []
    for ei, a in layers:
        A = (a if a.dim() > 1 else a.unsqueeze(1)).numpy()
        dst = ei[1].numpy()
        for d in np.unique(dst):
            q = A[dst == d]
            if q.shape[0] < 2:
                continue
            pr = np.clip(q, 1e-12, None)
            e = -(pr * np.log(pr)).sum(0) / np.log(q.shape[0])
            out.append(float(e.mean()))
    return float(np.mean(out)) if out else float("nan")


def project(pos, elev=18.0, azim=-62.0):
    """Orthographic 3D -> 2D, so clusters keep their real shape."""
    e, a = np.radians(elev), np.radians(azim)
    right = np.array([np.cos(a), -np.sin(a), 0.0])
    up = np.array([np.sin(e) * np.sin(a), np.sin(e) * np.cos(a), np.cos(e)])
    p = np.asarray(pos, float)
    return np.stack([p @ right, p @ up], axis=-1)


def place(n_g, n_s, slots, size=0.34, grip_zoom=2.6):
    """Positions for every node in a panel; NaN for nodes it does not show.

    Each slot is one subgraph: its scene nodes and its gripper keypoints are
    projected and scaled TOGETHER, so the gripper keeps its true position
    relative to the scene instead of being renormalised into the middle of it.

    Each slot carries its own anchor, so the two demonstrations can sit on
    their own rows the way the paper draws them, and the cluster scale is kept
    below the slot spacing - the first version scaled clusters larger than the
    gaps and the whole panel collapsed into a band.
    """
    Pg = np.full((n_g, 2), np.nan)
    Ps = np.full((n_s, 2), np.nan)
    for gi, gp, si, sp, x, y in slots:
        qg, qs = project(gp), project(sp)
        both = np.concatenate([qg, qs], axis=0)
        c = both.mean(axis=0)
        # Normalise each subgraph to a fixed visual size. A fixed scale factor
        # does not work: keypoints are centimetres apart in world units, so
        # any factor large enough to see them in one panel is wrong in the
        # other. Shape is preserved; only the overall size is set here.
        span = np.abs(both - c).max()
        k = (size / span) if span > 1e-9 else 1.0
        # The gripper is ~8 cm across and the scene cloud spans the whole
        # workspace, so at true relative scale the six keypoints land on top
        # of each other and read as a single dot. They are drawn `grip_zoom`
        # times larger about their own centroid, which keeps the gripper in
        # its true place in the scene while making its shape visible. This is
        # a drawing choice and changes no number in the figure.
        gc = qg.mean(axis=0)
        qg = gc + (qg - gc) * grip_zoom
        Pg[gi] = (qg - c) * k + np.array([x, y])
        Ps[si] = (qs - c) * k + np.array([x, y])
    return Pg, Ps


def dashed_box(ax, pts, pad=0.18, lw=1.0):
    """The paper's dashed rounded outline around a group of subgraphs."""
    p = pts[~np.isnan(pts).any(axis=1)]
    x0, y0 = p.min(axis=0) - pad
    x1, y1 = p.max(axis=0) + pad
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0.04,rounding_size=0.22",
        linestyle=(0, (5, 3.5)), linewidth=lw,
        edgecolor=INK, facecolor="none", zorder=1))


def brace(ax, x0, x1, y, depth=0.16, label=None, fontsize=8.0):
    """A flat brace with a centre stem, under the demonstration rows."""
    xm = 0.5 * (x0 + x1)
    ax.plot([x0, x1], [y, y], color=INK, lw=1.0, zorder=5)
    for x in (x0, x1):
        ax.plot([x, x], [y, y + depth], color=INK, lw=1.0, zorder=5)
    ax.plot([xm, xm], [y, y - depth], color=INK, lw=1.0, zorder=5)
    if label:
        ax.annotate(label, (xm, y - depth - 0.06), ha="center", va="top",
                    fontsize=fontsize, fontweight="bold", color=INK, zorder=6)


def phase(ax, x, y, text):
    """A phase marker ('Start', 'Grasping point', ...) over the edge bundle."""
    ax.annotate(text, (x, y), ha="center", va="center", fontsize=7.4,
                color=INK, style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=SURFACE,
                          edgecolor="none", alpha=0.88))


def phase_arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch(
        (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9,
        color=ORANGE, lw=1.6, shrinkA=2, shrinkB=2, zorder=6))


def panel(ax, ei, alpha, Pg, Ps, slots, norm, cmap, ylim):
    src, dst = ei[0].numpy(), ei[1].numpy()
    # Uniform is 1/in-degree, and in-degree differs by destination here: a
    # current-step node receives from every past frame, a past node only from
    # its predecessor. Scaling by the destination's own in-degree is what
    # makes one colour scale legitimate across both panels.
    counts = np.bincount(dst, minlength=int(dst.max()) + 1)
    rel = alpha.numpy() * counts[dst]

    for i in np.argsort(rel):                 # strong edges drawn last
        a, b = Pg[int(src[i])], Pg[int(dst[i])]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        w = float(rel[i])
        ax.plot([a[0], b[0]], [a[1], b[1]], color=cmap(norm(w)),
                lw=0.35 + 0.9 * min(1.0, w / 3.0),
                alpha=0.25 + 0.6 * min(1.0, w / 3.0), zorder=2,
                solid_capstyle="round")

    for k, (gi, _, si, _, _, _) in enumerate(slots):
        last = k == len(slots) - 1
        ax.scatter(Ps[si][:, 0], Ps[si][:, 1], s=5.5, color=GREEN,
                   zorder=3, linewidths=0, alpha=0.95)
        ax.scatter(Pg[gi][:, 0], Pg[gi][:, 1], s=15 if last else 9,
                   color=INK if last else BLUE, zorder=4, linewidths=0)

    ax.margins(0.03)
    ax.set_aspect("equal")
    ax.set_ylim(-ylim, ylim)
    ax.axis("off")
    ax.set_facecolor(SURFACE)


# Wrist, approach tip, the two finger bases and the two fingertips - the
# segments that make the six keypoints read as a gripper rather than a cloud.
GRIP_EDGES = ((0, 1), (0, 2), (0, 3), (2, 4), (3, 5), (2, 3))


def snapshot(ax, demo, k, title):
    """One 'task snapshot': the scene as it stands at waypoint k.

    The paper's snapshots are RGB renders of the RLBench scene. The attention
    here is computed on the pseudo-demonstration validation split, which is
    generated geometry with no camera attached to it, so a photograph of it
    does not exist. This draws the thing itself instead: the full 2048-point
    observation mapped back into the world frame with the gripper at its pose
    and the demonstrated path through it. Same scene, same waypoint, same
    numbers as the graph beside it.
    """
    T = np.asarray(demo["T_w_es"][k], float)
    pcd = np.asarray(demo["obs"][k], float)
    world = pcd @ T[:3, :3].T + T[:3, 3]
    # A steeper, more side-on camera than the graph clusters use: at the
    # cluster angle the table plane dominates and the objects on it flatten
    # into the same band of pixels.
    q = project(world, elev=32.0, azim=-48.0)

    path = np.array([np.asarray(t, float)[:3, 3] for t in demo["T_w_es"]])
    qp = project(path, elev=32.0, azim=-48.0)

    kp = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.060], [0.0, 0.040, 0.030],
                   [0.0, -0.040, 0.030], [0.0, 0.040, 0.065],
                   [0.0, -0.040, 0.065]])
    qg = project(kp @ T[:3, :3].T + T[:3, 3], elev=32.0, azim=-48.0)

    # Shaded by height, so whatever stands on the table separates from it.
    z = world[:, 2]
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    shade = np.clip((z - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    ax.scatter(q[:, 0], q[:, 1], s=1.0, linewidths=0, zorder=2,
               c=shade, cmap="BuGn", vmin=-0.45, vmax=1.15)
    ax.plot(qp[:, 0], qp[:, 1], color=GREY, lw=1.0, zorder=3,
            solid_capstyle="round")
    ax.plot(qp[:k + 1, 0], qp[:k + 1, 1], color=BLUE, lw=1.4, zorder=4,
            solid_capstyle="round")
    for a, b in GRIP_EDGES:
        ax.plot([qg[a, 0], qg[b, 0]], [qg[a, 1], qg[b, 1]], color=INK,
                lw=1.3, zorder=5, solid_capstyle="round")
    ax.scatter(qg[:, 0], qg[:, 1], s=7, color=INK, zorder=6, linewidths=0)

    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.margins(0.10)
    ax.set_facecolor(SURFACE)
    for sp_ in ax.spines.values():
        sp_.set_edgecolor(GREY); sp_.set_linewidth(0.8)
    ax.set_xlabel(title, fontsize=6.6, color=INK, labelpad=2)


def snapshot_axes(fig, gs, demo, picks):
    inner = gs.subgridspec(len(picks), 1, hspace=0.22)
    for i, (k, cap) in enumerate(picks):
        ax = fig.add_subplot(inner[i])
        snapshot(ax, demo, k, cap)
        if i == 0:
            ax.set_title("Task snapshots", fontsize=8.0, color=INK,
                         fontweight="bold", pad=4)


def main(argv=None) -> int:
    args = parse_args(argv)
    from scripts.analyse_history import load  # same split, same loader

    model, val = load(args.variant, num_demos=args.num_demos)
    sample, _, _ = val.sample(task=args.task)

    cap, nodes = {}, {}
    with torch.no_grad():
        model.predict_actions(sample, capture=cap, capture_nodes=nodes)

    phi = cap["phi"]
    if CTX not in phi or HIST not in phi:
        print(f"{args.variant} has no {'hist' if CTX in phi else 'ctx'} "
              f"relation; use a history_len>1 checkpoint")
        return 1

    gp = nodes["gripper_pos"].numpy()
    sp = nodes["scene_pos"].numpy()
    n_cur = nodes["n_cur_gripper"]
    n_demo_g = sum(nodes["demo_gripper_counts"])
    n_wp = len(nodes["demo_gripper_counts"])
    n_hist = len(nodes["hist_gripper_counts"])
    per_demo = n_wp // args.num_demos

    # Scene nodes follow the same subgraph order but have their own counts.
    s_off = np.concatenate([[0], np.cumsum(nodes["scene_counts"])])
    def s_slice(k):                       # k=0 current, 1..n_wp demos, then hist
        return np.arange(s_off[k], s_off[k + 1])
    def g_slice(k):
        if k == 0:
            return np.arange(n_cur)
        return np.arange(n_cur + 6 * (k - 1), n_cur + 6 * k)

    # Grip transitions, read off the demonstration itself - these are what the
    # paper's 'Grasping point' / 'Placing point' markers label.
    grips = [float(np.asarray(g).reshape(-1)[0])
             for d in sample["demos"][: args.num_demos] for g in d["grips"]]
    grasp_x, place_x = None, None
    for k in range(1, per_demo):
        if grips[k] != grips[k - 1]:
            if grips[k] < grips[k - 1] and grasp_x is None:
                grasp_x = k - 0.5
            elif grips[k] > grips[k - 1] and place_x is None:
                place_x = k - 0.5
    if grasp_x is None:
        grasp_x = per_demo * 0.5 - 0.5
    if place_x is None:
        place_x = per_demo - 1.0

    cmap = plt.get_cmap("viridis")
    norm = Normalize(vmin=0.0, vmax=args.vmax)

    snaps = [] if args.no_snapshots else [
        (int(round(grasp_x + 0.5)), "demo 1: at the grasping point"),
        (min(per_demo - 1, int(round(place_x + 0.5))),
         "demo 1: at the placing point"),
    ]

    ncol = 3 if snaps else 2
    widths = [0.030, 1.0] + ([0.22] if snaps else [])
    # Both panels are aspect-equal, so the figure height has to match the
    # content's own aspect or matplotlib shrinks the axes inside their cells
    # and leaves a band of empty surface between them.
    fig = plt.figure(figsize=(9.8 if snaps else 8.8, 4.15), dpi=200,
                     facecolor=SURFACE)
    gs = fig.add_gridspec(2, ncol, width_ratios=widths,
                          height_ratios=[1.0, 0.26],
                          wspace=0.04, hspace=0.02,
                          left=0.015, right=0.985, top=0.88, bottom=0.04)
    ax_cb = fig.add_subplot(gs[0, 0])
    ax_ctx = fig.add_subplot(gs[0, 1])
    ax_hist = fig.add_subplot(gs[1, 1])
    if snaps:
        snapshot_axes(fig, gs[:, 2], sample["demos"][0], snaps)

    ei_c, a_c = mean_alpha(phi[CTX])
    ei_h, a_h = mean_alpha(phi[HIST])
    n_g, n_s = gp.shape[0], sp.shape[0]

    # --- ctx: demonstrations on their own rows, current gripper to the right
    ROW = 1.52
    cur_x = per_demo + 1.7
    ctx_slots = []
    for k in range(n_wp):
        d, l = divmod(k, per_demo)
        ctx_slots.append((g_slice(k + 1), gp[g_slice(k + 1)],
                          s_slice(k + 1), sp[s_slice(k + 1)],
                          float(l), ROW if d == 0 else -ROW))
    ctx_slots.append((g_slice(0), gp[g_slice(0)], s_slice(0), sp[s_slice(0)],
                      cur_x, 0.0))
    Pg_c, Ps_c = place(n_g, n_s, ctx_slots)

    # --- hist: past frames spread over the same width, so the two panels
    # share one horizontal scale and can be read together.
    step = cur_x / max(1, n_hist)
    hist_slots = []
    for k in range(n_hist):
        j = n_wp + 1 + k
        hist_slots.append((g_slice(j), gp[g_slice(j)],
                           s_slice(j), sp[s_slice(j)], k * step, 0.0))
    hist_slots.append((g_slice(0), gp[g_slice(0)], s_slice(0), sp[s_slice(0)],
                       cur_x, 0.0))
    Pg_h, Ps_h = place(n_g, n_s, hist_slots)

    def report(name, ei, a, Pg):
        src, dst = ei[0].numpy(), ei[1].numpy()
        counts = np.bincount(dst, minlength=int(dst.max()) + 1)
        drawn = ~(np.isnan(Pg[src]).any(1) | np.isnan(Pg[dst]).any(1))
        rel = a.numpy() * counts[dst]
        into_cur = dst < n_cur
        print(f"{name:5s} {ei.shape[1]:4d} edges, {int(drawn.sum()):4d} drawn, "
              f"in-degree at the current step {int(counts[0])}, "
              f"peak {rel[into_cur].max():.2f}x uniform")
        return int(counts[0])

    deg_c = report("ctx", ei_c, a_c, Pg_c)
    deg_h = report("hist", ei_h, a_h, Pg_h)
    h_c = norm_entropy(phi[CTX])
    h_h = norm_entropy(phi[HIST])
    print(f"normalised entropy  ctx {h_c:.3f}   hist {h_h:.3f}  (this sample)")

    panel(ax_ctx, ei_c, a_c, Pg_c, Ps_c, ctx_slots, norm, cmap, 2.30)
    panel(ax_hist, ei_h, a_h, Pg_h, Ps_h, hist_slots, norm, cmap, 0.55)

    # Paper-style furniture on the ctx panel.
    for d in range(args.num_demos):
        idx = np.concatenate([np.concatenate([g_slice(k + 1) for k in
                                              range(d * per_demo, (d + 1) * per_demo)])])
        sidx = np.concatenate([s_slice(k + 1) for k in
                               range(d * per_demo, (d + 1) * per_demo)])
        dashed_box(ax_ctx, np.vstack([Pg_c[idx], Ps_c[sidx]]))
    dashed_box(ax_ctx, np.vstack([Pg_c[g_slice(0)], Ps_c[s_slice(0)]]))
    ax_ctx.annotate("current\nobservation", (cur_x, -0.80), ha="center",
                    va="top", fontsize=7.0, color=INK, zorder=6)

    brace(ax_ctx, -0.45, per_demo - 0.55, 0.72, label="Demonstration")
    PH = -0.42
    phase(ax_ctx, 0.0, PH, "Start")
    phase(ax_ctx, grasp_x, PH, "Grasping point")
    phase(ax_ctx, place_x, PH, "Placing point")
    phase_arrow(ax_ctx, 0.42, grasp_x - 0.72, PH)
    phase_arrow(ax_ctx, grasp_x + 0.72, place_x - 0.68, PH)

    ax_ctx.set_title(
        f"ctx — {args.num_demos} demonstrations x {per_demo} waypoints → now"
        f"   ·   in-degree {deg_c}  ·  entropy {h_c:.3f}",
        fontsize=8.4, color=INK, pad=3, fontweight="bold", loc="left")

    # ...and on the hist panel.
    for k in range(n_hist):
        j = n_wp + 1 + k
        dashed_box(ax_hist, np.vstack([Pg_h[g_slice(j)], Ps_h[s_slice(j)]]),
                   pad=0.10, lw=0.8)
        ax_hist.annotate(f"lag {n_hist - k}", (k * step, -0.40), ha="center",
                         va="top", fontsize=6.4, color=ORANGE, zorder=6)
    dashed_box(ax_hist, np.vstack([Pg_h[g_slice(0)], Ps_h[s_slice(0)]]),
               pad=0.10, lw=0.8)
    ax_hist.annotate("current", (cur_x, -0.40), ha="center", va="top",
                     fontsize=6.8, color=INK, zorder=6)
    ax_hist.set_title(
        f"hist — {n_hist} past frames, chained and shortcut → now "
        f"(Extension A)   ·   in-degree {deg_h}  ·  entropy {h_h:.3f}",
        fontsize=8.4, color=INK, pad=3, fontweight="bold", loc="left")

    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=ax_cb,
                      extend="max")
    ax_cb.yaxis.set_ticks_position("left")
    ax_cb.yaxis.set_label_position("left")
    cb.set_label("attention weight, relative to uniform", fontsize=7,
                 color=INK)
    cb.ax.tick_params(labelsize=6, colors=INK)
    cb.outline.set_edgecolor(GREY)

    fig.suptitle("Where the `history` model attends. Green: scene nodes. Blue: "
                 "gripper keypoints, drawn 2.6x for visibility. "
                 "1.0 = exactly uniform attention",
                 fontsize=9.6, color=INK, x=0.015, ha="left", y=0.975)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    png, svg = out / f"{args.stem}.png", out / f"{args.stem}.svg"
    fig.savefig(png, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(svg, facecolor=SURFACE, bbox_inches="tight")
    print(f"wrote {png}\nwrote {svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
