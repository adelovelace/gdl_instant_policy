"""Regenerate the report/deck figures from the measurements they describe.

    ./docker/run.sh python3 scripts/make_figures.py --out figures
    ./docker/run.sh python3 scripts/make_figures.py --figures 2 3   # no model

These three started as hand-written SVG. That worked, and every number in them
was correct, but a hand-drawn figure can go stale silently: it keeps asserting
whatever it asserted on the day it was drawn. Figure 1 is the case in point -
the drawn version showed demonstrations entering the context stage as full
local graphs, which is not what the code does (see the mechanistic section of
the report). Generating them closes that gap:

    fig1  architecture    relations, node counts, edge counts and parameter
                          counts are read off the model and a real forward
                          pass. Only the layout is authored.
    fig2  loss terms      read from runs/analysis/history_evidence.json
    fig3  attention lag   read from the same file

fig4 and fig5 were generated from the start (demo_collision.py,
demo_attention.py). After this, every figure in the repository is.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import (FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Patch)

INK = "#11182A"
BLUE = "#2F6FED"
ORANGE = "#E8833A"
GREEN = "#2E7D4F"
SURFACE = "#F7F8F4"
PANEL = "#EAEDE6"
GREY = "#B9BFB4"
MUTED = "#4A5568"

VARIANTS = ("baseline", "collision", "history", "full")
EVIDENCE = "runs/analysis/history_evidence.json"


def save(fig, out, stem):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, facecolor=SURFACE, bbox_inches="tight")
        print(f"wrote {p}")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def figure2(evidence, out):
    """Dumbbell on a log axis: the two loss terms, per variant."""
    rows = [(v, evidence[v]["val"]["flow"], evidence[v]["val"]["grip"])
            for v in VARIANTS]

    fig, ax = plt.subplots(figsize=(7.9, 3.4), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ys = np.arange(len(rows))[::-1]

    for y, (name, flow, grip) in zip(ys, rows):
        ax.plot([flow, grip], [y, y], color=GREY, lw=2.0, zorder=2,
                solid_capstyle="round")
        ax.scatter([flow], [y], s=74, color=BLUE, zorder=4, linewidths=0)
        ax.scatter([grip], [y], s=74, color=ORANGE, zorder=4, linewidths=0)
        # Both ends carry their value. The orange falls below 3:1 contrast on
        # this surface, so it may not be distinguished by colour alone.
        ax.annotate(f"{flow:.5f}".rstrip("0"), (flow, y + 0.22), ha="center",
                    va="bottom", fontsize=7.4, color=MUTED)
        ax.annotate(f"{grip:.4f}", (grip, y + 0.22), ha="center", va="bottom",
                    fontsize=7.4, color=MUTED)

    ax.set_xscale("log")
    ax.set_xlim(0.0009, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    # Names go in the tick gutter; drawn inside the axes they collide with
    # the flow marker, which sits hard against the left edge on a log scale.
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6, color=INK,
                       family="monospace")
    ax.set_xticks([0.001, 0.01, 0.1, 1.0])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1.0"], fontsize=7.6,
                       color=MUTED)
    ax.set_xlabel("loss term (log scale)", fontsize=8.2, color=MUTED)
    ax.grid(axis="x", color=GREY, lw=0.6, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(length=0)

    ax.scatter([], [], s=74, color=BLUE, label="flow term", linewidths=0)
    ax.scatter([], [], s=74, color=ORANGE, label="gripper term", linewidths=0)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8.2,
                    handletextpad=0.4, borderaxespad=0.1)
    for t in leg.get_texts():
        t.set_color(INK)

    ratio = rows[0][2] / rows[0][1]
    ax.set_title("Validation loss splits into two terms three orders of "
                 f"magnitude apart\nthe gripper term is {ratio:.0f}x the flow "
                 "term in baseline; Extension A's gain is almost all in it",
                 fontsize=9.0, color=INK, loc="left", pad=8)
    save(fig, out, "fig2_loss_decomposition")


# ---------------------------------------------------------------- figure 3
def figure3(evidence, out, variant="history"):
    """Grouped bars: where the hist relation attends, by lag."""
    lag = evidence[variant]["attention"]["hist_lag"]
    keys = sorted(lag, key=int)
    mass = [lag[k]["attention_mass"] * 100 for k in keys]
    pick = [lag[k]["argmax_share"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(7.9, 3.8), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    x = np.arange(len(keys))
    w = 0.34
    # A 2px surface gap between adjacent fills, so the pair reads as two bars.
    for i, (m, p) in enumerate(zip(mass, pick)):
        ax.bar(i - w / 2 - 0.012, m, w, color=BLUE, zorder=3)
        ax.bar(i + w / 2 + 0.012, p, w, color=ORANGE, zorder=3)
        ax.annotate(f"{m:.0f}%", (i - w / 2 - 0.012, m + 1.4), ha="center",
                    va="bottom", fontsize=8.4, color=INK)
        ax.annotate(f"{p:.0f}%", (i + w / 2 + 0.012, p + 1.4), ha="center",
                    va="bottom", fontsize=8.4, color=INK)

    # In the tick gutter, not inside the axes: annotations below y=0 are
    # clipped by the y limit and silently vanish.
    note = {keys[0]: "\n(most recent)", keys[-1]: "\n(oldest)"}
    ax.set_xlim(-0.6, len(keys) - 0.4)
    ax.set_ylim(0, max(max(mass), max(pick)) * 1.25)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"lag {k}{note.get(k, '')}" for k in keys],
                       fontsize=9.0, color=INK)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0%", "20%", "40%", "60%"], fontsize=7.6, color=MUTED)
    ax.grid(axis="y", color=GREY, lw=0.6, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(length=0)

    # Explicit handles: ax.bar with empty data draws nothing, and the legend
    # then falls back on the first real artist for both entries.
    leg = ax.legend(handles=[Patch(facecolor=BLUE,
                                   label="share of attention mass"),
                             Patch(facecolor=ORANGE,
                                   label="share of argmax picks")],
                    loc="upper center", frameon=False, fontsize=8.2, ncol=2,
                    bbox_to_anchor=(0.5, 1.02), handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color(INK)

    ax.set_title(f"Where `{variant}` attends over the hist relation, by lag\n"
                 "the window is read across its depth, not collapsed onto the "
                 "most recent frame", fontsize=9.0, color=INK, loc="left",
                 pad=22)
    save(fig, out, "fig3_attention_lag")


# ---------------------------------------------------------------- figure 1
def measure_architecture(variant="history", task=0, num_demos=2):
    """Read the graph the model actually builds, on one real forward pass."""
    import torch
    from scripts.analyse_history import load

    model, val = load(variant, num_demos=num_demos)
    sample, _, _ = val.sample(task=task)
    cap, nodes = {}, {}
    with torch.no_grad():
        model.predict_actions(sample, capture=cap, capture_nodes=nodes)

    def edges(stage):
        # One entry per layer per denoising step; the graph is rebuilt
        # identically each time, so the first entry is the edge set.
        return {et: int(layers[0][0].shape[1])
                for et, layers in cap.get(stage, {}).items()}

    def params(stage):
        return sum(p.numel() for p in getattr(model, stage).parameters())

    declared = {s: [tuple(et) for et in getattr(model, s).edge_types]
                for s in ("sigma", "phi", "psi")}
    built = {s: edges(s) for s in ("sigma", "phi", "psi")}
    return {
        "variant": variant,
        "n_cur_gripper": nodes["n_cur_gripper"],
        "n_cur_scene": nodes["scene_counts"][0],
        "n_demo_subgraphs": len(nodes["demo_gripper_counts"]),
        "n_hist_subgraphs": len(nodes["hist_gripper_counts"]),
        "num_demos": num_demos,
        "declared": declared,
        "built": built,
        # Declared but never constructed - worth drawing, because a reader
        # would otherwise assume the relation carries something.
        "unused": {s: [et for et in declared[s] if et not in built[s]]
                   for s in declared},
        "params": {s: params(s) for s in ("sigma", "phi", "psi")},
        "params_total": sum(p.numel() for p in model.parameters()),
        "tensors_total": len(list(model.parameters())),
        "hidden": model.sigma.hidden_dim,
        "layers": len(model.sigma.convs),
        "pred_horizon": model.pred_horizon,
    }


def chip(ax, x, y, w, h, title, sub, colour):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.025",
        linewidth=1.2, edgecolor=colour, facecolor=PANEL, zorder=3))
    ax.annotate(title, (x + w / 2, y + h * 0.63), ha="center", va="center",
                fontsize=8.2, color=INK, zorder=4, family="monospace")
    ax.annotate(sub, (x + w / 2, y + h * 0.23), ha="center", va="center",
                fontsize=6.8, color=MUTED, zorder=4)


def link(ax, a, b, label, rad=0.0, colour=INK, lw=1.3, dy=0.04,
         dx=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=10, color=colour, lw=lw,
        shrinkA=3, shrinkB=3, zorder=5,
        connectionstyle=f"arc3,rad={rad}"))
    mx, my = (a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy
    ax.annotate(label, (mx, my), ha=ha, va="center", fontsize=7.0,
                color=colour, zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", facecolor=SURFACE,
                          edgecolor="none", alpha=0.92))


def selfloop(ax, cx, top, w, label, colour=INK):
    """An arc over the top of a chip - a self-relation drawn through the box
    reads as an arrow to somewhere else."""
    ax.add_patch(FancyArrowPatch(
        (cx - w * 0.18, top), (cx + w * 0.18, top), arrowstyle="-|>",
        mutation_scale=9, color=colour, lw=1.2, shrinkA=1, shrinkB=1,
        zorder=5, connectionstyle="arc3,rad=-1.1"))
    ax.annotate(label, (cx, top + 0.15), ha="center", va="bottom",
                fontsize=7.0, color=colour, zorder=6)


def stage_axes(ax, title, subtitle, params):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off"); ax.set_facecolor(SURFACE)
    # set_title places above the axes without being clipped by the y limit,
    # which a data-coordinate annotation at y>1 is.
    ax.set_title(f"{title}\n{subtitle}", fontsize=9.6, color=INK, loc="left",
                 pad=6, linespacing=1.6)
    ax.annotate(f"{params / 1e6:.1f}M parameters", (1.0, 1.045),
                xycoords="axes fraction", ha="right", va="bottom",
                fontsize=7.4, color=MUTED, annotation_clip=False)


def figure1(m, out):
    E = {s_: m["built"][s_] for s_ in ("sigma", "phi", "psi")}
    g, sc = m["n_cur_gripper"], m["n_cur_scene"]
    n_wp = m["n_demo_subgraphs"]
    n_hist = m["n_hist_subgraphs"]
    per_demo = n_wp // m["num_demos"]
    n_act = m["pred_horizon"] * g
    TOP, MID, BOT, H = 0.62, 0.40, 0.18, 0.165

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), dpi=200,
                             facecolor=SURFACE)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.70, bottom=0.12,
                        wspace=0.16)

    # ---- sigma
    ax = axes[0]
    stage_axes(ax, "σ — one instant",
               "the current observation only: demonstrations and\n"
               "past frames never pass through it",
               m["params"]["sigma"])
    chip(ax, 0.00, MID, 0.44, H, f"scene × {sc}", "set abstraction, 2048 pts",
         GREEN)
    chip(ax, 0.56, MID, 0.44, H, f"gripper × {g}", "fixed keypoints", BLUE)
    link(ax, (0.44, MID + H * 0.70), (0.56, MID + H * 0.70),
         f"to · {E['sigma'].get(('scene', 'to', 'gripper'), 0)}", dy=0.055)
    link(ax, (0.56, MID + H * 0.28), (0.44, MID + H * 0.28),
         f"to · {E['sigma'].get(('gripper', 'to', 'scene'), 0)}", dy=-0.055)
    selfloop(ax, 0.78, MID + H, 0.44,
             f"to · {E['sigma'].get(('gripper', 'to', 'gripper'), 0)} (dense)")
    ax.annotate("the cloud is in the end-effector frame, so σ sees relative\n"
                "geometry only. Radius edges: these two counts are for this\n"
                "sample, the dense one is structural.",
                (0.0, 0.00), ha="left", va="bottom", fontsize=7.0, color=MUTED)

    # ---- phi
    ax = axes[1]
    stage_axes(ax, "φ — context",
               "extra source nodes, no extra weights:\n"
               "that is what \u201cin-context\u201d means here",
               m["params"]["phi"])
    chip(ax, 0.00, TOP, 0.50, H, f"demo gripper × {n_wp * g}",
         f"{m['num_demos']} demos × {per_demo} waypoints", BLUE)
    chip(ax, 0.00, BOT, 0.50, H, f"history gripper × {n_hist * g}",
         f"{n_hist} past frames · Extension A", ORANGE)
    chip(ax, 0.63, MID, 0.37, H, f"current × {g}", "destination", INK)
    link(ax, (0.50, TOP + H * 0.4), (0.63, MID + H * 0.75),
         f"ctx · {E['phi'].get(('gripper', 'ctx', 'gripper'), 0)}", rad=0.18,
         dy=0.085, dx=0.035)
    link(ax, (0.50, BOT + H * 0.6), (0.63, MID + H * 0.25),
         f"hist · {E['phi'].get(('gripper', 'hist', 'gripper'), 0)}",
         rad=-0.18, colour=ORANGE, dy=-0.085, dx=0.035)
    lines = []
    if m["unused"]["phi"]:
        names = ", ".join(f"{a}—{r}→{b}" for a, r, b in m["unused"]["phi"])
        lines.append(f"{names}: declared, 0 edges built")
    ax.annotate("\n".join(lines), (0.0, 0.10), ha="left", va="bottom",
                fontsize=7.0, color=GREY)
    ax.annotate("demo waypoints are encoded without their pose, so every ctx\n"
                "edge carries identical endpoints — one bit per waypoint "
                "reaches φ.",
                (0.0, 0.00), ha="left", va="bottom", fontsize=7.0,
                color=ORANGE)

    # ---- psi
    ax = axes[2]
    stage_axes(ax, "ψ — action",
               "a flow per action keypoint, projected back\n"
               "onto SE(3) by SVD", m["params"]["psi"])
    chip(ax, 0.00, TOP, 0.44, H, f"gripper × {g}", "context-conditioned", BLUE)
    chip(ax, 0.00, BOT, 0.44, H, f"scene × {sc}", "context-conditioned", GREEN)
    chip(ax, 0.58, MID, 0.42, H, f"action × {n_act}",
         f"{m['pred_horizon']} steps × {g} keypoints", INK)
    link(ax, (0.44, TOP + H * 0.4), (0.58, MID + H * 0.75),
         f"act · {E['psi'].get(('gripper', 'act', 'action'), 0)}", rad=0.18,
         dy=0.085, dx=0.035)
    link(ax, (0.44, BOT + H * 0.6), (0.58, MID + H * 0.25),
         f"act · {E['psi'].get(('scene', 'act', 'action'), 0)}", rad=-0.18,
         colour=GREEN, dy=-0.085, dx=0.035)
    selfloop(ax, 0.79, MID + H, 0.42,
             f"act · {E['psi'].get(('action', 'act', 'action'), 0)} (dense)")
    ax.annotate(f"→ SVD → {m['pred_horizon']} rigid transforms, denoised over "
                "4 DDIM steps.\nKeypoints move along the flow; the displaced "
                "set is projected,\nso predictions are valid SE(3) by "
                "construction.",
                (0.0, 0.00), ha="left", va="bottom", fontsize=7.0, color=MUTED)

    for x in (0.337, 0.665):
        fig.text(x, 0.47, "\u2192", fontsize=17, color=GREY, ha="center",
                 va="center")

    fig.suptitle("Three sequential heterogeneous graph transformers. Every "
                 "count here is measured from the model, not drawn",
                 fontsize=10.4, color=INK, x=0.02, ha="left", y=0.975)
    fig.text(0.02, 0.008,
             f"{m['layers']} layers per stage · hidden {m['hidden']} · "
             f"{m['params_total'] / 1e6:.1f}M parameters in "
             f"{m['tensors_total']} tensors · measured on "
             f"checkpoints/trained/{m['variant']}/model.pt, validation task 0",
             fontsize=7.0, color=MUTED, ha="left")
    save(fig, out, "fig1_graph_architecture")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--figures", nargs="+", default=["1", "2", "3"],
                   choices=["1", "2", "3"])
    p.add_argument("--variant", default="history")
    p.add_argument("--evidence", default=EVIDENCE)
    p.add_argument("--out", default="figures")
    args = p.parse_args(argv)

    if {"2", "3"} & set(args.figures):
        ev = json.loads(Path(args.evidence).read_text())
        if "2" in args.figures:
            figure2(ev, args.out)
        if "3" in args.figures:
            figure3(ev, args.out, variant=args.variant)
    if "1" in args.figures:
        m = measure_architecture(variant=args.variant)
        print(json.dumps({k: v for k, v in m.items()
                          if k not in ("declared", "built", "unused")},
                         indent=1))
        for s in ("sigma", "phi", "psi"):
            print(f"{s}: built {m['built'][s]}  unused {m['unused'][s]}")
        figure1(m, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
