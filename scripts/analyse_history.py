"""Evidence that the history subgraph is or is not load-bearing.

The four-variant sweep came out against Extension A: `history` reaches 2.9x
lower validation loss than `baseline` yet ends up *further* from the target in
every RLBench task. That leaves one question the sweep cannot answer - is the
temporal pathway actually used, or is it inert and the validation gain comes
from somewhere else? The two are completely different findings:

  used, but does not help reaching  -> a real result about where temporal
                                       context helps, worth reporting
  inert                             -> an implementation defect, and the
                                       validation gain needs another
                                       explanation

Two measurements decide it, both offline - no simulator, no rollouts:

  1. ATTENTION MASS.  What share of attention in each stage lands on the
     `gripper -hist-> gripper` relation. A pathway carrying ~0 attention is
     not being used.
  2. EDGE ABLATION.  Validation loss with the history edges removed at
     inference, on the *same* trained weights. If the loss returns toward the
     baseline's, the pathway is what produced the gain. `ctx` edges are
     ablated too as a positive control: dropping the demonstrations must hurt,
     and if it does not, the harness is measuring nothing.

Run inside the container:
    ./docker/run.sh python3 scripts/analyse_history.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")

HIST = ("gripper", "hist", "gripper")
CTX = ("gripper", "ctx", "gripper")

# The variants whose checkpoints carry a history window at all. baseline and
# collision are history_len=1, so there is no `hist` relation to ablate and
# they appear only as the reference loss.
VARIANTS = {
    "baseline":  {"history_len": 1, "data": "data/pd/pd_vanilla.npz"},
    "history":   {"history_len": 4, "data": "data/pd/pd_vanilla.npz"},
    "collision": {"history_len": 1, "data": "data/pd/pd_collision.npz"},
    "full":      {"history_len": 4, "data": "data/pd/pd_collision.npz"},
}


def load(variant, num_demos=2):
    from ip_graph.data import load_splits
    from ip_graph.model import GraphDiffusion

    cfg = VARIANTS[variant]
    ck = f"checkpoints/trained/{variant}/model.pt"
    model = GraphDiffusion.load_from_checkpoint(ck, device="cpu")
    model.eval()
    model.set_num_demos(num_demos)
    # Same split as training: by task, 10% val, fixed rng. Reusing load_splits
    # rather than re-deriving it is the point - a different split would make
    # these numbers incomparable to the val_loss the training run logged.
    _, val = load_splits(cfg["data"], num_demos=num_demos,
                         history_len=cfg["history_len"])
    return model, val


def val_loss(model, val, num_batches, drop=None):
    """train.py:evaluate, with an optional ablation. Noise levels pinned the
    same way, so the numbers sit beside the training curve."""
    totals = {"loss": 0.0, "flow": 0.0, "grip": 0.0}
    levels = np.linspace(0.1, 0.9, 5)
    n = 0
    with torch.no_grad():
        for i in range(num_batches):
            sample, gt_a, gt_g = val.sample(task=i % len(val))
            out = model.compute_loss(sample, torch.tensor(gt_a),
                                     torch.tensor(gt_g),
                                     timestep=float(levels[i % len(levels)]),
                                     drop_edge_types=drop)
            for k in totals:
                totals[k] += float(out[k])
            n += 1
    return {k: v / max(1, n) for k, v in totals.items()}


def attention_profile(model, val, num_batches, num_past=3, n_cur=6):
    """Two sound measures of what the attention does.

    A third measure was tried first and discarded: the share of summed
    attention weight per relation. It is meaningless here. TransformerConv
    softmaxes over each relation separately, so sum(alpha) is identically
    (destination nodes x heads) - verified exactly, every relation - and the
    "share" only reports how many destination nodes a relation happens to
    have. Likewise mean(alpha) == 1/in-degree is an algebraic identity when
    in-degree is constant, not a finding. Cross-relation importance is what
    the *ablation* measures; attention can only say how selectively each
    relation is read.

      selectivity: entropy of each destination node's incoming distribution,
        normalised by log(in-degree). 1.0 = uniform, i.e. the relation is read
        indiscriminately; 0.0 = one edge takes everything.
      lag profile: for attention arriving at the *current* step over the
        history relation, which past frame it comes from. lag 1 is the
        previous frame, lag `num_past` the oldest in the window. This is the
        measure that decides whether Extension A uses its window or collapses
        onto the most recent frame - a one-hot-on-lag-1 profile would mean the
        window is decorative.
    """
    from collections import Counter
    sel = {}
    mass, picks = Counter(), Counter()
    with torch.no_grad():
        for i in range(num_batches):
            sample, _, _ = val.sample(task=i % len(val))
            cap = {}
            model.predict_actions(sample, capture=cap)
            for stage, rels in cap.items():
                for et, layers in rels.items():
                    for ei, a in layers:
                        A = a if a.dim() > 1 else a.unsqueeze(1)
                        src, dst = ei[0], ei[1]
                        ent = []
                        for d in torch.unique(dst):
                            q = A[dst == d]
                            if q.shape[0] < 2:
                                continue
                            pr = q.clamp_min(1e-12)
                            e = -(pr * pr.log()).sum(0) / np.log(q.shape[0])
                            ent.append(float(e.mean()))
                        if ent:
                            k = (stage, "|".join(et))
                            r = sel.setdefault(k, [0.0, 0, 0])
                            r[0] += sum(ent); r[1] += len(ent)
                            r[2] = int((dst == dst[0]).sum())
                        if et != HIST:
                            continue
                        base = (int(src.max()) - n_cur * num_past + 1
                                if int(src.max()) >= n_cur else 0)
                        keep = dst < n_cur         # arriving at the current step
                        if int(keep.sum()) == 0:
                            continue
                        s_, d_, w_ = src[keep], dst[keep], A[keep].mean(1)
                        lag = lambda j: (0 if j < n_cur  # noqa: E731
                                         else num_past - ((j - base) // n_cur))
                        for j, wv in zip(s_.tolist(), w_.tolist()):
                            mass[lag(j)] += wv
                        for d in torch.unique(d_):
                            q = (d_ == d)
                            picks[lag(int(s_[q][w_[q].argmax()]))] += 1
    tot = sum(mass.values()) or 1.0
    ptot = sum(picks.values()) or 1
    return {
        "selectivity": {"|".join(k[1].split("|")): {
            "stage": k[0], "entropy": v[0] / max(1, v[1]), "in_degree": v[2]}
            for k, v in sorted(sel.items())},
        "hist_lag": {str(l): {"attention_mass": mass[l] / tot,
                              "argmax_share": picks[l] / ptot}
                     for l in sorted(set(mass) | set(picks))},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variants", nargs="+", default=sorted(VARIANTS))
    p.add_argument("--batches", type=int, default=160,
                   help="matches train.py --val-batches, so the reference "
                        "loss reproduces the logged one")
    p.add_argument("--attn-batches", type=int, default=8)
    p.add_argument("--out", default="runs/analysis/history_evidence.json")
    args = p.parse_args(argv)

    report = {}
    for v in args.variants:
        hist_len = VARIANTS[v]["history_len"]
        print(f"\n=== {v}  (history_len={hist_len}) ===", flush=True)
        model, val = load(v)
        torch.manual_seed(0)

        ref = val_loss(model, val, args.batches)
        print("  val loss          "
              f"loss {ref['loss']:.4f}  flow {ref['flow']:.5f}  grip {ref['grip']:.4f}")

        entry = {"history_len": hist_len, "val": ref, "ablations": {}}

        if hist_len > 1:
            torch.manual_seed(0)
            ab = val_loss(model, val, args.batches, drop={HIST})
            entry["ablations"]["drop_hist"] = ab
            print("  - history edges   "
                  f"loss {ab['loss']:.4f}  flow {ab['flow']:.5f}  grip {ab['grip']:.4f}"
                  f"   ({(ab['loss']/ref['loss']-1)*100:+.1f}% loss)")

        torch.manual_seed(0)
        ctx = val_loss(model, val, args.batches, drop={CTX})
        entry["ablations"]["drop_ctx"] = ctx
        print("  - context edges   "
              f"loss {ctx['loss']:.4f}  flow {ctx['flow']:.5f}  grip {ctx['grip']:.4f}"
              f"   ({(ctx['loss']/ref['loss']-1)*100:+.1f}% loss)  [positive control]")

        prof = attention_profile(model, val, args.attn_batches,
                                 num_past=max(0, hist_len - 1))
        entry["attention"] = prof
        for rel, prof_v in sorted(prof["selectivity"].items()):
            if "hist" in rel or "ctx" in rel:
                print(f"  selectivity       {rel:<22} entropy "
                      f"{prof_v['entropy']:.3f}  (in-degree "
                      f"{prof_v['in_degree']}, 1.0 = read uniformly)")
        if prof["hist_lag"]:
            print("  history lag       " + "  ".join(
                f"lag{lg}: {lv['attention_mass']*100:.0f}% mass/"
                f"{lv['argmax_share']*100:.0f}% picks"
                for lg, lv in sorted(prof["hist_lag"].items())))
        report[v] = entry

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
