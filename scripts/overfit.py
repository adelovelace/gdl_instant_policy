"""Overfit a single trajectory: the cheapest proof the model can learn at all.

If the loss will not go to ~0 on ONE sample, nothing is learnable and a long
training run would only waste cluster time discovering that. This is the test
that catches a reversed edge, a detached gradient, a target that does not match
the prediction, or a head wired to the wrong channel.

    ./docker/run.sh python3 scripts/overfit.py
    ./docker/run.sh python3 scripts/overfit.py --steps 600 --fixed-timestep
"""

import argparse
import sys
import time

sys.path.insert(0, "/workspace/src")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def make_sample(num_demos=2, num_waypoints=3, num_points=256, horizon=8, seed=0):
    """One fixed synthetic sample plus a ground-truth action trajectory.

    The trajectory is a smooth forward reach with a small rotation - structured,
    not noise, so that "the loss went down" means something was learned rather
    than memorised as an average.
    """
    rng = np.random.default_rng(seed)
    demo = {
        "obs": [rng.normal(0, 0.1, (num_points, 3)).astype(np.float32)
                for _ in range(num_waypoints)],
        "T_w_es": [np.eye(4, dtype=np.float32)] * num_waypoints,
        "grips": [1.0] * num_waypoints,
    }
    sample = {
        "demos": [demo] * num_demos,
        "live": {
            "obs": [rng.normal(0, 0.1, (num_points, 3)).astype(np.float32)],
            "T_w_es": [np.eye(4, dtype=np.float32)],
            "grips": [1.0],
        },
    }
    actions = []
    for j in range(horizon):
        s = (j + 1) / horizon
        ang = 0.3 * s
        c, sn = np.cos(ang), np.sin(ang)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]], dtype=np.float32)
        T[:3, 3] = np.array([0.0, 0.0, 0.05 * s], dtype=np.float32)
        actions.append(T)
    gt_actions = torch.tensor(np.stack(actions))
    gt_grips = torch.tensor([1.0] * (horizon // 2) + [-1.0] * (horizon - horizon // 2))
    return sample, gt_actions, gt_grips


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--scene-nodes", type=int, default=8)
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--fixed-timestep", action="store_true",
                    help="train at one noise level: isolates capacity from the "
                         "harder task of denoising at every level")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    from ip_graph.model import GraphDiffusion

    model = GraphDiffusion(hidden_dim=args.hidden, num_heads=args.heads,
                           num_layers=args.layers, scene_feat_dim=64,
                           num_scene_nodes=args.scene_nodes)
    model.set_num_demos(2)
    model.train()
    sample, gt_actions, gt_grips = make_sample(num_points=args.points)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    gen = torch.Generator().manual_seed(args.seed)

    n = sum(p.numel() for p in model.parameters())
    print(f"model: {n/1e6:.1f} M params   steps: {args.steps}   lr: {args.lr}")
    print(f"timestep: {'fixed 0.5' if args.fixed_timestep else 'uniform [0,1)'}")

    first = None
    first_flow = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        opt.zero_grad()
        out = model.compute_loss(
            sample, gt_actions, gt_grips,
            timestep=0.5 if args.fixed_timestep else None,
            generator=gen,
        )
        out["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first is None:
            first = out["loss"].item()
            first_flow = out["flow"].item()
        if step == 1 or step % max(1, args.steps // 10) == 0:
            print(f"  step {step:4d}  loss {out['loss'].item():.5f}"
                  f"  flow {out['flow'].item():.5f}"
                  f"  grip {out['grip'].item():.4f}"
                  f"  |g| {float(grad_norm):.2f}")

    last = out["loss"].item()
    dt = time.time() - t0
    print(f"\nfirst {first:.5f} -> last {last:.5f}"
          f"   ({100*(1-last/first):.1f}% reduction)   {dt:.0f}s"
          f"   {dt/args.steps*1000:.0f} ms/step")

    # Judge the terms separately. A weighted sum hides which half is broken:
    # the first run of this script "failed" with a 99% reduction in flow loss
    # because the gripper term dominated the total.
    flow_last, grip_last = out["flow"].item(), out["grip"].item()
    flow_target = 0.05 if args.fixed_timestep else 0.25
    flow_ok = flow_last < flow_target * first_flow or flow_last < 1e-3
    grip_ok = grip_last < 0.1
    print(f"flow {first_flow:.5f} -> {flow_last:.5f}"
          f"   ({100*(1-flow_last/first_flow):.1f}% reduction)"
          f"   {'OK' if flow_ok else 'NOT CONVERGED'}")
    print(f"grip {grip_last:.5f}   {'OK' if grip_ok else 'NOT CONVERGED'} (want < 0.1)")
    ok = flow_ok and grip_ok
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
