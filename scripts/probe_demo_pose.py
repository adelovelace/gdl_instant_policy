"""Is the demonstration-pose fix free, or does it need retraining?

    ./docker/run.sh python3 scripts/probe_demo_pose.py --batches 60

The report's mechanistic section shows demonstrations reach the network as one
bit per waypoint, because demo waypoints are encoded without their pose and so
every `ctx` edge carries identical endpoints. The obvious repair is to thread
the pose through, exactly as `history.py` already does for past frames.

The obvious hope is that this can be done at inference, on weights already
trained, and an in-context policy falls out for free. It cannot, and this script
is the measurement rather than the argument. Threading the pose opens the
channel - demo waypoints stop coinciding - but the trained weights have never
received a gradient telling them that demonstration geometry predicts
anything, so the new variation arrives as noise and the loss gets worse.

Two reference frames are tried, because the choice is not obvious and the
conclusion should not depend on it:

    demo-start   relative to the demonstration's own first waypoint
    query-now    relative to the query's current pose, which is what the
                 `ctx` edges actually point at

Both are reported against the unmodified model on identical data.

Note on determinism: `val.sample` draws the demonstrations, the query
trajectory and the time offset from a stateful RNG, so the RNG is reset before
every pass. Without that the passes score different data and the comparison
measures sampling noise instead of the encoding.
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", default="history")
    p.add_argument("--batches", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from scripts.analyse_history import load, val_loss

    model, val = load(args.variant, num_demos=2)
    orig_encode, orig_loss = model.encode_demos, model.compute_loss
    live = {"T": None}

    def loss_capturing_live(full_sample, *a, **kw):
        live["T"] = np.asarray(full_sample["live"]["T_w_es"][-1], float)
        return orig_loss(full_sample, *a, **kw)

    def make_patch(frame):
        def patched(demos, device):
            out = []
            for demo in demos[: model._num_demos]:
                poses = demo["T_w_es"]
                ref = (np.asarray(poses[0], float) if frame == "demo-start"
                       else (live["T"] if live["T"] is not None else np.eye(4)))
                inv_ref = np.linalg.inv(ref)
                for k, (pcd, grip) in enumerate(zip(demo["obs"],
                                                    demo["grips"])):
                    T_rel = inv_ref @ np.asarray(poses[k], float)
                    out.append(model._encode_local(
                        torch.as_tensor(np.asarray(pcd), dtype=torch.float32,
                                        device=device),
                        float(np.asarray(grip).reshape(-1)[0]),
                        pose=torch.as_tensor(T_rel, dtype=torch.float32,
                                             device=device)))
            return out
        return patched

    # Confirm the patch is live before trusting any loss it produces: a patch
    # on the wrong code path would quietly report the unmodified model twice.
    val.rng = np.random.default_rng(args.seed)
    sample, _, _ = val.sample(task=0)
    before = torch.stack([d["gripper_pos"]
                          for d in orig_encode(sample["demos"], "cpu")]).numpy()
    after = torch.stack([d["gripper_pos"] for d in
                         make_patch("demo-start")(sample["demos"],
                                                  "cpu")]).numpy()
    print(f"waypoint spread   as trained {np.abs(before - before[0]).max():.4f} m"
          f"   patched {np.abs(after - after[0]).max():.4f} m")
    if np.abs(after - after[0]).max() < 1e-6:
        print("patch is not live; aborting"); return 1

    model.compute_loss = loss_capturing_live

    def run(fn, label):
        model.encode_demos = fn
        val.rng = np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        r = val_loss(model, val, args.batches)
        model.encode_demos = orig_encode
        print(f"{label:24s} loss {r['loss']:.4f}  flow {r['flow']:.5f}  "
              f"grip {r['grip']:.4f}")
        return r

    base = run(orig_encode, "as trained")
    for frame in ("demo-start", "query-now"):
        fix = run(make_patch(frame), f"pose, {frame}")
        d = 100 * (fix["loss"] - base["loss"]) / base["loss"]
        print(f"{'':24s} change {d:+.1f}%")
    model.compute_loss = orig_loss
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
