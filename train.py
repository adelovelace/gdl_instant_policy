"""Train a GraphDiffusion variant.

    python3 train.py --variant baseline  --data data/pd/pd_vanilla.npz
    python3 train.py --variant history   --data data/pd/pd_vanilla.npz
    python3 train.py --variant collision --data data/pd/pd_collision.npz
    python3 train.py --variant full      --data data/pd/pd_collision.npz

The four variants of the study. **Every one must be trained with the same
--steps**, or the comparison measures training budget rather than architecture:

    variant    history_len   dataset
    baseline        1        PD-Vanilla     (reproduces the paper)
    history         4        PD-Vanilla     (Extension A alone)
    collision       1        PD-Collision   (Extension B alone)
    full            4        PD-Collision   (both)

Checkpoints are plain state_dicts plus the config needed to rebuild the model,
never pickled modules: training runs on the cluster under Python 3.10 and
evaluation in the container under 3.8, and a state_dict crosses that boundary.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

def init_wandb(args, cfg, model_cfg, n_params):
    """Optional Weights & Biases logging.

    Enabled by --wandb or by a wandb.json next to train.py. The file matters:
    a job already queued cannot be given new CLI flags or env vars, but each
    variant starts a fresh process that re-reads this file, so logging can be
    switched on mid-run.

    Falls back to offline mode when no credentials exist for the host, so
    metrics are still captured and can be pushed later with `wandb sync`.
    Every failure path is swallowed: a metrics service must never be able to
    kill a training run.
    """
    conf = {}
    cfg_file = Path(__file__).parent / "wandb.json"
    if cfg_file.exists():
        try:
            conf = json.loads(cfg_file.read_text())
        except Exception:
            conf = {}
    if not args.wandb and not conf.get("enabled"):
        return None
    try:
        import wandb
    except ImportError:
        print("wandb requested but not installed; continuing without it", file=sys.stderr)
        return None

    base_url = conf.get("base_url") or os.environ.get("WANDB_BASE_URL")
    if base_url:
        os.environ["WANDB_BASE_URL"] = base_url
        host = base_url.split("//", 1)[-1].split("/", 1)[0]
    else:
        # Default W&B backend. Without this the host was "" and the netrc
        # check below was skipped entirely, so a perfectly good credential was
        # ignored and every run silently went offline.
        host = "api.wandb.ai"

    # Online only if a credential for this host actually exists, otherwise
    # wandb.init() blocks waiting for a login that will never come in a batch
    # job.
    have_key = bool(os.environ.get("WANDB_API_KEY"))
    if not have_key:
        try:
            have_key = host in (Path.home() / ".netrc").read_text()
        except OSError:
            have_key = False
    mode = "online" if have_key else "offline"

    # wandb writes its run directory and lock files here. Left on NFS it can
    # block indefinitely on file locking - which is exactly how the first
    # attempt hung with an empty log and an idle GPU. Node-local scratch is
    # both faster and lock-safe.
    os.environ.setdefault(
        "WANDB_DIR", os.environ.get("SCRATCH") or tempfile.gettempdir())

    try:
        # Hard timeout: a metrics service must never be able to stall training.
        settings = wandb.Settings(init_timeout=90, start_method="thread")
        run = wandb.init(
            settings=settings,
            project=conf.get("project", "instant-policy-gdl"),
            entity=conf.get("entity") or None,
            name=f"{args.variant}-{os.environ.get('SLURM_JOB_ID', 'local')}",
            group=conf.get("group", "four-variant-study"),
            job_type=args.variant,
            mode=mode,
            resume="allow",
            config={**model_cfg, "variant": args.variant, "dataset": args.data,
                    "steps": args.steps, "batch": args.batch, "lr": args.lr,
                    "num_demos": args.num_demos, "params_M": round(n_params / 1e6, 1),
                    "history_len": cfg["history_len"], "seed": args.seed},
        )
        print(f"wandb: {mode} run '{run.name}'"
              + (f" -> {run.url}" if mode == "online" else
                 " (offline; push later with `wandb sync`)"))
        return run
    except Exception as exc:  # noqa: BLE001
        print(f"wandb init failed ({type(exc).__name__}); continuing without it",
              file=sys.stderr)
        return None


VARIANTS = {
    "baseline":  {"history_len": 1, "dataset": "vanilla"},
    "history":   {"history_len": 4, "dataset": "vanilla"},
    "collision": {"history_len": 1, "dataset": "collision"},
    "full":      {"history_len": 4, "dataset": "collision"},
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    p.add_argument("--data", required=True, help="path to a pd_*.npz")
    p.add_argument("--steps", type=int, default=20000,
                   help="SAME value for every variant, or the comparison is void")
    p.add_argument("--batch", type=int, default=4,
                   help="samples accumulated per optimiser step (graphs vary in "
                        "size, so they are accumulated rather than stacked)")
    p.add_argument("--lr", type=float, default=1e-4,
                   help="the paper uses 1e-5 for 2.5M steps; a shorter budget "
                        "needs a larger rate")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--scene-nodes", type=int, default=16)
    p.add_argument("--scene-feat", type=int, default=512)
    p.add_argument("--points", type=int, default=2048)
    p.add_argument("--num-demos", type=int, default=2)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", default=None)
    p.add_argument("--wandb", action="store_true",
                   help="log to Weights & Biases (also enabled by wandb.json)")
    p.add_argument("--amp", action="store_true", help="bf16 autocast (GPU only)")
    return p.parse_args(argv)


def evaluate(model, dataset, num_batches: int) -> dict:
    """Validation loss at fixed noise levels.

    Sampling the noise level randomly would make the validation curve jitter
    with the draw rather than with the model, so the levels are pinned and
    swept - which also shows *where* denoising is hard.
    """
    model.eval()
    totals = {"loss": 0.0, "flow": 0.0, "grip": 0.0}
    levels = np.linspace(0.1, 0.9, 5)
    n = 0
    with torch.no_grad():
        for i in range(num_batches):
            sample, gt_actions, gt_grips = dataset.sample(task=i % len(dataset))
            out = model.compute_loss(
                sample, torch.tensor(gt_actions), torch.tensor(gt_grips),
                timestep=float(levels[i % len(levels)]))
            for k in totals:
                totals[k] += float(out[k])
            n += 1
    model.train()
    return {k: v / max(1, n) for k, v in totals.items()}


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = VARIANTS[args.variant]

    expected = cfg["dataset"]
    if expected not in Path(args.data).stem:
        print(f"WARNING: variant '{args.variant}' expects the {expected} dataset "
              f"but --data is {args.data}. This is almost certainly a mistake: "
              f"it would confound Extension B with Extension A.", file=sys.stderr)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from ip_graph.data import load_splits
    from ip_graph.model import GraphDiffusion

    history_len = cfg["history_len"]
    train_set, val_set = load_splits(
        args.data, num_demos=args.num_demos, history_len=history_len,
        num_points=args.points, seed=args.seed)

    model_cfg = dict(hidden_dim=args.hidden, num_heads=args.heads,
                     num_layers=args.layers, num_scene_nodes=args.scene_nodes,
                     scene_feat_dim=args.scene_feat, history_len=history_len)
    model = GraphDiffusion(device=args.device, **model_cfg)
    model.set_num_demos(args.num_demos)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        start_step = ck["step"]
        print(f"resumed from {args.resume} at step {start_step}")

    out_dir = Path(args.out) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)

    # Metrics are mirrored to a second, durable location. On the cluster --out
    # points at node-local scratch (checkpoints are 1.5 GB; writing those to
    # NFS every save would stall training), but scratch is DELETED when the job
    # ends - so a run that dies mid-variant would take its loss curve with it.
    # The log is a few KB, so writing it to both places costs nothing.
    log_paths = [out_dir / "log.jsonl"]
    durable = Path("checkpoints") / args.variant / "log.jsonl"
    if durable.resolve() != (out_dir / "log.jsonl").resolve():
        durable.parent.mkdir(parents=True, exist_ok=True)
        log_paths.append(durable)

    def log_metrics(record: dict) -> None:
        line = json.dumps(record) + "\n"
        for path in log_paths:
            try:
                with path.open("a") as f:
                    f.write(line)
            except OSError:
                pass  # a stalled mirror must never kill a training run
        if wb is not None:
            try:
                wb.log({k: v for k, v in record.items() if k != "step"},
                       step=record["step"])
            except Exception:
                pass  # same rule for the metrics service

    n_params = sum(p.numel() for p in model.parameters())
    print(f"variant {args.variant}  history_len={history_len}  data={args.data}")
    print(f"tasks: {len(train_set)} train / {len(val_set)} val")
    print(f"model: {n_params/1e6:.1f} M params on {args.device}")
    print(f"steps: {args.steps}  batch: {args.batch}  lr: {args.lr}", flush=True)
    # After the header on purpose: if W&B stalls, the log already shows how far
    # startup got instead of being empty.
    wb = init_wandb(args, cfg, model_cfg, n_params)

    use_amp = args.amp and args.device.startswith("cuda")
    t0 = time.time()
    running = []

    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad()
        step_loss = 0.0
        for _ in range(args.batch):
            sample, gt_actions, gt_grips = train_set.sample()
            if use_amp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.compute_loss(sample, torch.tensor(gt_actions),
                                             torch.tensor(gt_grips))
            else:
                out = model.compute_loss(sample, torch.tensor(gt_actions),
                                         torch.tensor(gt_grips))
            (out["loss"] / args.batch).backward()
            step_loss += float(out["loss"]) / args.batch
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(step_loss)

        if step % 50 == 0 or step == 1:
            mean = float(np.mean(running[-50:]))
            rate = (step - start_step) / max(1e-9, time.time() - t0)
            eta = (args.steps - step) / max(1e-9, rate) / 60
            print(f"  step {step:6d}/{args.steps}  loss {mean:.4f}"
                  f"  |g| {float(grad_norm):.2f}  lr {sched.get_last_lr()[0]:.2e}"
                  f"  {rate:.2f} it/s  eta {eta:.0f}m", flush=True)
            log_metrics({"step": step, "train_loss": mean,
                         "lr": sched.get_last_lr()[0]})

        if step % args.val_every == 0 or step == args.steps:
            val = evaluate(model, val_set, args.val_batches)
            print(f"  [val] step {step}  loss {val['loss']:.4f}"
                  f"  flow {val['flow']:.4f}  grip {val['grip']:.4f}", flush=True)
            log_metrics({"step": step, **{f"val_{k}": v for k, v in val.items()}})

        if step % args.save_every == 0 or step == args.steps:
            torch.save({"state_dict": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step, "config": model_cfg,
                        "variant": args.variant, "data": args.data,
                        "num_demos": args.num_demos},
                       out_dir / "model.pt")

    if wb is not None:
        try:
            wb.finish()
        except Exception:
            pass
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {out_dir/'model.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
