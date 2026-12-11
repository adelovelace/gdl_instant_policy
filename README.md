# Instant Policy under a Reduced Training Budget

A PyTorch Geometric reimplementation of *Instant Policy: In-Context Imitation
Learning via Graph Diffusion* (Vosylius & Johns, ICLR 2025, arXiv 2411.12633v2),
plus two extensions, trained at 50k gradient steps — about **2% of the authors'
2.5M-step budget** — and evaluated closed-loop in RLBench.

The method casts in-context imitation as diffusion over one heterogeneous graph
that holds the current observation, a handful of demonstrations and the future
actions together, trained entirely on procedurally generated
pseudo-demonstrations. Three sequential heterogeneous graph transformers σ, ϕ, ψ
(2 layers each, hidden 1024, 16 heads × 64 dim, 139.0M parameters) process it in
stages, connected by named relations — `to`, `ctx`, `hist`, `act` — which is also
what makes the edge ablation below possible.

**Extension A — history subgraph.** Replaces the single current observation with
a short temporal window, entering through its own relation
`('gripper','hist','gripper')` so temporal and demonstration attention are
learned with separate weights. `history_len=1` is the exact baseline.

**Extension B — collision-aware pseudo-demonstrations.** Replaces straight-line
interpolation between waypoints with deterministic detours around obstacles,
removing 89–94% of colliding training trajectories.

Everything is a 2×2 design over the two extensions, with one fixed step budget:

| variant | history_len | dataset | isolates |
|---|---|---|---|
| `baseline` | 1 | PD-Vanilla | reproduces the paper |
| `history` | 4 | PD-Vanilla | Extension A |
| `collision` | 1 | PD-Collision | Extension B |
| `full` | 4 | PD-Collision | both |

## Deliverables

| | |
|---|---|
| [presentation/](presentation/) | 21-slide talk, as source files with speaker notes |
| [figures/](figures/) | five generated figures — architecture, the two result panels, the collision demo, the attention graph — SVG + PNG |

## What we found

The two results disagree, and the repository is organised around that rather
than around the flattering half.

**Held-out validation.** The history subgraph reduces validation loss 3.0×
at identical parameter count (`baseline` 0.2317 → `history` 0.0778).

**Closed-loop RLBench.** Every variant scores **0/25 on all four tasks**, and
the history variants finish *further* from the target than the baseline
(`lamp_on` median closest approach 20.0 cm vs 12.6 cm; blocked on 12/25 rollouts
vs 5/25). Re-running one variant unchanged puts the noise floor at ~0.4 cm and
one blocked rollout, so those gaps are real rather than jitter.

**The ablation that reconciles them.** Removing the `hist` edges at inference on
the same weights raises validation loss 11× (0.0778 → 0.8452), so the temporal
pathway is genuinely load-bearing. But removing the demonstration `ctx` edges
*improves* every variant (0.0778 → 0.0689).

**Why `ctx` is inert, and it is not the budget.** Demonstration waypoints are
encoded without their pose, so all of them put their six gripper keypoints on
the canonical frame and every `ctx` edge carries the same endpoints and the same
relative-position attribute. The gripper node features never read the point
cloud. One scalar per waypoint — the binary gripper state — is therefore the
entire content a demonstration delivers to the network. Measured `ctx` attention
takes exactly two values over the 120 incoming edges, 0 and 1/60, split at the
grasp. History frames *are* encoded with their relative pose, which is the one
difference between the relation that works and the one that does not. The four
checks behind this are in `tests/test_context_capacity.py`, written so that
fixing the encoder makes them fail rather than leaving a stale claim in place.

This is a defect in this implementation, not a property of Instant Policy, and
fixing it would require retraining all four variants. That last point is
measured, not assumed: `scripts/probe_demo_pose.py` threads the pose through at
inference time and shows the channel opens (waypoint spread 0 to 0.41 m) while
validation loss gets worse, by 11.8% relative to the demonstration's own first
pose and 10.6% relative to the query's current pose, over 60 batches.

One earlier claim from this analysis is withdrawn rather than repeated. At 16
validation batches the ablation produced a clean split — the `H=1` variants
appearing to predict motion better without demonstrations, the `H=4` variants
worse — and at 160 batches every sign reversed. That intermediate result was
sampling noise. The ablation differences we do quote are one to two orders of
magnitude larger than that variation, and the attention statistics are direct
measurements rather than differences of noisy means.

## Layout

    src/ip_graph/      the model: encoders, graph construction, the three
                       transformers, SE(3) flow-matching diffusion, history
    datagen/           pseudo-demonstration generator, both variants
                       (collision.py is Extension B)
    train.py           train one variant
    eval/              RLBench harness: rollouts, metrics, collision tracking,
                       the policy wrapper and its demonstration cache
    scripts/           sweep.sh (paired evaluation), analyse_history.py
                       (attention + edge ablation), SLURM jobs, W&B helpers
    docker/            CoppeliaSim 4.1 + PyRep + RLBench image, and run.sh
    configs/           pinned training environment
    tests/             46 tests: shapes, invariants, datagen, cache roundtrip

## Running it

Evaluation needs CoppeliaSim, which only runs in the container. Build it once —
the context is the `docker/` directory:

```sh
docker build --platform linux/amd64 -t instant-policy-sim:latest docker/
./docker/run.sh python3 docker/smoke_test.py       # verifies the whole stack
./docker/run.sh python3 -m pytest tests -q         # 46 tests
```

`docker/run.sh` mounts the repo at `/workspace` and runs any command inside the
image. On Apple Silicon this is `linux/amd64` under emulation: correct, but slow
(~0.43 s per environment step).

```sh
# 1. data — both variants from the same scenes and endpoints, so the A/B is
#    controlled; prints the collision statistics for Extension B
./docker/run.sh python3 -m datagen.generate --n 4000 --out data/pd

# 2. training — all four at the same --steps, or the comparison measures
#    training budget instead of architecture
python3 train.py --variant baseline  --data data/pd/pd_vanilla.npz   --steps 50000
python3 train.py --variant history   --data data/pd/pd_vanilla.npz   --steps 50000
python3 train.py --variant collision --data data/pd/pd_collision.npz --steps 50000
python3 train.py --variant full      --data data/pd/pd_collision.npz --steps 50000
#    checkpoints land in checkpoints/<variant>/model.pt; sweep.sh finds them
#    there or under checkpoints/trained/, or wherever CKPT_ROOT points
#    on a cluster: scripts/train_all.slurm trains all four sequentially in one
#    job, staging to node-local scratch and copying back after each variant

# 3. closed-loop evaluation — paired by seed, restartable, with a noise floor
./scripts/sweep.sh

# 4. mechanistic analysis — attention mass per relation and edge ablation,
#    CPU only, no simulator
./docker/run.sh python3 scripts/analyse_history.py
```

Training ran on one A100 40 GB: ~38 GPU-hours for all four variants. Evaluation
is ~45 min per variant for 4 tasks × 25 rollouts.

### Why evaluation is paired, and what it costs to get wrong

RLBench's demonstration planner samples from an RNG that `numpy`'s global seed
does not reach. Collecting twice from the same seed gave us demonstrations of
103 and then 64 frames, final gripper poses 1.2 m apart. Collected per variant,
each variant would have been scored on a different task and no difference
between them would have meant anything. So demonstrations are collected once,
cached as processed contexts in `runs/demos`, and every variant reads the same
bytes; each result records the SHA-256 of the file that produced it.

The camera set is likewise not a tuning knob. `eval/obs_config.py` renders point
cloud + mask on exactly the three cameras the authors fuse — front,
left_shoulder, right_shoulder. Changing it changes what the policy sees and
invalidates any comparison against the released weights.

## Not in the repository

Generated and large artifacts are gitignored: `data/` (76 MB per dataset
variant), `runs/` (evaluation summaries, consoles and the demonstration cache),
`checkpoints/` (our trained weights), `wandb/`. All are reproducible from the
commands above. The provenance that cannot be regenerated is versioned instead —
see [checkpoints/reference/README.md](checkpoints/reference/README.md).

The authors ship no training code: their repository contains only deployment
scripts and a compiled `instant_policy.so`, so the model here is reimplemented
from the paper's appendices, with their `.pyi` stub fixing the signatures and
their released weights serving as a reference policy.

> **Loading the authors' released `model.pt` unpickles it, which executes code.**
> Unavoidable when evaluating someone's published checkpoint, but run it inside
> the container, never on the host. Expected sha256
> `119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5`.

## Environments

Two pinned environments on the **same** `torch==2.4.0`, because checkpoints
cross between them: training on CentOS 7 under Python 3.10 with CUDA 12.1,
evaluation in the container on Ubuntu 20.04 under Python 3.8 (which is what
PyRep and CoppeliaSim 4.1 require, and which caps torch at 2.4.x). Our
checkpoints are plain `state_dict` + config, so they load with
`weights_only=True` and cross that boundary safely. Details in
[configs/README.md](configs/README.md).
