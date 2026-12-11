# Instant Policy under a Reduced Training Budget

A PyTorch Geometric reimplementation of the paper *"Instant Policy: In-Context
Imitation Learning via Graph Diffusion"* (Vosylius & Johns, ICLR 2025), trained
from scratch on 2% of the published budget, together with two extensions that
address limitations the authors themselves list: a **history subgraph** and
**collision-aware pseudo-demonstrations**.
[Paper](https://arxiv.org/abs/2411.12633) ·
[Project webpage](https://www.robot-learning.uk/instant-policy) ·
[Authors' deployment code](https://github.com/vv19/instant_policy)

<p align="center">
<img src="./figures/fig1_graph_architecture.png" alt="The three sequential heterogeneous graph transformers, with node, edge and parameter counts measured from the trained model" width="860"/>
</p>

## Setup

**Clone this repo**

```
git clone https://github.com/adelovelace/gdl_instant_policy.git
cd gdl_instant_policy
```

**Build the simulation image**

Closed-loop evaluation needs CoppeliaSim, which runs only inside the container,
so the image has to be built once. The build context is the `docker/` directory.

```
docker build --platform linux/amd64 -t instant-policy-sim:latest docker/
```

**Check the stack**

```
./docker/run.sh python3 docker/smoke_test.py
./docker/run.sh python3 -m pytest tests -q
```

The smoke test exercises CoppeliaSim, PyRep and RLBench end to end; the suite is
50 tests covering shapes, equivariance invariants, the data generator, the
demonstration-cache roundtrip and the context-capacity claims below.

`docker/run.sh` mounts the repository at `/workspace` and runs any command
inside the image. On Apple Silicon this is `linux/amd64` under emulation, which
is correct but slow, at approximately 0.43 s per environment step.

Two pinned environments are involved, both on the **same** `torch==2.4.0`,
because checkpoints cross between them: training on CentOS 7 under Python 3.10
with CUDA 12.1, and evaluation in the container on Ubuntu 20.04 under Python
3.8, which is what PyRep and CoppeliaSim 4.1 require and which in turn caps
torch at 2.4.x. Checkpoints written here are plain `state_dict` plus config, so
they load with `weights_only=True` and cross that boundary safely. Details are
in [configs/README.md](configs/README.md).

## Quick Start

### Reproduce the 2×2 study

**Generate both datasets.** Both variants come from the same scenes and the same
endpoints, so the A/B is controlled; the collision statistics for Extension B
are printed as it runs.

```
./docker/run.sh python3 -m datagen.generate --n 4000 --out data/pd
```

**Train the four variants.** All four take the same `--steps`, or the comparison
measures training budget instead of architecture.

```
python3 train.py --variant baseline  --data data/pd/pd_vanilla.npz   --steps 50000
python3 train.py --variant history   --data data/pd/pd_vanilla.npz   --steps 50000
python3 train.py --variant collision --data data/pd/pd_collision.npz --steps 50000
python3 train.py --variant full      --data data/pd/pd_collision.npz --steps 50000
```

Checkpoints land in `checkpoints/<variant>/model.pt`, where `sweep.sh` finds
them, as it does under `checkpoints/trained/` or wherever `CKPT_ROOT` points. On
a cluster, `scripts/train_all.slurm` trains all four sequentially in one job,
staging to node-local scratch and copying back after each variant.

**Evaluate closed-loop in RLBench.** Paired by seed, restartable, and with a
noise floor measured by re-running one variant unchanged.

```
./scripts/sweep.sh
```

**Analyse the graph.** Attention mass per relation and inference-time edge
ablation; CPU only, no simulator needed.

```
./docker/run.sh python3 scripts/analyse_history.py
```

Training ran on a single A100 40 GB and took approximately 38 GPU-hours for all
four variants. Evaluation takes approximately 45 min per variant for 4 tasks ×
25 rollouts.

## What This Adds to the Original

The authors were inspired by the capabilities shown in the language and vision
communities, where large transformers are able to utilise context, emerging as a
new machine learning paradigm: in-context learning (ICL). They applied it to
robotics in order to reduce the number of demonstrations needed, introducing
inductive bias via a graph representation and showing that such a model can be
trained entirely on procedurally generated pseudo-demonstrations. However, they
conclude that the method has a few limitations, among them that it addresses
only tasks where Markovian assumptions hold, and that it shows no collision
avoidance. This project takes those two.

- **Extension A — a history subgraph.** The single current observation is
  expanded into a short horizon of past local graphs connected sequentially.
  These enter the network through a relation of their own,
  `('gripper','hist','gripper')`, so temporal attention and demonstration
  attention are learned with separate weights rather than competing for the
  same ones. Setting `history_len=1` recovers the original architecture
  exactly, which is what makes the comparison controlled.
- **Extension B — collision-aware pseudo-demonstrations.** Straight-line
  motion between waypoints is replaced by deterministic detours around the
  obstacles present in the scene, which removes 89–94% of the colliding
  trajectories the original generator produced. See `datagen/collision.py`.

Since the authors ship no training code, the method itself had to be
reimplemented first, from the paper's appendices. The architecture is kept at
the published size throughout: three transformers of two layers each, hidden
dimension 1024, 16 attention heads of 64 dimensions, 139.0M parameters in total,
connected by the named relations `to`, `ctx`, `hist` and `act`. Those names
matter beyond bookkeeping, because being able to address a single relation is
what makes the edge ablation possible.

Everything is therefore a 2×2 design over the two extensions at one fixed step
budget, so that any difference measures architecture or data rather than
training time:

| variant | history_len | dataset | isolates |
|---|---|---|---|
| `baseline` | 1 | PD-Vanilla | reproduces the paper |
| `history` | 4 | PD-Vanilla | Extension A |
| `collision` | 1 | PD-Collision | Extension B |
| `full` | 4 | PD-Collision | both |

Due to hardware constraints all experiments were conducted entirely in
simulation, and for the same reason every variant was trained for 50k gradient
steps, roughly **2% of the authors' 2.5M-step budget**. That budget is the
single most important caveat on everything below.

## Results

The two headline results disagree with each other, and this repository is
organised around that disagreement rather than around the flattering half of it.

- **On held-out validation, the history subgraph works.** It reduces validation
  loss by a factor of 3.0 at identical parameter count, from 0.2317 for
  `baseline` to 0.0778 for `history`.
- **On closed-loop evaluation it does not.** Every variant scores 0 out of 25 on
  all four RLBench tasks, and the history variants finish *further* from the
  target than the baseline rather than closer: on `lamp_on` the median closest
  approach is 20.0 cm against 12.6 cm, and the arm is blocked on 12 of 25
  rollouts against 5 of 25. The noise floor is approximately 0.4 cm and one
  blocked rollout, so these gaps are real rather than jitter.
- **The edge ablation reconciles them.** Removing the `hist` edges at inference,
  on exactly the same weights, raises validation loss by a factor of 11, from
  0.0778 to 0.8452. Removing the demonstration `ctx` edges, by contrast,
  *improves* every variant, from 0.0778 to 0.0689. The model had learned to use
  the history it was given and learned to ignore the demonstrations, which is
  precisely the opposite of in-context learning.

The reason turns out not to be the training budget, and this is the single most
important finding reported here. Demonstration waypoints are encoded without
their pose, so all of them place their six gripper keypoints on the canonical
frame, and consequently every `ctx` edge carries the same endpoints and the same
relative-position attribute. The gripper node features, being an embedding of
the keypoint index plus a projection of the gripper scalar, never read the point
cloud at all. One scalar per waypoint, the binary gripper state, is therefore
the entire content a demonstration delivers to the network. The measured
attention is exactly what that predicts: over the 120 `ctx` edges arriving at a
current keypoint the weights take exactly two values, 0 and 1/60, with the
boundary at the grasp. Furthermore, the contrast with `hist` is itself the
diagnostic, since history frames *are* encoded with their relative pose, and
that single difference separates the relation that works from the one that does
not. The four checks behind these statements are in
`tests/test_context_capacity.py`, written so that threading the pose through
makes those tests fail rather than leaving a stale claim in place.

## Notes on Observed Performance

A number of things are worth knowing before any number above is read as
evidence, or any of it is run again:

- **The defect is in this implementation, not in Instant Policy.** Repairing it
  would require retraining all four variants, and that is measured rather than
  assumed: `scripts/probe_demo_pose.py` threads the pose through at inference
  time and shows the channel does open, the spread across a demonstration's
  waypoints going from exactly 0 to 0.41 m, while validation loss nevertheless
  gets worse, by 11.8% against the demonstration's own first pose and by 10.6%
  against the query's current pose, over 60 batches. Both reference frames
  agree, so the conclusion does not rest on that choice.
- **One earlier claim is withdrawn rather than repeated.** At 16 validation
  batches the ablation produced a clean split, with the `H=1` variants appearing
  to predict motion better without demonstrations and the `H=4` variants worse;
  at 160 batches every sign reversed. That intermediate result was sampling
  noise. The ablation differences quoted above are one to two orders of
  magnitude larger than that variation, and the attention statistics are direct
  measurements rather than differences of noisy means.
- **Evaluation must be paired, and getting it wrong costs everything.**
  RLBench's demonstration planner samples from an RNG that `numpy`'s global seed
  does not reach: collecting twice from the same seed produced demonstrations of
  103 and then 64 frames, with final gripper poses 1.2 m apart. Had
  demonstrations been collected per variant, each would have been scored on what
  is effectively a different task. They are therefore collected once, cached as
  processed contexts in `runs/demos`, and read by every variant from the same
  bytes; each result additionally records the SHA-256 of the file that produced
  it.
- **The camera set is not a tuning knob.** `eval/obs_config.py` renders point
  cloud and mask on exactly the three cameras the authors fuse, namely front,
  left_shoulder and right_shoulder. Changing it changes what the policy sees and
  invalidates any comparison against the released weights.
- **Figures are generated, never drawn.** The five figures in
  [figures/](figures/) are produced by the scripts beside them, so if a number
  changes they are regenerated rather than edited; a figure edited by hand stops
  being evidence of anything.

## Repository Layout

```
src/ip_graph/      the model: encoders, graph construction, the three
                   transformers, SE(3) flow-matching diffusion, history
datagen/           pseudo-demonstration generator, both variants
                   (collision.py is Extension B)
train.py           train one variant
eval/              RLBench harness: rollouts, metrics, collision tracking,
                   the policy wrapper and its demonstration cache
scripts/           sweep.sh (paired evaluation), analyse_history.py
                   (attention + edge ablation), probe_demo_pose.py,
                   make_figures.py, SLURM jobs, W&B helpers
docker/            CoppeliaSim 4.1 + PyRep + RLBench image, and run.sh
configs/           pinned training environment
figures/           five generated figures, SVG and PNG
tests/             50 tests: shapes, invariants, datagen, cache roundtrip,
                   context capacity
```

## Not in the Repository

Generated and large artifacts are gitignored, specifically `data/` at 76 MB per
dataset variant, `runs/` holding evaluation summaries, consoles and the
demonstration cache, `checkpoints/` holding the trained weights, and `wandb/`.
All of them are reproducible from the commands above. The provenance that cannot
be regenerated is versioned instead, for which see
[checkpoints/reference/README.md](checkpoints/reference/README.md).

The authors ship no training code: their repository contains only deployment
scripts and a compiled `instant_policy.so`. The model here is therefore
reimplemented from the paper's appendices, with their `.pyi` stub fixing the
signatures and their released weights serving as a reference policy.

> **Loading the authors' released `model.pt` unpickles it, which executes code.**
> This is unavoidable when evaluating someone's published checkpoint, but it
> should be run inside the container and never on the host. Expected sha256
> `119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5`.

# Citing

The method reproduced and extended here is the authors':

```
@inproceedings{vosylius2024instant,
  title={Instant Policy: In-Context Imitation Learning via Graph Diffusion},
  author={Vosylius, Vitalis and Johns, Edward},
  booktitle = {Proceedings of the International Conference on Learning Representations (ICLR)},
  year={2025}
}
```
