# Instant Policy under a Reduced Training Budget

## The original method and its limitations

The authors of *Instant Policy: In-Context Imitation Learning via Graph
Diffusion* (Vosylius & Johns, ICLR 2025, arXiv:2411.12633v2) were inspired by
the impressive capabilities shown in the language and vision communities, where
large transformers are able to utilise context, emerging as a new machine
learning paradigm: in-context learning (ICL). They took advantage of this to
apply it to robotics in order to reduce the number of demonstrations needed to
train a model. Instant Policy is designed to learn new tasks instantly, with no
extra training, just from one or two demonstrations provided at inference time.
It was implemented through two key components. First, introducing inductive bias
via a graph representation, in which the current observation, the demonstrations
and the future actions are held together in a single heterogeneous graph and
processed in stages by three sequential graph transformers σ, ϕ and ψ. Second,
showing that such a model can be trained entirely on procedurally generated
pseudo-demonstrations, so that no human demonstration data is required at all.
Moreover, their experiments included both simulated and real-world tasks and
showed that Instant Policy can learn a variety of tasks while achieving a higher
task success rate than state-of-the-art (SOTA) baselines trained on the same
data.

However, they conclude that even though Instant Policy shows strong performance,
it has a few limitations. The first one is, as with many other approaches, the
availability of segmented point clouds for sufficient observability. Second,
point cloud observations lack the richness of other representations, such as
colour or other semantic representations. Third, the method only focuses on
tasks where Markovian assumptions hold — that is, on a relatively short horizon.
Fourth, the policy is sensitive to the quality of the downsampling of
demonstrations at inference. Fifth, it does not show collision avoidance or
proper end-to-end control of the entire configuration space of the robot arm.
Finally, for tasks requiring high precision, extremely low tolerance, or rich
contact dynamics, precision is lacking.

## What this project adds

Therefore, this project focuses on two main components, the third and the
fifth points, addressing key limitations of the original paper. Since the
authors ship no training code, the method itself had to be reimplemented first,
in PyTorch Geometric and from the paper's appendices, which is what the rest of
this repository contains.

The first extension adds a **history subgraph**, in order to overcome the
Markovian bottleneck noted by the authors. The single current observation is
expanded into a short horizon of past local graphs connected sequentially, and
these enter the network through a relation of their own,
`('gripper','hist','gripper')`, so that temporal attention and demonstration
attention are learned with separate weights rather than competing for the same
ones. Setting `history_len=1` recovers the original architecture exactly, which
is what makes the comparison below a controlled one.

The second extension introduces **collision-aware pseudo-demonstrations** during
training, in order to address the limitation regarding collision avoidance. The
simulation data generation pipeline was upgraded to produce collision-aware
trajectories rather than simple geometric interpolations: straight-line motion
between waypoints is replaced by deterministic detours around the obstacles
present in the scene, which removes 89–94% of the colliding training
trajectories the original generator produced.

The goal was to compare the original baseline model against the new
implementation across a suite of simulated manipulation tasks. Due to hardware
constraints, all experiments were conducted entirely in simulation, and, for the
same reason, every variant was trained for 50k gradient steps, which is roughly
**2% of the authors' 2.5M-step budget**. This budget is the single most
important caveat on everything reported below. The architecture itself is kept
at the published size throughout: three transformers of two layers each, hidden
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

Alongside the code, this repository holds the [presentation/](presentation/) as
a 21-slide talk in source form with speaker notes, and [figures/](figures/),
five generated figures covering the architecture, the two result panels, the
collision demonstration and the attention graph, in SVG and PNG.

## What the experiments showed

The two headline results disagree with each other, and this repository is
organised around that disagreement rather than around the flattering half of it.

On **held-out validation**, the history subgraph works, and works clearly: it
reduces validation loss by a factor of 3.0 at identical parameter count, from
0.2317 for `baseline` to 0.0778 for `history`. On **closed-loop evaluation in
RLBench**, however, every variant scores 0 out of 25 on all four tasks, and the
history variants finish *further* from the target than the baseline rather than
closer; on `lamp_on` the median closest approach is 20.0 cm against 12.6 cm, and
the arm is blocked on 12 of 25 rollouts against 5 of 25. Re-running one variant
unchanged places the noise floor at approximately 0.4 cm and one blocked
rollout, so these gaps are real rather than jitter.

The ablation reconciles the two. Removing the `hist` edges at inference, on
exactly the same weights, raises validation loss by a factor of 11, from 0.0778
to 0.8452, which shows that the temporal pathway is genuinely load-bearing.
Removing the demonstration `ctx` edges, by contrast, *improves* every variant,
from 0.0778 to 0.0689. In other words the model had learned to use the history
it was given and learned to ignore the demonstrations, which is precisely the
opposite of in-context learning.

The reason turns out not to be the training budget, and this is the single most
important finding reported here. Demonstration waypoints are encoded
without their pose, so all of them place their six gripper keypoints on the
canonical frame, and consequently every `ctx` edge carries the same endpoints and
the same relative-position attribute. The gripper node features, being an
embedding of the keypoint index plus a projection of the gripper scalar, never
read the point cloud at all. One scalar per waypoint, the binary gripper state,
is therefore the entire content that a demonstration delivers to the network.
The measured attention is exactly what that predicts: over the 120 `ctx` edges
arriving at a current keypoint the weights take exactly two values, 0 and 1/60,
with the boundary at the grasp. Furthermore, the contrast with `hist` is itself
the diagnostic, since history frames *are* encoded with their relative pose, and
that single difference separates the relation that works from the one that does
not. The four checks behind these statements are in
`tests/test_context_capacity.py`, written so that threading the pose through
makes those tests fail rather than leaving a stale claim in place.

This is a defect in the implementation presented here rather than a property
of Instant Policy, and repairing it would require retraining all four
variants. That last point is measured and not merely assumed:
`scripts/probe_demo_pose.py` threads the pose through at inference time and
shows that the channel does open, the spread across a demonstration's
waypoints going from exactly 0 to 0.41 m, while validation loss nevertheless
gets worse, by 11.8% relative to the demonstration's own first pose and by
10.6% relative to the query's current pose, over 60 batches. Both reference
frames agree, so the conclusion does not rest on that choice.

Finally, one earlier claim from this analysis is withdrawn rather than repeated,
because it bears on how the other numbers should be read. At 16 validation
batches the ablation produced a clean split, with the `H=1` variants appearing to
predict motion better without demonstrations and the `H=4` variants worse, and
at 160 batches every sign reversed. That intermediate result was sampling noise.
The ablation differences quoted above are one to two orders of magnitude larger
than that variation, and the attention statistics are direct measurements rather
than differences of noisy means.

## Layout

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
    tests/             50 tests: shapes, invariants, datagen, cache roundtrip,
                       context capacity

## Running it

Evaluation needs CoppeliaSim, which only runs in the container, so the image has
to be built once; the build context is the `docker/` directory:

```sh
docker build --platform linux/amd64 -t instant-policy-sim:latest docker/
./docker/run.sh python3 docker/smoke_test.py       # verifies the whole stack
./docker/run.sh python3 -m pytest tests -q         # 50 tests
```

`docker/run.sh` mounts the repository at `/workspace` and runs any command
inside the image. On Apple Silicon this is `linux/amd64` under emulation, which
is correct but slow, at approximately 0.43 s per environment step.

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

Training ran on a single A100 40 GB and took approximately 38 GPU-hours for all
four variants, while evaluation takes approximately 45 min per variant for 4
tasks × 25 rollouts.

### Why evaluation is paired, and what it costs to get wrong

RLBench's demonstration planner samples from an RNG that `numpy`'s global seed
does not reach. Collecting twice from the same seed produced demonstrations of
103 and then 64 frames, with final gripper poses 1.2 m apart. Had demonstrations
been collected per variant, each variant would have been scored on what is
effectively a different task, and no difference between them would have meant
anything at all. Therefore demonstrations are collected once, cached as
processed contexts in `runs/demos`, and every variant reads the same bytes;
each result additionally records the SHA-256 of the file that produced it.

The camera set is likewise not a tuning knob. `eval/obs_config.py` renders point
cloud and mask on exactly the three cameras the authors fuse, namely front,
left_shoulder and right_shoulder. Changing it changes what the policy sees and
invalidates any comparison against the released weights.

## Not in the repository

Generated and large artifacts are gitignored, specifically `data/` at 76 MB per
dataset variant, `runs/` holding evaluation summaries, consoles and the
demonstration cache, `checkpoints/` holding the trained weights, and `wandb/`.
All of them are reproducible from the commands above. The provenance that cannot
be regenerated is versioned instead, for which see
[checkpoints/reference/README.md](checkpoints/reference/README.md).

As noted above, the authors ship no training code: their repository contains
only deployment scripts and a compiled `instant_policy.so`. The model here is
therefore reimplemented from the paper's appendices, with their `.pyi` stub
fixing the signatures and their released weights serving as a reference policy.

> **Loading the authors' released `model.pt` unpickles it, which executes code.**
> This is unavoidable when evaluating someone's published checkpoint, but it
> should be run inside the container and never on the host. Expected sha256
> `119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5`.

## Environments

There are two pinned environments, both on the **same** `torch==2.4.0`, because
checkpoints cross between them: training on CentOS 7 under Python 3.10 with CUDA
12.1, and evaluation in the container on Ubuntu 20.04 under Python 3.8, which is
what PyRep and CoppeliaSim 4.1 require and which in turn caps torch at 2.4.x.
The checkpoints produced here are plain `state_dict` plus config, so they
load with `weights_only=True` and cross that boundary safely. Details are in
[configs/README.md](configs/README.md).
