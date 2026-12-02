# Instant Policy — Reproduction + Two Extensions

**Status as of 2026-12-01.** Supersedes `Instant Policy Research Roadmap.pdf`
(the original 4-week Gemini plan) and the 1-week plan agreed in chat.

Reproduce *Instant Policy: In-Context Imitation Learning via Graph Diffusion*
(Vosylius & Johns, ICLR 2025, arXiv 2411.12633v2) in PyTorch Geometric, then add
two extensions addressing limitations the authors state, and compare against the
baseline across a suite of simulated manipulation tasks. All experiments in
simulation.

- **Extension A — History subgraph (sliding-window attention).** Replaces the
  single current local graph with a short horizon of past local graphs connected
  sequentially, to lift the Markovian bottleneck.
- **Extension B — Collision-aware pseudo-demonstrations.** Upgrades the data
  generator to produce physics- and collision-aware pseudo-demonstrations instead
  of straight geometric interpolations.

---

## 1. The evaluation blocker is resolved

The original plan's main schedule risk was that **RLBench success rates need
CoppeliaSim running somewhere, and neither machine could do it.** Day 1 carried a
fallback to offline-only metrics if no platform worked by day 4.

**That fallback is no longer needed.** Closed-loop evaluation runs on the Mac in
Docker, verified end to end. The planned comparison (4 tasks × 50 rollouts) is
affordable, so the report will contain real success rates, not a hole where the
closed-loop comparison should be.

### Platform decisions (settled, do not revisit)

| | Role | Why |
|---|---|---|
| **Mac (Apple Silicon) + Docker** | Data generation, evaluation, analysis, write-up | Only working CoppeliaSim host. `linux/amd64` under emulation |
| **CEDIA HPC** | GPU training only (3x DGX A100, 8x A100 40 GB each) | CentOS 7, glibc 2.17, no container runtime available to this account → **cannot run CoppeliaSim**. Verified, not assumed |
| Native macOS CoppeliaSim | Abandoned | Version mismatch, see §3 |

### CEDIA HPC facts (hpc.cedia.edu.ec/en/infraestructura, checked 2026-12-02)

| queue | max wall time |
|---|---|
| cpu-dev | 5 days |
| cpu | 2 days |
| cpu-max | 1 day |
| **gpu-dev** | **4 days** <- use this |
| gpu | 2 days |
| gpu-max / multinodo / interactive | 1 day |

- **Jobs can run far longer than 24 h**: `gpu-dev` allows 4 days, which is what
  `scripts/train_all.slurm` now requests. Beyond that, CEDIA ask you to contact
  the NOC *before* launching (noc@cedia.org.ec).
- Hardware: 3x NVIDIA DGX A100, 8x A100 40 GB each (24 GPUs), ~768 cores and
  ~3 TB RAM per node, 40/100 GbE.
- Software: modules; GCC <=12, **CUDA <=12.8** (so the `cu121` pin in
  `configs/` is fine), OpenMPI, PyTorch available.
- Storage: `$HOME` backed up; `/work/$USER` 1 TB, persistent but not backed up;
  `$SCRATCH` node-local and **deleted when the job ends**. Recommended flow:
  `/work -> $SCRATCH -> processing -> /work`.
- **No container runtime is listed** - no Singularity, Apptainer or Docker.
  This confirms CoppeliaSim cannot run there and evaluation stays on the Mac.
- SLURM guide: https://www.hpc.cedia.edu.ec/man/guias/slurm/

### Measured throughput (`docker/bench_sim.py`)

| | value |
|---|---|
| CoppeliaSim launch | 1.3 s |
| task reset | ~1.2 s |
| **env step** | **0.359 s -> 2.8 steps/s** |
| **4 tasks x 50 rollouts @ 100 steps** | **~2.1 h** |
| 4 tasks x 50 rollouts @ 200 steps | ~4.1 h |

**Correction (2026-12-01).** An earlier measurement of 0.200 s/step (5.0
steps/s, ~1.17 h) was taken with the wrong cameras - front + wrist. Reading
`sim_utils.get_point_cloud` showed the authors fuse **front + left_shoulder +
right_shoulder** and never use the wrist camera, so the policy must see three
cameras, not two. The numbers above are the corrected, honest figures for the
configuration evaluation actually runs. Rendering still dominates: `set_all(True)`
costs 0.482 s/step, so restricting to point cloud + mask on three cameras still
saves ~25%.

The suite remains affordable at ~2 h single-process, and rollouts parallelise,
so all four model variants stay within budget.

**The camera set is not a tuning knob.** `eval/obs_config.py` renders point
cloud + mask on exactly the three cameras the authors fuse. Changing it changes
what the policy sees, which would invalidate any comparison against the released
weights. RGB is added only for `--record`.

---

## 2. Done

### Environment (complete, verified)

- **`docker/` image: CoppeliaSim 4.1 + PyRep + RLBench on Ubuntu 20.04/amd64.**
  Smoke test passes: launches RLBench headless, resets `LampOn`, returns
  populated `front_point_cloud (128,128,3)`, `front_mask (128,128)`,
  `wrist_point_cloud`, `gripper_pose (7,)`.
- Docker Desktop updated 4.68.0 → 4.101.0 (daemon 29.10.1).
- `docker/smoke_test.py` — pipeline check with per-stage timing.
- `docker/bench_sim.py` — throughput benchmark. **Re-run on any new host to
  re-plan with its own numbers.**
- `docker/run.sh`, `docker/entrypoint.sh` — project mounted at `/workspace`.

### Four real defects found and fixed

1. **`xvfb-run` deadlocks under qemu emulation.** It starts Xvfb, then blocks in
   `wait` for the server to raise `SIGUSR1`; that handshake never completes under
   emulation, so the command never runs. Presented as a silent 4-hour hang with
   no output and 0% CPU — nothing to do with CoppeliaSim or emulation speed.
   *Fix:* the entrypoint starts Xvfb itself and polls for `/tmp/.X11-unix/X$N`.
2. **Missing `libglib2.0-0`.** `libcoppeliaSim.so`, the `coppeliaSim` binary and
   PyRep's `_sim_cffi` all link `libglib-2.0`/`libgthread-2.0`; without it
   `import pyrep` fails outright.
3. **`QT_QPA_PLATFORM=offscreen` suppresses vision-sensor rendering.** Would have
   produced empty point clouds *with no error*. The entrypoint unsets it now that
   a real Xvfb display exists. The nastiest of the four: it fails silently.
4. **Apt could not reach `archive.ubuntu.com`** (port 80 filtered on this
   network) → `ARG APT_MIRROR`, overridable at build time.

### Reconnaissance

- **Repo cloned** (`instant_policy/`, commit `7228173`). **It ships no training
  code** — only `deploy.py`, `deploy_sim.py`, `sim_utils.py`, `utils.py` and a
  compiled `instant_policy.so` with an `instant_policy.pyi` stub. The model
  therefore has to be reimplemented from the paper's appendices; the `.pyi` gives
  the signatures and the released weights give a reference policy to evaluate
  against.
- Paper text extracted; architecture and hyperparameters pulled from the
  appendices (see §4).
- HPC surveyed: CentOS 7, glibc 2.17, no usable container runtime.

### Native macOS attempt — closed out

Pushed as far as it goes, and worth recording because two of the findings are
real bugs rather than configuration mistakes:

- Built a correct `COPPELIASIM_ROOT` for macOS (merged symlink tree over
  `Contents/MacOS` + `Contents/Resources`).
- **CoppeliaSim's macOS `libcoppeliaSim.dylib` has a wrong install name** — its
  own `LC_ID_DYLIB` points at `QtCore.framework`, causing
  `Symbol not found: __simAddForceSensorCumulativeForcesAndTorques`. Fixed with
  `install_name_tool -id` + re-signing.
- **PyRep's symlink guard uses `os.path.exists`**, which follows links, so its
  `libcoppeliaSim.so` check always fails on macOS and breaks `pip install`.
- **Solved the Cocoa main-thread crash** (`API misuse: setting the main menu on a
  non-main thread`) by inverting PyRep's threading so the UI loop owns the main
  thread — PyRep then launches, steps and shuts down CoppeliaSim natively on
  macOS, contrary to its documented Linux-only support.
- **Dead end regardless:** the installed CoppeliaSim is 4.10, PyRep requires 4.1.
  RLBench's `task_design.ttt` loads with **0 objects** under 4.10, so the Panda
  handle does not exist. Not fixable by configuration → Docker.

⚠️ The main-thread fix (`coppelia_mainthread.py`) currently exists **only in the
session scratchpad, which gets cleared.** Decide whether to preserve it in the
repo (recommended — it is a genuine contribution even though Docker supersedes it
for running experiments).

---

## 3. Remaining plan

Environment work is done; **none of the research code is written yet.** That is
the whole remaining risk. Days below are working days from 2026-12-02.

### Day 2 — DONE (2026-12-01/02)
- [x] Repo, pinned environments, torch+PyG in the sim image
- [x] Encoders, graph construction, sigma/phi/psi, SE(3) diffusion (139 M params)
- [x] `radius` row/col fixed at source and verified empirically
- [x] Shape + invariant tests (10 passing) and single-trajectory overfit

Overfit result: loss 1.0996 -> 0.00037 (fixed noise level) and 1.0994 -> 0.00155
(uniform noise levels), flow term down 99.5-99.8%. The model learns.

**Bug the overfit test caught:** the T action nodes were indistinguishable -
identical canonical keypoints, identical keypoint embedding, identical
relative-position edges - so the network emitted T copies of one action and a
per-step gripper command was unrepresentable. The gripper loss would not fall
below ~0.6. Fixed with a per-step embedding (`action_step_embed`); gripper loss
then reached 1e-4. A regression test asserts the predicted actions differ.

### Day 2 (original plan) — Repo, environment, model skeleton
- Git repo (`git init`; project is not yet under version control), cluster as a
  second remote. Pinned `torch` + `torch_geometric` env for the Mac, plus a
  cluster environment file.
- Read `instant_policy.pyi`; write PyG module signatures to match.
- Encoder + the three heterogeneous graph transformers (σ, ϕ, ψ).
  **Fix the `radius` row/col ordering bug from the PDF sketch before anything
  else** — it silently reverses message direction.
- Shape tests; overfit a single trajectory to prove the loss can reach ~0.

### Datasets — GENERATED (2026-12-02)

`data/pd/` (gitignored), 4000 pseudo-tasks x 3 trajectories = 12,000 each,
76 MB per variant, 124 s to generate (31 ms/task).

| | PD-Vanilla | PD-Collision |
|---|---|---|
| trajectories with any collision | 1651/12000 (**13.8%**) | 179/12000 (**1.5%**) |
| mean colliding waypoints | 3.2% | 0.2% |
| detours inserted | 0 | 2404 |

**Extension B removes 89.2% of colliding trajectories at scale.**

Split: 3600 train / 400 val tasks, disjoint by scene. 4000 was chosen over the
40-task dev set because 36 training scenes seen ~2,200 times would have had all
four variants memorising identically, making the comparison noise.

### Day 3 — Extensions: DONE (2026-12-02)

**Extension A (history subgraph).** Past local graphs enter through their own
relation `('gripper','hist','gripper')`, separate from demonstration context, so
the two kinds of attention are learned with different weights. Past nodes are
re-expressed in the current EE frame via `inv(T_w_e_now) @ T_w_e_past`. Temporal
edges chain `t -> t+1` *and* shortcut each past step to the present, because with
2 layers a pure chain never delivers the oldest step. A window is just a longer
`live["obs"]` list, so the format stays compatible with the released model;
`history_len=1` is the exact baseline.

**Extension B (collision-aware pseudo-demonstrations).** Measured, over 200
scenes per setting:

| objects/scene | PD-Vanilla colliding | PD-Collision colliding | removed |
|---|---|---|---|
| 3 | 6.0% | 1.5% | 75.0% |
| 5 | 6.5% | 0.0% | 100.0% |
| **8 (default)** | **15.0%** | **1.0%** | **93.3%** |
| 12 | 18.5% | 1.0% | 94.6% |

Collisions rise with clutter while the collision-aware generator stays near
zero. At 300 scenes with 8 objects: 15.7% -> 1.0%, **93.6% removed**, 84 detours.

Both variants share scene, endpoints, waypoint count and array shapes, differing
only in collision repair - so any downstream difference is attributable to the
extension and not to a different data distribution.

### Day 3 (original plan) — Extensions and data
- **Extension A:** history subgraph + temporal edges; verify the horizon actually
  carries gradient (ablate by zeroing history edges and confirm the loss changes).
- **Extension B:** collision-aware generator (trimesh collision checks,
  deterministic detour). Report collision rate before/after on a sample.
- Generate both datasets, `PD-Vanilla` and `PD-Collision`. Mac for a small test
  set; bulk generation on cluster CPU nodes.

### Day 4 — Training: SCRIPT READY (2026-12-02)

`train.py` + `scripts/train_all.slurm` (4-task array, one GPU each). Verified by
actually training: loss 1.45 -> 0.52 in 60 steps on a dev set, and a checkpoint
round-trips - saved on one run, reloaded with `load_from_checkpoint`, and used
to predict actions.

The study is a clean 2x2, enforced by a test:

| variant | history_len | dataset |
|---|---|---|
| baseline | 1 | PD-Vanilla (reproduces the paper) |
| history | 4 | PD-Vanilla (Extension A alone) |
| collision | 1 | PD-Collision (Extension B alone) |
| full | 4 | PD-Collision (both) |

`train.py` warns loudly if a variant is paired with the wrong dataset, which
would silently confound the two extensions.

**All four must use the same `--steps`.** Otherwise the comparison measures
training budget, not architecture.

Checkpoints are plain `state_dict` + config, so they load with
`weights_only=True` (which cannot execute code) and cross the Python 3.10
cluster -> 3.8 container boundary. The unsafe path is a warned fallback, used
only for the authors' pickled `model.pt`.

### Day 4 (original plan) — Training (cluster)
- Benchmark steps/s on one GPU node, then **fix one step budget for all variants**
  so the comparison is fair.
- Launch Baseline, History-only, Collision-only, Full. The paper used 2.5M steps
  (~5 days on a 3080-Ti) — far beyond this budget, so the fixed budget is a
  stated, honest deviation, and the released weights anchor what full training
  achieves.
- Watch losses descend before committing the full run.

### Day 5 — Evaluation (Mac, Docker)
- **6 tasks x 50 paired rollouts** per checkpoint. Two groups on purpose:
  - *Markovian* (lamp_on, open_microwave, press_switch, push_button):
    single-stage, the current frame largely determines the action.
  - *History-dependent* (put_rubbish_in_bin, phone_on_base): multi-stage
    pick-and-place where the right action depends on what already happened and
    the object is often occluded by the gripper. **Extension A can only help
    where a single frame is ambiguous**, so evaluating on Markovian tasks alone
    would understate it rather than test it.
  All six appear in the paper's Table 1, so results sit beside its "PD only"
  column (lamp_on 0.42, open_microwave 0.23, push_button 0.60, flip switch 0.40,
  put_rubbish_in_bin 0.97, phone_on_base 0.98 - reference only: those are
  2.5M steps against this project's 50k, about 2%).
- Rollouts are **paired**: rollout i seeds the environment as well as the
  policy, so every variant faces identical episodes. At this sample size a
  paired test is what makes a few-point difference detectable.
- Per-rollout **arm-collision counts** alongside success rate, since Extension
  B's claim is about behaviour, not just dataset statistics.
- Evaluate the released weights too, as a reference point.
- Offline metrics as a *supplement* now, not a fallback: held-out
  pseudo-demonstration validation loss (cf. paper Fig. 6), collision and stall
  statistics.

### Day 6 — Analysis
- Success rates with Wilson confidence intervals (50 rollouts is small; intervals
  are not optional).
- Training curves; attention weights on history edges (does Extension A attend to
  the past, or ignore it?).
- Sanity-check against the paper's reported numbers.

### Day 7 — Write-up, with buffer
- Report + presentation. Keep the last half-day as buffer.

---

## 4. Reference — architecture to reproduce

From the appendices, for implementation:

- **Graphs:** local `G_l(P^t, T_WE, s_g)`, context `G_c`, action `G_a`;
  three sequential heterogeneous graph transformers (2 layers each, hidden 1024,
  16 heads × 64 dim).
- **Nodes:** M=16 scene nodes (PointNet++ set abstraction, frozen
  occupancy-network encoder, 512-dim), 6 gripper keypoint nodes.
- **Shapes:** N=2 demos, L=10 waypoints, T=8 predicted actions, 2048-point clouds
  in the end-effector frame.
- **Diffusion:** flow prediction, decoupled translation/rotation `[∇p_t, ∇p_r]`,
  DDIM denoising, SVD alignment (Arun et al.), per-node ε ∈ ℝ⁷.
- **Edges:** NeRF-style sinusoidal encodings, D=10 frequencies.
- **Training (paper):** AdamW, lr 1e-5, 2.5M steps, float16, `torch.compile`,
  ~700K unique trajectories.
- **PyG building blocks:** `TransformerConv` (Shi et al. 2020), `HeteroConv`,
  `PointNetConv`, `fps`, `radius`.

---

## 5. Risks

| Risk | Status | Mitigation |
|---|---|---|
| ~~No evaluation platform~~ | **Resolved** | Mac + Docker, verified and benchmarked |
| **Research code unstarted** | **Now the top risk** | Days 2–3 are the critical path; cut to Baseline vs Full if they slip |
| Training budget ≪ paper's 2.5M steps | Open | One fixed budget for all variants; state the deviation; released weights as reference |
| Extensions may not help at a small step budget | Open | A negative result is reportable **if** the comparison is fair and intervals are shown. Attention on the `hist` relation and inference-time edge ablation give evidence the mechanism is used even if success rate does not move |
| Statistical power | Open | 6 tasks x 50 paired rollouts = 300 pairs, which resolves roughly 8-10 percentage points. Raise `--rollouts` if a difference looks real but not significant |
| 50 rollouts → wide intervals | Open | Wilson intervals; evaluation is cheap enough to raise the count if a result is marginal |
| Mac ≠ cluster numbers | Open | Report all training results from the cluster only |
| CEDIA container runtime | **Downgraded to nice-to-have** | Would allow parallel evaluation on the cluster; no longer blocking |

## 6. Released weights (reference policy)

Downloaded and verified, ready for the Day 5 comparison:

- **Path:** `../instant_policy/checkpoints/model.pt` — where `deploy_sim.py:20`
  looks. Visible in the container as `/reference/checkpoints/model.pt`.
- **Size:** 471,777,552 bytes (472 MB), upstream mtime 2024-11-19.
- **sha256:** `119fa871091c7082b98d8a795dd80eca38295c4b7ab454e1f88549194bd4a4a5`
- **Structure:** zip-format torch archive, 341 entries (`archive/data.pkl` + 337
  tensor blobs).

Recorded here because the file is far too large to version-control, so the
checksum is the only provenance the report can cite.

⚠️ `GraphDiffusion.load_from_checkpoint` unpickles this file, which **executes
code on load**. Unavoidable when evaluating someone's released policy and normal
for published checkpoints, but it means the reference evaluation runs upstream
code: **run it inside the container, not on the host.** Worth a line in the
report's reproducibility section.

## 7. Open items

- [ ] Preserve `coppelia_mainthread.py` from the scratchpad into `scripts/`
- [x] ~~`git init`~~ — done, repo is `gdl_instant_policy/` (main)
- [x] ~~Download the released weights~~ — done, see §6
- [ ] Ask CEDIA about Apptainer / Docker access (optional now)
- [x] ~~Fold the minimal `ObservationConfig` into the evaluation harness~~ - done,
      `eval/obs_config.py`; `--record` added for video (off by default)
