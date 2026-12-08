"""The graph-diffusion policy, wired into the RLBench evaluation harness.

This is the bridge between the trained model (`src/ip_graph/`) and the
simulator. Everything here is representation plumbing, and every choice below
is pinned to how the model was *trained* - a mismatch in frame, units, point
count or gripper encoding produces a policy that runs, scores ~0% and gives no
hint why. The conventions, with the training code that fixes each one:

======================  =========================================  ===============================
quantity                convention                                 fixed by
======================  =========================================  ===============================
point cloud             world -> **EE frame**, ``inv(T_w_e) @ p``   ``data.py:_local_obs``
point count             2048, random subsample                      ``types.NUM_POINTS``
cameras                 front + left_shoulder + right_shoulder      ``obs_config.POLICY_CAMERAS``
object mask             ``mask > 60``                               ``obs_config.MASK_OBJECT_THRESHOLD``
graph gripper feature   **0.0 closed / 1.0 open**                   ``data.py:live["grips"]``
predicted gripper       **-1 close / +1 open**                      ``model.predict_actions``
action                  relative ``inv(T_plan) @ T_target``         ``data.py:sample``
======================  =========================================  ===============================

The two gripper encodings are genuinely different and both are correct: the
*input* feature is the 0/1 flag RLBench reports, while the *output* is a sign.
RLBench's `Discrete` gripper action then wants 0/1 again, so the output is
mapped back.

Demonstrations are collected **once per task and reused for every rollout**.
That is both cheaper and closer to the paper's protocol: the context is held
fixed while the scene is re-randomised, which is precisely the generalisation
being measured. Re-drawing demos per rollout would confound "did the policy
generalise" with "were these demos easy".
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval.policies import Policy  # noqa: E402

# Constants come from ip_graph.types, which is pure typing + literals: the one
# source of truth shared with the training pipeline, and importable without
# RLBench or torch, so the conversions below stay unit-testable anywhere.
from ip_graph.types import (  # noqa: E402
    CAMERAS as POLICY_CAMERAS,
    MASK_OBJECT_THRESHOLD,
    NUM_POINTS,
    NUM_TRAJ_WAYPOINTS as NUM_WAYPOINTS,
)

try:  # torch is absent when only the conversions are under test
    from ip_graph.model import GraphDiffusion
except Exception:  # pragma: no cover
    GraphDiffusion = None  # type: ignore


# --- frame conversions -------------------------------------------------------
# Written out rather than taken from scipy: the container has no scipy, and a
# silent quaternion-order mistake here is exactly the kind of bug that would
# show up only as a low success rate.

def pose_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """RLBench ``gripper_pose`` ``[x,y,z,qx,qy,qz,qw]`` -> ``[4,4]``."""
    p = np.asarray(pose, dtype=np.float64)
    x, y, z, qx, qy, qz, qw = p[:7]
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError(f"degenerate quaternion in gripper_pose: {p[3:7]}")
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    T = np.eye(4)
    T[:3, :3] = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
    T[:3, 3] = (x, y, z)
    return T


def matrix_to_pose(T: np.ndarray) -> np.ndarray:
    """``[4,4]`` -> ``[x,y,z,qx,qy,qz,qw]``, Shepperd's method.

    Branching on the largest diagonal term keeps it stable; the naive
    ``w = sqrt(1+trace)/2`` form loses precision near 180 degrees, which is
    reachable here because the policy may command large rotations.
    """
    R = np.asarray(T, dtype=np.float64)[:3, :3]
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw])
    q /= np.linalg.norm(q)
    return np.concatenate([np.asarray(T)[:3, 3], q])


# --- observation -> point cloud ----------------------------------------------

def fuse_point_cloud(obs, cameras=POLICY_CAMERAS,
                     threshold: int = MASK_OBJECT_THRESHOLD) -> np.ndarray:
    """Masked, fused world-frame point cloud, mirroring sim_utils.get_point_cloud."""
    chunks = []
    for name in cameras:
        pcd = getattr(obs, f"{name}_point_cloud", None)
        mask = getattr(obs, f"{name}_mask", None)
        if pcd is None or mask is None:
            continue
        pts = np.asarray(pcd).reshape(-1, 3)
        m = np.asarray(mask).reshape(-1)
        chunks.append(pts[m > threshold])
    if not chunks:
        raise RuntimeError(
            "no point cloud in the observation: check that make_obs_config() "
            "enabled point_cloud+mask+depth on " + ", ".join(cameras))
    return np.concatenate(chunks, axis=0)


def subsample(pcd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exactly `n` points. Pads by resampling when the mask came back sparse."""
    if len(pcd) == 0:
        return np.zeros((n, 3), dtype=np.float32)
    idx = (rng.choice(len(pcd), n, replace=False) if len(pcd) >= n
           else rng.choice(len(pcd), n, replace=True))
    return pcd[idx].astype(np.float32)


def to_ee_frame(pcd_w: np.ndarray, T_w_e: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(T_w_e)
    return (pcd_w @ inv[:3, :3].T + inv[:3, 3]).astype(np.float32)


def observation_to_local(obs, rng, num_points: int = NUM_POINTS):
    """-> (pcd in EE frame [num_points,3], grip 0/1, T_w_e [4,4])."""
    T_w_e = pose_to_matrix(obs.gripper_pose)
    pcd_w = fuse_point_cloud(obs)
    pcd_ee = subsample(to_ee_frame(pcd_w, T_w_e), num_points, rng)
    return pcd_ee, float(obs.gripper_open), T_w_e


def demo_to_context(demo, rng, waypoints: int = NUM_WAYPOINTS,
                    num_points: int = NUM_POINTS) -> Dict[str, list]:
    """An RLBench demo -> the model's context format, subsampled to L waypoints.

    `np.linspace` over the whole demo keeps the first and last frames, so the
    context always contains the approach and the completed state; those two
    carry most of the task's intent.
    """
    steps = list(demo)
    idx = np.unique(np.linspace(0, len(steps) - 1, waypoints).round().astype(int))
    out: Dict[str, list] = {"obs": [], "T_w_es": [], "grips": []}
    for i in idx:
        pcd_ee, grip, T_w_e = observation_to_local(steps[i], rng, num_points)
        out["obs"].append(pcd_ee)
        out["T_w_es"].append(T_w_e.astype(np.float32))
        out["grips"].append(grip)
    return out


def save_contexts(path, contexts: Sequence[dict]) -> None:
    """Persist processed demo contexts so later runs reuse the *same* demos.

    Not an optimisation. RLBench plans demonstrations with a sampling-based
    planner whose RNG `np.random.seed` does not reach, so collecting from one
    fixed seed twice yields different trajectories - measured on lamp_on, one
    demo came back as 74 frames then 74 again but with a different path, the
    other as 103 frames then 64, final gripper pose differing by 1.2 m. Since
    the whole comparison is paired, every variant has to be handed a
    byte-identical context; the only way to guarantee that is to collect once
    and store the result.

    The *processed* context is stored, not the raw demo, so the waypoint
    subsample and the point-cloud subsample are frozen too.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {"n_demos": np.asarray(len(contexts))}
    for i, c in enumerate(contexts):
        flat[f"obs_{i}"] = np.asarray(c["obs"], dtype=np.float32)
        flat[f"T_{i}"] = np.asarray(c["T_w_es"], dtype=np.float32)
        flat[f"grips_{i}"] = np.asarray(c["grips"], dtype=np.float32)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **flat)
    tmp.replace(path)          # atomic: a truncated cache would be worse than none


def load_contexts(path) -> List[dict]:
    """Inverse of `save_contexts`, returning the model's context format."""
    with np.load(str(path)) as z:
        n = int(z["n_demos"])
        return [{"obs": [a for a in z[f"obs_{i}"]],
                 "T_w_es": [a for a in z[f"T_{i}"]],
                 "grips": [float(g) for g in z[f"grips_{i}"]]}
                for i in range(n)]


# --- the policy ---------------------------------------------------------------

class GraphDiffusionPolicy(Policy):
    """In-context graph-diffusion policy on ``EndEffectorPoseViaIK``.

    One `predict_actions` call yields T=8 relative transforms. They are applied
    to the EE pose *at plan time* (`T_plan`), not to the live pose, because that
    is how they were defined in training (``inv(T_now) @ T_future``);
    recomputing against the live pose each step would compose the same relative
    motion repeatedly and drift away.
    """

    name = "graph_diffusion"

    def __init__(self, checkpoint: str, action_shape: int = 8, seed: int = 0,
                 device: str = "cpu", exec_horizon: int = 8,
                 num_demos: int = 2, num_diffusion_steps: Optional[int] = None,
                 warm_start: bool = False):
        if GraphDiffusion is None:
            raise RuntimeError("src/ip_graph is not importable; cannot build the policy")
        self.model = GraphDiffusion.load_from_checkpoint(checkpoint, device=device)
        self.model.eval()
        self.model.set_num_demos(num_demos)
        if num_diffusion_steps is not None:
            self.model.set_num_diffusion_steps(num_diffusion_steps)
        self.history_len = int(getattr(self.model, "history_len", 1))
        self.exec_horizon = max(1, int(exec_horizon))
        self.warm_start = bool(warm_start)
        self.action_shape = action_shape
        self._rng = np.random.default_rng(seed)
        self._demos: List[dict] = []
        self._window: List[tuple] = []   # (pcd_ee, grip, T_w_e), newest last
        self._plan: List[np.ndarray] = []

    # The harness hands demos over once per episode.
    def set_demos(self, demos: List[dict]) -> None:
        self._demos = demos

    def reseed(self, seed: int) -> None:
        """Restart the RNGs so rollout i is identical across variants.

        Without this the point-cloud subsample stream runs *continuously*
        across rollouts, so what rollout i draws depends on how many steps the
        rollouts before it took - and that differs between variants, which
        silently breaks the pairing the comparison relies on. torch is seeded
        as well: the DDIM denoiser is deterministic as written (action nodes
        start at the canonical keypoints, no noise is drawn), but a stochastic
        sampler added later would otherwise escape the seed entirely.
        """
        self._rng = np.random.default_rng(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except Exception:      # torch absent in the conversion-only tests
            pass

    def reset(self, demos: Optional[Sequence] = None) -> None:
        if demos:
            self._demos = list(demos)
        self._window.clear()
        self._plan.clear()

    def _live(self) -> dict:
        w = self._window[-self.history_len:]
        return {"obs": [a for a, _, _ in w],
                "grips": [g for _, g, _ in w],
                "T_w_es": [t for _, _, t in w]}

    def act(self, obs) -> np.ndarray:
        pcd_ee, grip, T_w_e = observation_to_local(obs, self._rng)
        if self.warm_start and not self._window and self.history_len > 1:
            # Fill the window with the first observation instead of letting it
            # fill up over the first history_len-1 steps.
            #
            # Without this a history_len=4 policy runs with a 1-frame window on
            # step 0, 2 frames on step 1 and so on, so it behaves as the
            # baseline for the opening steps and then changes regime - and the
            # opening steps are where the trajectory is committed. If training
            # always presented a full window, those steps are out of
            # distribution. Repeating frame 0 is not a free lunch (duplicated
            # frames carry no motion), but a stationary history is literally
            # true before the arm has moved.
            self._window.extend([(pcd_ee, grip, T_w_e)] * (self.history_len - 1))
        self._window.append((pcd_ee, grip, T_w_e))
        if len(self._window) > max(self.history_len, 1):
            self._window.pop(0)

        if not self._plan:
            if not self._demos:
                raise RuntimeError(
                    "GraphDiffusionPolicy has no demonstrations. It is an "
                    "in-context policy: run_eval must call set_demos().")
            actions, grips = self.model.predict_actions(
                {"demos": self._demos, "live": self._live()})
            # Hold T_plan: the predictions are relative to this pose.
            for j in range(min(self.exec_horizon, len(actions))):
                T_target = T_w_e @ actions[j]
                open_cmd = 1.0 if float(np.asarray(grips[j]).reshape(-1)[0]) > 0 else 0.0
                self._plan.append(np.concatenate([matrix_to_pose(T_target),
                                                  [open_cmd]]).astype(np.float64))
        return self._plan.pop(0)
