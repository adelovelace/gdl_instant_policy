"""Dataset: pseudo-demonstration tasks -> model inputs.

Each stored task is one scene plus several trajectories that share a goal. A
training sample takes some of those trajectories as the in-context
demonstrations, holds one out as the query, picks a timestep along it as "now",
and uses the following poses as the ground-truth actions.

Point clouds are expressed in the end-effector frame of whichever pose they
accompany - the same convention the released model uses - so the model never
sees an absolute position.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def subsample(pcd: np.ndarray, num_points: int,
              rng: np.random.Generator) -> np.ndarray:
    if len(pcd) == num_points:
        return pcd
    replace = len(pcd) < num_points
    idx = rng.choice(len(pcd), num_points, replace=replace)
    return pcd[idx]


class PseudoDemoDataset:
    """Tasks from a .npz written by `datagen.generate`.

    Args:
        path: the .npz file.
        num_demos: in-context demonstrations per sample (paper: 2).
        num_waypoints: waypoints each demonstration is compressed to (L=10).
        pred_horizon: ground-truth actions returned per sample (T=8).
        history_len: observations placed in `live` (1 = Markovian baseline;
            >1 supplies the window Extension A consumes).
        num_points: points per cloud.
    """

    def __init__(
        self,
        path: str,
        num_demos: int = 2,
        num_waypoints: int = 10,
        pred_horizon: int = 8,
        history_len: int = 1,
        num_points: int = 2048,
        seed: int = 0,
    ) -> None:
        data = np.load(path)
        self.pcds = data["pcds"]        # [num_tasks, N, 3]
        self.poses = data["T_w_es"]     # [num_tasks, trajs, L, 4, 4]
        self.grips = data["grips"]      # [num_tasks, trajs, L]
        self.num_tasks, self.trajs_per_task = self.poses.shape[:2]
        if self.trajs_per_task <= num_demos:
            raise ValueError(
                f"{path} has {self.trajs_per_task} trajectories per task but "
                f"num_demos={num_demos} needs at least {num_demos + 1}: one "
                "trajectory must be held out as the query.")
        self.num_demos = num_demos
        self.num_waypoints = num_waypoints
        self.pred_horizon = pred_horizon
        self.history_len = history_len
        self.num_points = num_points
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_tasks

    def _local_obs(self, pcd_w: np.ndarray, T_w_e: np.ndarray) -> np.ndarray:
        """World cloud seen from a pose."""
        return transform_points(np.linalg.inv(T_w_e), pcd_w).astype(np.float32)

    def _cond_demo(self, pcd_w, poses, grips) -> Dict[str, list]:
        """One demonstration compressed to `num_waypoints` conditioning frames."""
        idx = np.linspace(0, len(poses) - 1, self.num_waypoints).round().astype(int)
        return {
            "obs": [subsample(self._local_obs(pcd_w, poses[i]), self.num_points, self.rng)
                    for i in idx],
            "T_w_es": [poses[i].astype(np.float32) for i in idx],
            "grips": [float(grips[i]) for i in idx],
        }

    def sample(self, task: Optional[int] = None) -> Tuple[dict, np.ndarray, np.ndarray]:
        """One training sample.

        Returns:
            full_sample: {'demos': [...], 'live': {...}} as the model expects.
            gt_actions: [pred_horizon, 4, 4] relative EE transforms, i.e.
                ``inv(T_now) @ T_future`` - relative, because that is what the
                model predicts and what the controller applies.
            gt_grips: [pred_horizon] in {-1, +1}.
        """
        t = self.rng.integers(0, self.num_tasks) if task is None else task
        pcd_w = self.pcds[t]
        order = self.rng.permutation(self.trajs_per_task)
        demo_ids, query_id = order[: self.num_demos], order[self.num_demos]

        demos = [self._cond_demo(pcd_w, self.poses[t, d], self.grips[t, d])
                 for d in demo_ids]

        q_poses, q_grips = self.poses[t, query_id], self.grips[t, query_id]
        L = len(q_poses)
        # Leave room for a full horizon of future poses.
        now = int(self.rng.integers(0, max(1, L - 1)))

        start = max(0, now - self.history_len + 1)
        window = list(range(start, now + 1))
        live = {
            "obs": [subsample(self._local_obs(pcd_w, q_poses[i]), self.num_points, self.rng)
                    for i in window],
            "T_w_es": [q_poses[i].astype(np.float32) for i in window],
            "grips": [float(q_grips[i]) for i in window],
        }

        T_now = q_poses[now]
        inv_now = np.linalg.inv(T_now)
        actions, grips_out = [], []
        for k in range(1, self.pred_horizon + 1):
            j = min(now + k, L - 1)  # clamp at the goal: the demo ends there
            actions.append((inv_now @ q_poses[j]).astype(np.float32))
            grips_out.append(1.0 if q_grips[j] > 0.5 else -1.0)
        return (
            {"demos": demos, "live": live},
            np.stack(actions),
            np.array(grips_out, dtype=np.float32),
        )


def load_splits(path: str, val_fraction: float = 0.1, **kwargs):
    """Train/val datasets over disjoint tasks.

    Splitting by *task* rather than by sample matters: two samples from the
    same task share a scene and a goal, so a per-sample split would leak the
    validation scenes into training and flatter the validation loss.
    """
    import copy

    full = PseudoDemoDataset(path, **kwargs)
    n_val = max(1, int(full.num_tasks * val_fraction))
    val = copy.copy(full)
    train = copy.copy(full)
    val.pcds, val.poses, val.grips = full.pcds[:n_val], full.poses[:n_val], full.grips[:n_val]
    train.pcds, train.poses, train.grips = (full.pcds[n_val:], full.poses[n_val:],
                                            full.grips[n_val:])
    val.num_tasks, train.num_tasks = n_val, full.num_tasks - n_val
    val.rng = np.random.default_rng(12345)  # fixed: validation must not drift
    return train, val
