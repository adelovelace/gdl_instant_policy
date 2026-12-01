"""Extension A: history subgraph (sliding-window attention).

The paper's policy is Markovian - it sees one local graph, the current
observation - and the authors name that as a limitation. This extension keeps a
short window of past local graphs and joins them with *temporal* edges, so the
policy can condition on how the scene has been changing rather than only on how
it is now.

Two things make this more than "append more nodes":

1. **Frames.** Each past observation was recorded in *its own* end-effector
   frame. Dropping those point clouds into the current graph unchanged would
   place them wherever the gripper happened to be at the time, which is noise.
   Every past node is re-expressed in the *current* EE frame via
   ``T_rel = inv(T_w_e_now) @ T_w_e_past``. That transform is also what carries
   the information about the robot's own motion.

2. **Edge type.** Temporal edges are a separate relation
   (``('gripper', 'hist', 'gripper')``) from demonstration-context edges, so
   attention over "what the demonstrator did" and over "what I just did" are
   learned with different weights. Reusing one relation for both would force
   the model to disentangle them from features alone.
"""

from collections import deque
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor


class HistoryBuffer:
    """Fixed-length window of past observations, in world-frame terms.

    Stores each observation with the pose it was taken at, so it can be
    re-expressed in whatever the current frame turns out to be.
    """

    def __init__(self, max_len: int = 4) -> None:
        self.max_len = max_len
        self._items: Deque[Tuple[np.ndarray, float, np.ndarray]] = deque(maxlen=max_len)

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def append(self, pcd_ee: np.ndarray, grip: float, T_w_e: np.ndarray) -> None:
        """Record one observation.

        Args:
            pcd_ee: [N, 3] point cloud in the EE frame *at that time*.
            grip: 1.0 open / 0.0 closed.
            T_w_e: [4, 4] the EE pose that frame refers to.
        """
        self._items.append((np.asarray(pcd_ee), float(grip), np.asarray(T_w_e)))

    def relative_to(
        self, T_w_e_now: np.ndarray, device=None, dtype=torch.float32
    ) -> List[Tuple[Tensor, float, Tensor]]:
        """Window re-expressed in the current EE frame, oldest first.

        Returns a list of (points, grip, T_rel) where `points` are already
        transformed and `T_rel` places that step's gripper keypoints.
        """
        inv_now = np.linalg.inv(np.asarray(T_w_e_now))
        out = []
        for pcd_ee, grip, T_w_e in self._items:
            T_rel = inv_now @ T_w_e
            pts = pcd_ee @ T_rel[:3, :3].T + T_rel[:3, 3]
            out.append((
                torch.as_tensor(pts, dtype=dtype, device=device),
                grip,
                torch.as_tensor(T_rel, dtype=dtype, device=device),
            ))
        return out


def from_live_obs(live: dict, device=None, dtype=torch.float32):
    """Split the authors' `live` dict into (current, history).

    Their format uses single-element lists; a window simply makes them longer,
    with the newest entry last. That keeps the extension wire-compatible with
    the released model's input format - the baseline just never fills them.

    Returns:
        (current_pcd, current_grip, history) where history is oldest-first and
        already expressed in the current EE frame.
    """
    obs, grips = live["obs"], live["grips"]
    poses = live.get("T_w_es", [np.eye(4)] * len(obs))
    cur_pcd = torch.as_tensor(np.asarray(obs[-1]), dtype=dtype, device=device)
    cur_grip = float(np.asarray(grips[-1]).reshape(-1)[0])
    if len(obs) == 1:
        return cur_pcd, cur_grip, []

    inv_now = np.linalg.inv(np.asarray(poses[-1]))
    history = []
    for i in range(len(obs) - 1):
        T_rel = inv_now @ np.asarray(poses[i])
        pts = np.asarray(obs[i]) @ T_rel[:3, :3].T + T_rel[:3, 3]
        history.append((
            torch.as_tensor(pts, dtype=dtype, device=device),
            float(np.asarray(grips[i]).reshape(-1)[0]),
            torch.as_tensor(T_rel, dtype=dtype, device=device),
        ))
    return cur_pcd, cur_grip, history


def temporal_edges(
    counts: Sequence[int], device=None, connect_to_current: bool = True
) -> Tensor:
    """Chain edges over a sequence of equally-structured node groups.

    Args:
        counts: nodes per timestep, oldest first, current last.
        connect_to_current: also link every past step directly to the current
            one. The chain alone would make the oldest step's influence pass
            through every intermediate layer; with only 2 layers it would never
            arrive, so the direct edges are what make a window of 4 usable.

    Returns:
        [2, E] src -> dst, indices into the concatenation of all groups.
    """
    offsets, total = [], 0
    for c in counts:
        offsets.append(total)
        total += c
    src_all, dst_all = [], []

    def link(a: int, b: int) -> None:
        s = torch.arange(offsets[a], offsets[a] + counts[a], device=device)
        d = torch.arange(offsets[b], offsets[b] + counts[b], device=device)
        src_all.append(s.repeat_interleave(d.numel()))
        dst_all.append(d.repeat(s.numel()))

    for i in range(len(counts) - 1):
        link(i, i + 1)  # sequential: t -> t+1
    if connect_to_current and len(counts) > 2:
        for i in range(len(counts) - 2):
            link(i, len(counts) - 1)  # shortcut: t -> now

    if not src_all:
        return torch.zeros(2, 0, dtype=torch.long, device=device)
    return torch.stack([torch.cat(src_all), torch.cat(dst_all)], dim=0)
