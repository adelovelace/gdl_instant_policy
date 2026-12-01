"""Policy interface for the evaluation harness.

The real policy is the graph-diffusion model, which is not written yet
(src/ip_graph/). The harness is built against this interface so that the
evaluation loop, the recording and the statistics can be finished and tested
now, and the model drops in later without touching them.

A policy sees an RLBench observation and returns an action for the configured
action mode. In-context policies also need demonstrations; `reset` is where
those get handed over, once per episode.
"""

from typing import Optional, Sequence

import numpy as np


class Policy:
    """Minimal interface the harness depends on."""

    name = "base"

    def reset(self, demos: Optional[Sequence] = None) -> None:
        """Called once per episode. `demos` is the in-context demonstration set."""

    def act(self, obs) -> np.ndarray:
        raise NotImplementedError


class ZeroPolicy(Policy):
    """Does nothing. The floor: any task it "solves" is solved by its own reset
    state, which means the task or the success check is broken."""

    name = "zero"

    def __init__(self, action_shape: int):
        self.action_shape = action_shape

    def act(self, obs) -> np.ndarray:
        return np.zeros(self.action_shape, dtype=np.float64)


class RandomPolicy(Policy):
    """Uniform random actions: a sanity baseline, and enough to exercise the
    harness end to end (stepping, recording, success accounting, failures)."""

    name = "random"

    def __init__(self, action_shape: int, seed: int = 0, scale: float = 0.1):
        self.action_shape = action_shape
        self.scale = scale
        self._rng = np.random.default_rng(seed)

    def act(self, obs) -> np.ndarray:
        a = self._rng.normal(0.0, self.scale, size=self.action_shape)
        # Last element is the gripper in MoveArmThenGripper: keep it open-ish
        # rather than chattering, which otherwise dominates the video.
        a[-1] = 1.0
        return a


def build_policy(name: str, action_shape: int, seed: int = 0) -> Policy:
    if name == "zero":
        return ZeroPolicy(action_shape)
    if name == "random":
        return RandomPolicy(action_shape, seed=seed)
    raise ValueError(
        f"unknown policy {name!r}. "
        "The graph-diffusion policy is not implemented yet; see src/ip_graph/."
    )
