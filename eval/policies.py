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

    def reseed(self, seed: int) -> None:
        """Re-seed per rollout.

        The harness builds a policy **once** per run, not once per rollout: the
        graph-diffusion policy loads a 1.5 GB checkpoint, and rebuilding it 50
        times a task would dominate the runtime. Per-rollout randomness is
        restored here instead.
        """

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

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs) -> np.ndarray:
        a = self._rng.normal(0.0, self.scale, size=self.action_shape)
        # Last element is the gripper in MoveArmThenGripper: keep it open-ish
        # rather than chattering, which otherwise dominates the video.
        a[-1] = 1.0
        return a


def build_policy(name: str, action_shape: int, seed: int = 0, **kwargs) -> Policy:
    """`name` is 'zero', 'random', or a path to a trained checkpoint.

    A checkpoint path selects the graph-diffusion policy. It is imported lazily
    so that --help and the placeholder policies keep working in an environment
    without torch.
    """
    if name == "zero":
        return ZeroPolicy(action_shape)
    if name == "random":
        return RandomPolicy(action_shape, seed=seed)
    if name.endswith(".pt") or name.startswith("gd:"):
        from eval.gd_policy import GraphDiffusionPolicy

        return GraphDiffusionPolicy(name[3:] if name.startswith("gd:") else name,
                                    action_shape=action_shape, seed=seed, **kwargs)
    raise ValueError(
        f"unknown policy {name!r}: expected 'zero', 'random', or a path to a "
        "trained checkpoint (*.pt)."
    )
