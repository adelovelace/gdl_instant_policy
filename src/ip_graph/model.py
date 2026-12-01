"""GraphDiffusion: the policy, as a drop-in replacement for the released model.

The public surface mirrors the authors' compiled class exactly, so that both can
be driven by the same evaluation harness:

    model = GraphDiffusion.load_from_checkpoint(path, device=..., strict=True,
                                                map_location=...)
    model.set_num_demos(2)
    model.set_num_diffusion_steps(4)
    model.eval()
    actions, grips = model.predict_actions(full_sample)

`instant_policy.pyi` declares only __init__/set_num_demos/
set_num_diffusion_steps/predict_actions; `load_from_checkpoint` and `eval` are
used in deploy.py but absent from the stub, so the stub is incomplete and
deploy.py is the authoritative reference.

Internals (paper appendices): three sequential heterogeneous graph transformers
sigma, phi, psi, 2 layers each, hidden 1024, 16 heads x 64 dim, over the local,
context and action graphs.
"""

from typing import Optional

import torch
import torch.nn as nn

from ip_graph.types import (
    NUM_DEMOS,
    NUM_DIFFUSION_STEPS,
    PRED_HORIZON,
    FullSample,
    PredictedActions,
)


class GraphDiffusion(nn.Module):
    """In-context imitation policy over heterogeneous graphs.

    Args:
        device: where parameters live. Matches the authors' signature, which
            takes a device string rather than relying on `.to()`.
        hidden_dim: transformer width (paper: 1024).
        num_heads: attention heads (paper: 16, each 64-dim).
        num_layers: layers per transformer (paper: 2).
        history_len: **Extension A**. 1 reproduces the paper (Markovian, a
            single current local graph); >1 attends over a sliding window of
            past local graphs joined by temporal edges.
    """

    def __init__(
        self,
        device: str = "cpu",
        hidden_dim: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        history_len: int = 1,
    ) -> None:
        super().__init__()
        self.device_str = device
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.history_len = history_len
        self._num_demos = NUM_DEMOS
        self._num_diffusion_steps = NUM_DIFFUSION_STEPS
        raise NotImplementedError("roadmap Day 2: encoders + sigma/phi/psi")

    # --- authors' public API -------------------------------------------------

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = "cpu",
        strict: bool = True,
        map_location: Optional[str] = None,
        **kwargs,
    ) -> "GraphDiffusion":
        """Restore from a checkpoint.

        Ours saves a plain `state_dict` (see configs/README.md); the authors'
        `model.pt` is a pickled object, so loading theirs executes their code.
        """
        raise NotImplementedError

    def set_num_demos(self, num_demos: int) -> None:
        """Number of in-context demonstrations (paper: N=2)."""
        self._num_demos = num_demos

    def set_num_diffusion_steps(self, num_diffusion_steps: int) -> None:
        """DDIM steps at inference (deploy.py uses 4)."""
        self._num_diffusion_steps = num_diffusion_steps

    @torch.no_grad()
    def predict_actions(self, full_sample: FullSample) -> PredictedActions:
        """Denoise a trajectory of end-effector actions.

        Args:
            full_sample: {'demos': [CondDemo] * num_demos, 'live': LiveObs}.
                Live point clouds are in the end-effector frame; poses are in
                the world frame. See ip_graph.types.

        Returns:
            actions: [PRED_HORIZON, 4, 4] **relative** EE transforms. The next
                world pose is `T_w_e @ actions[j]` - returning relative
                transforms is what makes the policy translation-equivariant.
            grips: [PRED_HORIZON, 1] in {-1, +1}; -1 closes, +1 opens.
        """
        raise NotImplementedError

    # --- training ------------------------------------------------------------

    def forward(self, batch) -> torch.Tensor:  # type: ignore[override]
        """Training step: predict per-node flow eps in R^7 and return the loss.

        Translation and rotation are decoupled, [grad p_t, grad p_r]; predicted
        node flows are mapped back to a rigid transform by SVD alignment
        (Arun et al.), which is what keeps the output a valid SE(3) action
        rather than 7 loose numbers.
        """
        raise NotImplementedError
