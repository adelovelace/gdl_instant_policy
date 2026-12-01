"""Diffusion over SE(3) actions, via per-node flow.

The network never regresses a rotation directly. It predicts, for each of the
6 gripper keypoints of each action node, a displacement in R^3 (translation and
rotation components decoupled, [grad p_t, grad p_r] in the paper). The 6
displaced keypoints are then fitted back to the canonical constellation by SVD
(Arun et al. / Kabsch), which *projects* the prediction onto SE(3).

That projection is the point: a network emitting 7 loose numbers can produce a
non-orthonormal rotation, whereas the SVD step cannot - the output is a valid
rigid transform by construction, however wrong the flow happens to be.
"""

import math
from typing import Tuple

import torch
from torch import Tensor


def svd_align(src: Tensor, dst: Tensor) -> Tensor:
    """Rigid transform taking `src` onto `dst`, least squares (Kabsch/Arun).

    Args:
        src: [..., K, 3] source points (K >= 3).
        dst: [..., K, 3] targets.

    Returns:
        [..., 4, 4] transform T with ``dst ~= src @ R^T + t``.
    """
    src_c = src.mean(dim=-2, keepdim=True)
    dst_c = dst.mean(dim=-2, keepdim=True)
    H = (src - src_c).transpose(-1, -2) @ (dst - dst_c)
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-1, -2)
    R = V @ U.transpose(-1, -2)

    # A reflection has det = -1 and is not a rotation. Flipping the sign of the
    # least-significant singular vector is the standard repair; without it the
    # "rotation" can mirror the gripper, which is physically meaningless.
    det = torch.linalg.det(R)
    flip = torch.ones_like(V)
    flip[..., :, -1] = det.unsqueeze(-1).sign()
    R = (V * flip) @ U.transpose(-1, -2)

    t = dst_c.squeeze(-2) - (R @ src_c.squeeze(-2).unsqueeze(-1)).squeeze(-1)
    T = torch.eye(4, dtype=src.dtype, device=src.device).expand(*src.shape[:-2], 4, 4).clone()
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    return T


def random_se3(batch: int, max_angle: float = math.pi, max_translation: float = 0.1,
               device=None, dtype=torch.float32) -> Tensor:
    """Uniform-ish random SE(3), used to corrupt actions during training."""
    axis = torch.randn(batch, 3, device=device, dtype=dtype)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    angle = (torch.rand(batch, 1, device=device, dtype=dtype) * 2 - 1) * max_angle
    K = torch.zeros(batch, 3, 3, device=device, dtype=dtype)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    I = torch.eye(3, device=device, dtype=dtype).expand(batch, 3, 3)
    s, c = angle.sin().unsqueeze(-1), angle.cos().unsqueeze(-1)
    R = I + s * K + (1 - c) * (K @ K)  # Rodrigues
    T = torch.eye(4, device=device, dtype=dtype).repeat(batch, 1, 1)
    T[:, :3, :3] = R
    T[:, :3, 3] = (torch.rand(batch, 3, device=device, dtype=dtype) * 2 - 1) * max_translation
    return T


class FlowScheduler:
    """Linear noise schedule with DDIM-style deterministic sampling.

    `num_train_steps` is the schedule's resolution; inference strides it with
    far fewer steps (deploy.py uses 4), which is why the sampler takes its own
    step count.
    """

    def __init__(self, num_train_steps: int = 100, beta_start: float = 1e-4,
                 beta_end: float = 0.02) -> None:
        self.num_train_steps = num_train_steps
        betas = torch.linspace(beta_start, beta_end, num_train_steps)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def scale(self, t: Tensor) -> Tensor:
        """How much noise is applied at step t, in [0, 1]."""
        ac = self.alphas_cumprod.to(t.device)[t]
        return (1.0 - ac).sqrt()

    def timesteps(self, num_inference_steps: int, device=None) -> Tensor:
        """Descending strided schedule for sampling."""
        stride = max(1, self.num_train_steps // num_inference_steps)
        return torch.arange(self.num_train_steps - 1, -1, -stride, device=device)


def apply_flow(keypoints: Tensor, flow: Tensor, action_id: Tensor,
               num_actions: int) -> Tensor:
    """Move keypoints by their predicted flow and project back onto SE(3).

    Args:
        keypoints: [num_actions * K, 3] current keypoint positions.
        flow: [num_actions * K, 3] predicted displacements.
        action_id: [num_actions * K] which action each keypoint belongs to.
        num_actions: T.

    Returns:
        [num_actions, 4, 4] rigid transforms.
    """
    K = keypoints.shape[0] // num_actions
    order = torch.argsort(action_id, stable=True)
    src = keypoints[order].view(num_actions, K, 3)
    dst = (keypoints + flow)[order].view(num_actions, K, 3)
    return svd_align(src, dst)


def transform_points(T: Tensor, points: Tensor) -> Tensor:
    """Apply [..., 4, 4] to [..., K, 3]."""
    return points @ T[..., :3, :3].transpose(-1, -2) + T[..., :3, 3].unsqueeze(-2)
