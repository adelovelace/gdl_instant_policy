"""Heterogeneous graph construction.

Three graphs, as in the paper:

  local   G_l  one per observed timestep: M scene nodes + 6 gripper keypoints
  context G_c  links the demonstration timesteps to the current one
  action  G_a  T future gripper poses to be denoised

Everything is expressed in the **current end-effector frame**, which is what
makes the policy equivariant to where the robot happens to be: the same scene
seen from the same relative pose produces the same graph.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

# Six keypoints standing in for the parallel-jaw gripper, in the EE frame
# (metres). A rigid 6-point constellation is what lets a predicted per-node
# flow be turned back into a single SE(3) transform by SVD - three points would
# be the minimum, six is better conditioned and is what the paper uses.
GRIPPER_KEYPOINTS: Tensor = torch.tensor(
    [
        [0.0000, 0.0000, 0.0000],   # wrist / tool centre
        [0.0000, 0.0000, 0.0600],   # forward along the approach axis
        [0.0000, 0.0400, 0.0300],   # left finger base
        [0.0000, -0.0400, 0.0300],  # right finger base
        [0.0000, 0.0400, 0.0650],   # left fingertip
        [0.0000, -0.0400, 0.0650],  # right fingertip
    ],
    dtype=torch.float32,
)
NUM_GRIPPER_KEYPOINTS = GRIPPER_KEYPOINTS.shape[0]


def nerf_encoding(x: Tensor, num_frequencies: int = 10, include_input: bool = True) -> Tensor:
    """Sinusoidal positional encoding, as used for the edge features.

    Raw relative positions are small (centimetres) and nearly linear, so an MLP
    struggles to resolve fine spatial differences. Encoding at 2^k frequencies
    makes near-identical offsets separable.

    Args:
        x: [..., C] relative positions.
        num_frequencies: D in the paper (10).
        include_input: also keep the raw coordinates.

    Returns:
        [..., C * 2 * D (+ C)]
    """
    freqs = 2.0 ** torch.arange(num_frequencies, device=x.device, dtype=x.dtype)
    scaled = x.unsqueeze(-1) * freqs  # [..., C, D]
    enc = torch.cat([scaled.sin(), scaled.cos()], dim=-1)  # [..., C, 2D]
    enc = enc.flatten(start_dim=-2)  # [..., C*2D]
    return torch.cat([x, enc], dim=-1) if include_input else enc


def nerf_encoding_dim(channels: int = 3, num_frequencies: int = 10,
                      include_input: bool = True) -> int:
    return channels * 2 * num_frequencies + (channels if include_input else 0)


def radius_edges(
    src_pos: Tensor,
    dst_pos: Tensor,
    r: float,
    max_num_neighbors: int = 32,
    src_batch: Optional[Tensor] = None,
    dst_batch: Optional[Tensor] = None,
) -> Tensor:
    """Edges from `src_pos` to `dst_pos` within radius `r`, in PyG's
    ``edge_index = [src, dst]`` convention.

    **This wrapper exists because of a bug that is silent if you get it wrong.**
    ``torch_geometric.nn.radius(x, y, r)`` returns a ``[2, E]`` tensor whose
    *first* row indexes ``y`` and whose *second* row indexes ``x`` - i.e.
    ``(dst, src)``, the reverse of the convention that ``MessagePassing`` uses
    (it propagates ``edge_index[0] -> edge_index[1]``). Passing the raw result
    straight through reverses every message in the network: no error, no shape
    mismatch, just a model that quietly learns the wrong thing.

    Returns:
        [2, E] with row 0 indexing `src_pos` and row 1 indexing `dst_pos`.
    """
    from torch_geometric.nn import radius as pyg_radius

    assign = pyg_radius(
        src_pos, dst_pos, r,
        batch_x=src_batch, batch_y=dst_batch,
        max_num_neighbors=max_num_neighbors,
    )
    dst_idx, src_idx = assign[0], assign[1]
    return torch.stack([src_idx, dst_idx], dim=0)


def fully_connected_edges(num_src: int, num_dst: int, device=None,
                          exclude_self: bool = False) -> Tensor:
    """Dense [2, num_src*num_dst] edge index, src -> dst.

    Used where the paper connects small node sets exhaustively (gripper-gripper,
    action-action): with 6 or 8 nodes a radius cutoff would only add a
    hyperparameter without reducing cost.
    """
    src = torch.arange(num_src, device=device).repeat_interleave(num_dst)
    dst = torch.arange(num_dst, device=device).repeat(num_src)
    if exclude_self:
        keep = src != dst
        src, dst = src[keep], dst[keep]
    return torch.stack([src, dst], dim=0)


def edge_attr_from_positions(
    src_pos: Tensor, dst_pos: Tensor, edge_index: Tensor, num_frequencies: int = 10
) -> Tensor:
    """Edge features: NeRF-encoded relative position, source minus destination.

    Relative - never absolute - positions: that is what makes the graph
    translation-equivariant.
    """
    rel = src_pos[edge_index[0]] - dst_pos[edge_index[1]]
    return nerf_encoding(rel, num_frequencies=num_frequencies)


def gripper_nodes(T_ee: Optional[Tensor] = None, device=None) -> Tensor:
    """The 6 gripper keypoints, optionally placed by a pose.

    Args:
        T_ee: [4, 4] pose to apply. None leaves them in the EE frame, which is
            the usual case for the current observation (where T_ee is identity
            by construction).
    """
    kp = GRIPPER_KEYPOINTS.to(device=device)
    if T_ee is None:
        return kp
    return kp @ T_ee[:3, :3].transpose(-1, -2) + T_ee[:3, 3]


def build_local_graph(
    scene_pos: Tensor,
    gripper_pose: Optional[Tensor] = None,
    grip: float = 1.0,
    scene_radius: float = 0.25,
    max_neighbors: int = 32,
    num_frequencies: int = 10,
) -> Dict[str, object]:
    """One timestep's local graph.

    Args:
        scene_pos: [M, 3] scene node positions in the current EE frame.
        gripper_pose: [4, 4] placing the gripper keypoints, or None for identity.
        grip: 1.0 open / 0.0 closed, attached as a gripper-node feature.

    Returns:
        dict with node positions, per-node scalar features and the three edge
        types with their attributes.
    """
    device = scene_pos.device
    g_pos = gripper_nodes(gripper_pose, device=device)

    e_sg = radius_edges(scene_pos, g_pos, scene_radius, max_neighbors)
    e_gs = radius_edges(g_pos, scene_pos, scene_radius, max_neighbors)
    e_gg = fully_connected_edges(g_pos.shape[0], g_pos.shape[0], device, exclude_self=True)

    return {
        "scene_pos": scene_pos,
        "gripper_pos": g_pos,
        "grip": torch.full((g_pos.shape[0], 1), float(grip), device=device),
        ("scene", "to", "gripper"): (
            e_sg, edge_attr_from_positions(scene_pos, g_pos, e_sg, num_frequencies)),
        ("gripper", "to", "scene"): (
            e_gs, edge_attr_from_positions(g_pos, scene_pos, e_gs, num_frequencies)),
        ("gripper", "to", "gripper"): (
            e_gg, edge_attr_from_positions(g_pos, g_pos, e_gg, num_frequencies)),
    }


def build_action_nodes(num_actions: int = 8, device=None) -> Tuple[Tensor, Tensor]:
    """Action nodes: `num_actions` future gripper poses, each a 6-keypoint set.

    Returns:
        pos: [num_actions * 6, 3] keypoints, initialised at the current pose
            (the diffusion process moves them).
        action_id: [num_actions * 6] which action each keypoint belongs to -
            needed to regroup them for the SVD that turns flow into a transform.
    """
    kp = GRIPPER_KEYPOINTS.to(device=device)
    pos = kp.repeat(num_actions, 1)
    action_id = torch.arange(num_actions, device=device).repeat_interleave(kp.shape[0])
    return pos, action_id
