"""Point-cloud encoder: 2048 segmented points -> M=16 scene nodes.

A PointNet++ set-abstraction layer, built from PyG's `fps`, `radius` and
`PointNetConv`.

**Deviation from the paper, stated plainly.** The authors initialise their
scene-node features from an occupancy network trained separately and then
frozen. Those weights are not released - the repo ships only a compiled
`instant_policy.so` - so there is nothing to load. This encoder is trained end
to end with the rest of the model instead. It is the one architectural
difference that cannot be avoided, and it is stated plainly: a frozen
occupancy-pretrained encoder carries geometric priors that an end-to-end
encoder has to learn from the training set.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from ip_graph.graphs import radius_edges


def _mlp(dims, final_act: bool = True) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if final_act or i < len(dims) - 2:
            layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class SetAbstraction(nn.Module):
    """One PointNet++ set-abstraction level.

    Samples `num_centroids` centroids by farthest-point sampling, groups
    neighbours within `radius`, and pools a local MLP over each group.
    """

    def __init__(
        self,
        num_centroids: int,
        radius: float,
        in_channels: int,
        out_channels: int,
        max_neighbors: int = 32,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import PointNetConv

        self.num_centroids = num_centroids
        self.radius = radius
        self.max_neighbors = max_neighbors
        # +3 for the relative position PointNetConv appends to each message.
        self.conv = PointNetConv(
            local_nn=_mlp([in_channels + 3, out_channels, out_channels]),
            global_nn=_mlp([out_channels, out_channels]),
            add_self_loops=False,
        )

    def forward(
        self, pos: Tensor, x: Optional[Tensor] = None, batch: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        from torch_geometric.nn import fps

        num_points = pos.shape[0]
        ratio = min(1.0, self.num_centroids / max(1, num_points))
        # random_start defaults to True, which makes the chosen scene nodes -
        # and therefore the policy's output - different on every call for the
        # same observation. Evaluation rollouts must be reproducible, so the
        # start is random only while training, where it acts as augmentation.
        idx = fps(pos, batch=batch, ratio=ratio, random_start=self.training)
        # fps returns a ratio of points, so the count can be off by one.
        idx = idx[: self.num_centroids] if batch is None else idx

        dst_pos = pos[idx]
        dst_batch = batch[idx] if batch is not None else None
        edge_index = radius_edges(
            pos, dst_pos, self.radius, self.max_neighbors,
            src_batch=batch, dst_batch=dst_batch,
        )
        # PointNetConv is bipartite here: (source features, dest features).
        out = self.conv((x, None), (pos, dst_pos), edge_index)
        return out, dst_pos, dst_batch


class SceneEncoder(nn.Module):
    """2048 points -> `num_nodes` scene nodes with `out_channels` features.

    Two set-abstraction levels, widening as the point count falls - the usual
    PointNet++ shape, and it keeps the final features at the paper's 512-dim.
    """

    def __init__(
        self,
        num_nodes: int = 16,
        out_channels: int = 512,
        radii: Tuple[float, float] = (0.05, 0.15),
        intermediate_nodes: int = 128,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.out_channels = out_channels
        self.sa1 = SetAbstraction(intermediate_nodes, radii[0], in_channels=0,
                                  out_channels=out_channels // 2)
        self.sa2 = SetAbstraction(num_nodes, radii[1], in_channels=out_channels // 2,
                                  out_channels=out_channels)

    def forward(
        self, pos: Tensor, batch: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Args: pos [N, 3] in the EE frame. Returns (features, positions, batch)."""
        x, p, b = self.sa1(pos, None, batch)
        x, p, b = self.sa2(p, x, b)
        return x, p, b
