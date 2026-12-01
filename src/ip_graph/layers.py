"""The heterogeneous transformer stack shared by sigma, phi and psi.

Each of the paper's three networks is the same thing with different node and
edge types: 2 layers, hidden 1024, 16 heads x 64 dim, anisotropic attention
conditioned on NeRF-encoded relative positions.

Anisotropic matters here: the weight on a message depends on the *direction and
distance* between the two nodes, through the edge attribute, not only on the
node features. For a manipulation policy that is the difference between "there
is a handle somewhere" and "the handle is 3 cm to my left".
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch import Tensor

EdgeType = Tuple[str, str, str]


class HeteroTransformerStack(nn.Module):
    """`num_layers` of HeteroConv(TransformerConv) with residuals and norms."""

    def __init__(
        self,
        node_types: List[str],
        edge_types: List[EdgeType],
        hidden_dim: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        edge_dim: int = 63,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        from torch_geometric.nn import HeteroConv, TransformerConv

        assert hidden_dim % num_heads == 0, "hidden_dim must divide into heads"
        head_dim = hidden_dim // num_heads
        self.node_types = node_types
        self.edge_types = edge_types
        self.hidden_dim = hidden_dim

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                HeteroConv(
                    {
                        et: TransformerConv(
                            (hidden_dim, hidden_dim),
                            head_dim,
                            heads=num_heads,
                            edge_dim=edge_dim,
                            dropout=dropout,
                            beta=False,
                        )
                        for et in edge_types
                    },
                    aggr="sum",
                )
            )
            self.norms.append(
                nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in node_types})
            )
            self.ffns.append(
                nn.ModuleDict(
                    {
                        nt: nn.Sequential(
                            nn.Linear(hidden_dim, 2 * hidden_dim),
                            nn.GELU(),
                            nn.Linear(2 * hidden_dim, hidden_dim),
                        )
                        for nt in node_types
                    }
                )
            )

    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[EdgeType, Tensor],
        edge_attr_dict: Dict[EdgeType, Tensor],
    ) -> Dict[str, Tensor]:
        # Only pass edge types that are actually present and non-empty:
        # HeteroConv silently drops a node type that receives no messages,
        # which would make it vanish from the output dict.
        for conv, norm, ffn in zip(self.convs, self.norms, self.ffns):
            present = {
                et: ei for et, ei in edge_index_dict.items()
                if et in conv.convs and ei.numel() > 0
            }
            attrs = {et: edge_attr_dict[et] for et in present}
            out = conv(x_dict, present, edge_attr_dict=attrs)
            new_x = {}
            for nt, x in x_dict.items():
                h = out.get(nt)
                h = x if h is None else x + h          # residual
                h = norm[nt](h)
                h = h + ffn[nt](h)                      # feed-forward + residual
                new_x[nt] = h
            x_dict = new_x
        return x_dict
