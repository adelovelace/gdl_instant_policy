"""The three sequential heterogeneous graph transformers sigma, phi, psi.

2 layers each, hidden 1024, 16 heads x 64 dim; built from PyG `HeteroConv` over
`TransformerConv` (Shi et al. 2020).
"""
