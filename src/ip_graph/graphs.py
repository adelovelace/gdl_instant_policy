"""Heterogeneous graph construction: local G_l(P^t, T_WE, s_g), context G_c and
action G_a, with NeRF-style sinusoidal edge encodings (D=10 frequencies).

NOTE (roadmap Day 2): PyG's `radius(x, y, r)` returns (index_y, index_x). Get
the row/col order right here or every message flows backwards, silently.
"""
