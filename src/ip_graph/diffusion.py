"""Diffusion: per-node flow prediction eps in R^7 with decoupled translation and
rotation [grad p_t, grad p_r], DDIM denoising, and SVD alignment (Arun et al.)
to map predicted node flows back to a rigid end-effector transform.
"""
