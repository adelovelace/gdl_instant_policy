"""Shape and invariant tests for the graph-diffusion model.

These are the cheap checks that catch the expensive mistakes: a reversed edge
direction, a rotation that is not a rotation, an output horizon that silently
does not match the one the harness executes.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")

from ip_graph.diffusion import svd_align, transform_points  # noqa: E402
from ip_graph.graphs import (  # noqa: E402
    GRIPPER_KEYPOINTS,
    build_local_graph,
    fully_connected_edges,
    nerf_encoding,
    nerf_encoding_dim,
    radius_edges,
)
from ip_graph.types import NUM_POINTS, PRED_HORIZON  # noqa: E402


def test_radius_edge_direction():
    """edge_index[0] must index src and [1] dst, despite PyG returning (y, x)."""
    src = torch.tensor([[0.0, 0.0, 0.0]])
    dst = torch.tensor([[5.0, 0.0, 0.0], [0.02, 0.0, 0.0], [9.0, 0.0, 0.0]])
    e = radius_edges(src, dst, r=0.1)
    assert e[0].tolist() == [0], "row 0 must index src"
    assert e[1].tolist() == [1], "row 1 must index dst (the near one)"


def test_nerf_encoding_dim():
    x = torch.randn(7, 3)
    assert nerf_encoding(x).shape == (7, nerf_encoding_dim())


def test_svd_recovers_a_known_transform():
    """The projection must be exact for a genuinely rigid motion."""
    torch.manual_seed(0)
    angle = torch.tensor(0.7)
    R = torch.tensor([
        [torch.cos(angle), -torch.sin(angle), 0.0],
        [torch.sin(angle), torch.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    t = torch.tensor([0.1, -0.05, 0.2])
    src = GRIPPER_KEYPOINTS
    dst = src @ R.T + t
    T = svd_align(src, dst)
    assert torch.allclose(T[:3, :3], R, atol=1e-5), "rotation not recovered"
    assert torch.allclose(T[:3, 3], t, atol=1e-5), "translation not recovered"


def test_svd_output_is_a_valid_rotation():
    """Even for garbage flow, the result must be in SO(3): det +1, orthonormal."""
    torch.manual_seed(0)
    src = GRIPPER_KEYPOINTS
    dst = src + torch.randn_like(src) * 0.5  # non-rigid noise
    T = svd_align(src, dst)
    R = T[:3, :3]
    assert torch.allclose(R @ R.T, torch.eye(3), atol=1e-5), "not orthonormal"
    assert torch.linalg.det(R) > 0, "reflection, not a rotation"


def test_local_graph_shapes():
    g = build_local_graph(torch.randn(16, 3) * 0.1)
    assert g["scene_pos"].shape == (16, 3)
    assert g["gripper_pos"].shape == (6, 3)
    for key in (("scene", "to", "gripper"), ("gripper", "to", "scene"),
                ("gripper", "to", "gripper")):
        ei, ea = g[key]
        assert ei.shape[0] == 2
        assert ea.shape == (ei.shape[1], nerf_encoding_dim())


def test_fully_connected_excludes_self_loops():
    e = fully_connected_edges(6, 6, exclude_self=True)
    assert e.shape == (2, 30)
    assert (e[0] != e[1]).all()


def _dummy_sample(num_demos=2, num_waypoints=10, num_points=256):
    rng = np.random.default_rng(0)
    demo = {
        "obs": [rng.normal(0, 0.1, (num_points, 3)).astype(np.float32)
                for _ in range(num_waypoints)],
        "T_w_es": [np.eye(4, dtype=np.float32) for _ in range(num_waypoints)],
        "grips": [1.0] * num_waypoints,
    }
    return {
        "demos": [demo] * num_demos,
        "live": {
            "obs": [rng.normal(0, 0.1, (num_points, 3)).astype(np.float32)],
            "T_w_es": [np.eye(4, dtype=np.float32)],
            "grips": [1.0],
        },
    }


def test_predict_actions_contract():
    """The output must match what sim_utils.rollout_model executes."""
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    # Small model: this checks the contract, not the capacity.
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8)
    model.set_num_demos(2)
    model.set_num_diffusion_steps(2)
    model.eval()

    actions, grips = model.predict_actions(_dummy_sample(num_waypoints=3))
    assert actions.shape == (PRED_HORIZON, 4, 4), actions.shape
    assert grips.shape == (PRED_HORIZON, 1), grips.shape
    assert np.isfinite(actions).all(), "non-finite transform"
    assert set(np.unique(grips)).issubset({-1.0, 1.0}), "grip must be -1/+1"
    for T in actions:
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-4), "not a rotation"
        assert abs(np.linalg.det(R) - 1.0) < 1e-4, "det != 1"
        assert np.allclose(T[3], [0, 0, 0, 1]), "bottom row not homogeneous"


def test_history_window_changes_the_computation():
    """Extension A must actually consume the history, not ignore it."""
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8, history_len=3)
    model.eval()
    assert model.history_len == 3
    rng = np.random.default_rng(1)
    pcd = torch.tensor(rng.normal(0, 0.1, (256, 3)), dtype=torch.float32)
    demos = [model._encode_local(pcd, 1.0)]
    from ip_graph.graphs import build_action_nodes

    ap, aid = build_action_nodes(PRED_HORIZON)
    with torch.no_grad():
        a = model.denoise_step(pcd, 1.0, demos, ap, aid, 0.5, history=None)
        b = model.denoise_step(pcd, 1.0, demos, ap, aid, 0.5,
                               history=[(pcd, 1.0), (pcd, 1.0)])
    assert a.shape == b.shape == (PRED_HORIZON * 6, 7)
    assert not torch.allclose(a, b), "history had no effect on the output"


def test_predicted_actions_are_not_all_identical():
    """Regression: the T action nodes must be distinguishable.

    They all start at the same canonical keypoints with the same keypoint
    embedding and the same relative-position edges, so without a per-step
    embedding the network sees T identical nodes and emits T copies of one
    action - and a per-step gripper command becomes unrepresentable. The
    overfit test caught this as a gripper loss stuck near 0.6.
    """
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8)
    model.set_num_demos(1)
    model.set_num_diffusion_steps(2)
    model.eval()
    actions, _ = model.predict_actions(_dummy_sample(num_demos=1, num_waypoints=2))
    spread = np.abs(actions - actions[0]).max()
    assert spread > 1e-6, "all predicted actions are identical: step embedding lost"


def test_overfit_single_trajectory_drives_loss_down():
    """A short overfit run must reduce the loss by an order of magnitude.

    Kept small so it stays a test rather than a training job; the full run is
    scripts/overfit.py.
    """
    sys.path.insert(0, "/workspace/scripts")
    from overfit import make_sample

    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8)
    model.set_num_demos(2)
    model.train()
    sample, gt_actions, gt_grips = make_sample(num_waypoints=2, num_points=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)

    first = None
    for _ in range(40):
        opt.zero_grad()
        out = model.compute_loss(sample, gt_actions, gt_grips,
                                 timestep=0.5, generator=gen)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if first is None:
            first = out["loss"].item()
    assert out["loss"].item() < first / 10, (
        f"loss barely moved: {first:.4f} -> {out['loss'].item():.4f}")


def test_inference_is_deterministic():
    """Regression: the same observation must give the same action in eval mode.

    PyG's fps() defaults to random_start=True, which resampled the scene nodes
    on every call and made rollouts irreproducible - two calls on identical
    input differed by ~1.0. Augmentation belongs in training, not evaluation.
    """
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8)
    model.set_num_demos(1)
    model.set_num_diffusion_steps(2)
    model.eval()
    sample = _dummy_sample(num_demos=1, num_waypoints=2)
    a, ga = model.predict_actions(sample)
    b, gb = model.predict_actions(sample)
    assert np.array_equal(a, b), "eval-mode inference is not deterministic"
    assert np.array_equal(ga, gb)

    model.train()
    c, _ = model.predict_actions(sample)
    d, _ = model.predict_actions(sample)
    assert not np.allclose(c, d), "training lost its fps augmentation"


def test_compute_loss_accepts_cpu_ground_truth_on_any_device():
    """Regression: ground truth arrives on CPU while model constants are on the
    model's device. On CUDA this raised
    'Expected all tensors to be on the same device' at step 1 of the first GPU
    run - invisible to CPU-only tests, so the conversion is asserted here
    instead: compute_loss must accept numpy and CPU tensors unchanged.
    """
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8)
    model.set_num_demos(1)
    sample = _dummy_sample(num_demos=1, num_waypoints=2)
    gt_np = np.stack([np.eye(4, dtype=np.float32)] * PRED_HORIZON)
    grips_np = np.ones(PRED_HORIZON, dtype=np.float32)
    for actions, grips in ((gt_np, grips_np),
                           (torch.tensor(gt_np), torch.tensor(grips_np))):
        out = model.compute_loss(sample, actions, grips, timestep=0.5)
        assert torch.isfinite(out["loss"]), "loss is not finite"
