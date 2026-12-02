"""Tests for the evidence-gathering tools: attention capture and edge ablation.

These exist to support specific claims in the report:
  - Extension A does something  -> the history relation must carry attention
  - the graph is load-bearing   -> removing a relation must change behaviour
A tool that silently returns nothing would let both claims be made without
support, so each is tested for actually firing.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")

from ip_graph.types import PRED_HORIZON  # noqa: E402


def _sample(num_points=128, window=1, seed=0):
    rng = np.random.default_rng(seed)
    demo = {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32) for _ in range(2)],
            "T_w_es": [np.eye(4, dtype=np.float32)] * 2, "grips": [1.0] * 2}
    poses = []
    for i in range(window):
        T = np.eye(4, dtype=np.float32); T[:3, 3] = [0.01 * i, 0, 0]; poses.append(T)
    return {"demos": [demo] * 2,
            "live": {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32)
                             for _ in range(window)],
                     "T_w_es": poses, "grips": [1.0] * window}}


def _model(history_len=1):
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    m = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1, scene_feat_dim=32,
                       num_scene_nodes=8, history_len=history_len)
    m.set_num_demos(2); m.set_num_diffusion_steps(2); m.eval()
    return m


def test_attention_capture_returns_weights():
    m = _model()
    cap = {}
    m.predict_actions(_sample(), capture=cap)
    assert set(cap) & {"sigma", "phi", "psi"}, f"no stages captured: {list(cap)}"
    for stage, rels in cap.items():
        for et, layers in rels.items():
            for edge_index, alpha in layers:
                assert edge_index.shape[0] == 2
                assert alpha.shape[0] == edge_index.shape[1], "one weight per edge"
                assert torch.isfinite(alpha).all()


def test_history_relation_receives_attention():
    """Extension A's evidence: the temporal edges must actually be attended."""
    m = _model(history_len=3)
    cap = {}
    m.predict_actions(_sample(window=3), capture=cap)
    hist = [et for et in cap.get("phi", {}) if et[1] == "hist"]
    assert hist, f"no history relation in phi capture: {list(cap.get('phi', {}))}"
    for et in hist:
        for _, alpha in cap["phi"][et]:
            assert alpha.numel() > 0, "history edges present but carry no weights"


def test_capture_does_not_change_the_prediction():
    """Instrumentation must observe, not perturb."""
    m = _model()
    s = _sample()
    a, _ = m.predict_actions(s)
    b, _ = m.predict_actions(s, capture={})
    assert np.allclose(a, b, atol=1e-5), "capturing attention altered the output"


def test_dropping_an_edge_type_changes_behaviour():
    """Ablation evidence: removing a relation must matter."""
    m = _model(history_len=3)
    s = _sample(window=3)
    full, _ = m.predict_actions(s)
    ablated, _ = m.predict_actions(s, drop_edge_types={("gripper", "hist", "gripper")})
    assert not np.allclose(full, ablated), \
        "dropping the history relation changed nothing - it is not load-bearing"


def test_dropping_context_edges_changes_behaviour():
    """The in-context mechanism itself should be load-bearing."""
    m = _model()
    s = _sample()
    full, _ = m.predict_actions(s)
    ablated, _ = m.predict_actions(s, drop_edge_types={("gripper", "ctx", "gripper")})
    assert not np.allclose(full, ablated), "demonstration context had no effect"


def test_collision_tracker_degrades_without_an_env():
    """It must never crash evaluation when the environment cannot be probed."""
    from eval.collisions import CollisionTracker

    class Dummy:
        pass

    tr = CollisionTracker(Dummy())
    assert tr.available is False
    tr.reset(); tr.step()                       # must be a no-op, not an error
    assert tr.summary()["arm_collision_steps"] == 0
