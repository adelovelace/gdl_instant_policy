"""Extension A tests: the history window must genuinely carry information.

The failure mode to guard against is an extension that looks implemented,
trains without error, and changes nothing - which would make any A/B result
meaningless.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")

from ip_graph.history import HistoryBuffer, from_live_obs, temporal_edges  # noqa: E402


def test_temporal_edges_chain_and_shortcut():
    """Sequential links, plus a direct link from each past step to the current.

    Without the shortcut the oldest step's signal would need more layers than
    the network has (2) to reach the present.
    """
    e = temporal_edges([6, 6, 6])  # two past steps + current
    assert e.shape[0] == 2 and e.shape[1] > 0
    # groups: [0:6] oldest, [6:12] middle, [12:18] current
    pairs = set(zip(e[0].tolist(), e[1].tolist()))
    assert any(s < 6 and 6 <= d < 12 for s, d in pairs), "missing oldest -> middle"
    assert any(6 <= s < 12 and d >= 12 for s, d in pairs), "missing middle -> current"
    assert any(s < 6 and d >= 12 for s, d in pairs), "missing oldest -> current shortcut"
    # Strictly forward in time.
    assert all(s < d or (s >= 12) is False for s, d in pairs)


def test_temporal_edges_empty_for_single_step():
    e = temporal_edges([6])
    assert e.shape == (2, 0), "a lone current step has no temporal edges"


def test_history_buffer_reexpresses_in_the_current_frame():
    """A past cloud must land where it belongs relative to NOW, not where the
    gripper happened to be at the time."""
    buf = HistoryBuffer(max_len=3)
    # Past: gripper 1 m ahead on x; a point sitting at the origin of that frame.
    T_past = np.eye(4); T_past[:3, 3] = [1.0, 0.0, 0.0]
    buf.append(np.zeros((4, 3)), 1.0, T_past)
    T_now = np.eye(4)  # now at the world origin
    pts, grip, T_rel = buf.relative_to(T_now)[0]
    assert torch.allclose(pts, torch.tensor([1.0, 0.0, 0.0]).expand(4, 3), atol=1e-6), pts
    assert torch.allclose(T_rel[:3, 3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)


def test_history_buffer_respects_max_len():
    buf = HistoryBuffer(max_len=2)
    for i in range(5):
        buf.append(np.zeros((2, 3)), 1.0, np.eye(4))
    assert len(buf) == 2


def test_from_live_obs_splits_window():
    rng = np.random.default_rng(0)
    live = {
        "obs": [rng.normal(0, .1, (8, 3)) for _ in range(3)],
        "grips": [1.0, 1.0, 0.0],
        "T_w_es": [np.eye(4) for _ in range(3)],
    }
    cur, grip, hist = from_live_obs(live)
    assert grip == 0.0, "the newest entry is the current one"
    assert len(hist) == 2
    cur1, _, hist1 = from_live_obs({"obs": [live["obs"][0]], "grips": [1.0],
                                    "T_w_es": [np.eye(4)]})
    assert hist1 == [], "a single-entry live dict is the Markovian baseline"


def _sample(num_points=128, window=1, seed=0):
    rng = np.random.default_rng(seed)
    demo = {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32) for _ in range(2)],
            "T_w_es": [np.eye(4, dtype=np.float32)] * 2, "grips": [1.0] * 2}
    poses = []
    for i in range(window):
        T = np.eye(4, dtype=np.float32); T[:3, 3] = [0.01 * i, 0.0, 0.0]
        poses.append(T)
    return {"demos": [demo] * 2,
            "live": {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32)
                             for _ in range(window)],
                     "T_w_es": poses, "grips": [1.0] * window}}


def test_history_changes_the_prediction():
    """history_len > 1 with a real window must not produce the baseline output."""
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8, history_len=3)
    model.set_num_demos(2); model.set_num_diffusion_steps(2); model.eval()
    a, _ = model.predict_actions(_sample(window=1))   # no history available
    b, _ = model.predict_actions(_sample(window=3))   # two past steps
    assert not np.allclose(a, b), "history window had no effect on the actions"


def test_baseline_ignores_a_window_it_was_not_given():
    """history_len=1 must reproduce the Markovian baseline even if the live
    dict carries extra frames - otherwise the A/B comparison is confounded."""
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8, history_len=1)
    model.set_num_demos(2); model.set_num_diffusion_steps(2); model.eval()
    s1, s3 = _sample(window=1, seed=1), _sample(window=3, seed=1)
    s3["live"]["obs"][-1] = s1["live"]["obs"][-1]  # same current observation
    a, _ = model.predict_actions(s1)
    b, _ = model.predict_actions(s3)
    assert np.allclose(a, b, atol=1e-5), "baseline leaked history"


def test_history_gradients_flow():
    """The temporal edges must carry gradient, not just exist."""
    from ip_graph.model import GraphDiffusion

    torch.manual_seed(0)
    model = GraphDiffusion(hidden_dim=64, num_heads=4, num_layers=1,
                           scene_feat_dim=32, num_scene_nodes=8, history_len=3)
    model.set_num_demos(2); model.train()
    gt = torch.eye(4).unsqueeze(0).repeat(8, 1, 1)
    out = model.compute_loss(_sample(window=3), gt, torch.ones(8), timestep=0.5)
    out["loss"].backward()
    hist_params = [p for n, p in model.phi.named_parameters()
                   if "hist" in n and p.grad is not None]
    assert hist_params, "no parameters for the temporal relation"
    assert any(p.grad.abs().sum() > 0 for p in hist_params), \
        "temporal-edge weights received no gradient"
