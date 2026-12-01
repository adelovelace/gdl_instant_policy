"""Dataset and training-contract tests."""

import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/src")

DATA = "/workspace/data/pd_dev/pd_vanilla.npz"
pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path(DATA).exists(),
    reason="dev dataset absent; run datagen.generate --out data/pd_dev")


def test_sample_matches_the_model_contract():
    from ip_graph.data import PseudoDemoDataset

    ds = PseudoDemoDataset(DATA, num_demos=2, num_waypoints=10,
                           pred_horizon=8, num_points=128)
    s, actions, grips = ds.sample(0)
    assert len(s["demos"]) == 2
    assert len(s["demos"][0]["obs"]) == 10, "L waypoints exactly (deploy.py asserts this)"
    assert s["demos"][0]["obs"][0].shape == (128, 3)
    assert len(s["live"]["obs"]) == 1, "baseline live window is a single frame"
    assert actions.shape == (8, 4, 4)
    assert grips.shape == (8,)
    assert set(np.unique(grips)).issubset({-1.0, 1.0})
    for T in actions:
        assert np.allclose(T[3], [0, 0, 0, 1])
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-4), "action is not rigid"


def test_actions_are_relative_not_absolute():
    """The model predicts inv(T_now) @ T_future; action[0] must be near identity
    when the query barely moves, never the world pose."""
    from ip_graph.data import PseudoDemoDataset

    ds = PseudoDemoDataset(DATA, num_demos=2, num_points=64)
    _, actions, _ = ds.sample(0)
    # A relative transform over one waypoint is a small step, not a world pose
    # tens of centimetres from the origin.
    assert np.linalg.norm(actions[0][:3, 3]) < 0.5


def test_history_window_length_is_respected():
    from ip_graph.data import PseudoDemoDataset

    ds = PseudoDemoDataset(DATA, num_demos=2, history_len=4, num_points=64)
    for i in range(5):
        s, _, _ = ds.sample(i)
        assert 1 <= len(s["live"]["obs"]) <= 4
        assert len(s["live"]["obs"]) == len(s["live"]["T_w_es"]) == len(s["live"]["grips"])


def test_train_val_split_is_disjoint_by_task():
    """Two samples from one task share a scene and goal, so a per-sample split
    would leak validation scenes into training."""
    from ip_graph.data import load_splits

    train, val = load_splits(DATA, val_fraction=0.25, num_points=64)
    assert len(train) + len(val) == train.num_tasks + val.num_tasks
    assert len(val) >= 1 and len(train) >= 1
    # Disjoint scenes: no validation point cloud appears in training.
    for v in val.pcds[:2]:
        assert not any(np.array_equal(v, t) for t in train.pcds), "task leaked"


def test_dataset_rejects_too_few_trajectories():
    """num_demos must leave a query trajectory held out."""
    from ip_graph.data import PseudoDemoDataset

    with pytest.raises(ValueError, match="held out"):
        PseudoDemoDataset(DATA, num_demos=99, num_points=64)


def test_variant_table_is_the_study_design():
    """baseline/history/collision/full must form a clean 2x2."""
    sys.path.insert(0, "/workspace")
    from train import VARIANTS

    assert set(VARIANTS) == {"baseline", "history", "collision", "full"}
    assert VARIANTS["baseline"] == {"history_len": 1, "dataset": "vanilla"}
    assert VARIANTS["full"]["history_len"] > 1
    assert VARIANTS["full"]["dataset"] == "collision"
    # Exactly one factor changes per single-extension variant.
    assert VARIANTS["history"]["dataset"] == VARIANTS["baseline"]["dataset"]
    assert VARIANTS["collision"]["history_len"] == VARIANTS["baseline"]["history_len"]
