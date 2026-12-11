"""How much of a demonstration actually reaches the network.

This file pins down the diagnosis the report builds its conclusion on. The
`ctx` edge ablation shows that removing the demonstrations does not hurt the
validation loss, which could mean either of two completely different things:

  in-context conditioning has not trained yet  -> a budget result, fix with
                                                  more steps
  the demonstrations carry almost no signal    -> a capacity result, no number
                                                  of steps would help

These tests establish the second. Demonstration waypoints are encoded by
`_encode_local` with no `pose` argument (model.py), so:

  * every demo waypoint's gripper keypoints sit at the canonical origin, hence
    every `ctx` edge carries the same relative-position attribute;
  * gripper node features are `gripper_embed(kp) + grip_proj(grip)`, which does
    not read the point cloud at all.

Together those leave exactly one varying quantity per waypoint: the binary
gripper state. History frames are encoded WITH their pose (`pose=T_rel`), which
is the asymmetry that makes `hist` informative and `ctx` not.

If someone later threads the demonstration pose through - the obvious fix -
these tests are expected to FAIL, and that failure is the signal that the
report's mechanistic claim no longer describes the code.
"""

import sys

import numpy as np
import torch

sys.path.insert(0, "/workspace/src")
sys.path.insert(0, "/workspace")

from tests.test_analysis_tools import _model  # noqa: E402


def _demo(n_wp, grips, num_points=128, seed=0):
    rng = np.random.default_rng(seed)
    return {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32)
                    for _ in range(n_wp)],
            "T_w_es": [np.eye(4, dtype=np.float32) for _ in range(n_wp)],
            "grips": list(grips)}


def _sample(n_wp=4, grips=(1., 1., 0., 0.), num_points=128, seed=0):
    rng = np.random.default_rng(seed + 100)
    return {"demos": [_demo(n_wp, grips, num_points, seed),
                      _demo(n_wp, grips, num_points, seed + 1)],
            "live": {"obs": [rng.normal(0, .1, (num_points, 3)).astype(np.float32)],
                     "T_w_es": [np.eye(4, dtype=np.float32)], "grips": [1.0]}}


def test_demo_gripper_features_ignore_the_point_cloud():
    """Two different scenes, same gripper state -> identical node features."""
    m = _model()
    rng = np.random.default_rng(0)
    a = rng.normal(0, .1, (128, 3)).astype(np.float32)
    b = rng.normal(0, .5, (128, 3)).astype(np.float32)   # a different scene
    with torch.no_grad():
        ea = m._encode_local(torch.as_tensor(a), 1.0)
        eb = m._encode_local(torch.as_tensor(b), 1.0)
    assert torch.equal(ea["gripper_x"], eb["gripper_x"]), (
        "demo gripper features depend on the scene - the encoder has been "
        "changed and the report's mechanistic claim needs revisiting")
    assert not torch.equal(ea["scene_x"], eb["scene_x"]), \
        "scene features should still differ; otherwise this test proves nothing"


def test_demo_waypoints_share_one_position():
    """Every demo waypoint's keypoints land on the same canonical frame."""
    m = _model()
    nodes = {}
    with torch.no_grad():
        m.predict_actions(_sample(), capture_nodes=nodes)
    n_cur = nodes["n_cur_gripper"]
    n_wp = len(nodes["demo_gripper_counts"])
    gp = nodes["gripper_pos"].numpy()[n_cur:n_cur + 6 * n_wp].reshape(n_wp, 6, 3)
    assert np.array_equal(gp, np.broadcast_to(gp[0], gp.shape)), (
        "demo waypoints now occupy distinct poses - the `ctx` edges carry "
        "geometry again and tab:ablate should be re-measured")


def test_ctx_attention_can_only_resolve_the_grip_bit():
    """The consequence: `ctx` edges are told apart only by the grip bit.

    Not a claim about what the model learned - an upper bound on what it
    could learn. A `ctx` edge is identified by its source keypoint index, its
    grip bit and its destination; its position attribute is the same for every
    waypoint. So two edges agreeing on those three must carry identical
    attention, no matter which waypoint, which demonstration or which scene
    they came from. The keypoint index is a fixed property of the gripper, not
    of the demonstration, which leaves the grip bit as the only thing a
    demonstration can vary.
    """
    grips = (1., 1., 0., 0.)
    m = _model()
    cap = {}
    with torch.no_grad():
        m.predict_actions(_sample(grips=grips), capture=cap)
    ei, alpha = cap["phi"][("gripper", "ctx", "gripper")][0]
    src, dst = ei[0].numpy(), ei[1].numpy()
    n_cur = 6
    wp = (src - n_cur) // 6
    kp = (src - n_cur) % 6
    groups = np.array([grips[int(w) % len(grips)] for w in wp])

    seen = 0
    for d in np.unique(dst):
        for g in np.unique(groups):
            for k in np.unique(kp):
                sel = (dst == d) & (groups == g) & (kp == k)
                if sel.sum() < 2:
                    continue
                seen += 1
                a = alpha.numpy()[sel]
                assert np.allclose(a, a[0], atol=1e-6), (
                    "attention varies between waypoints that share a keypoint "
                    "and a grip bit, so `ctx` edges now carry something else")
    assert seen > 0, "no group had two waypoints to compare"


def test_history_frames_do_carry_their_pose():
    """The asymmetry: `hist` gets what `ctx` does not."""
    m = _model(history_len=3)
    rng = np.random.default_rng(0)
    pcd = torch.as_tensor(rng.normal(0, .1, (128, 3)).astype(np.float32))
    T = np.eye(4, dtype=np.float32); T[:3, 3] = [0.1, 0.0, 0.0]
    with torch.no_grad():
        flat = m._encode_local(pcd, 1.0)
        posed = m._encode_local(pcd, 1.0, pose=torch.as_tensor(T))
    assert not torch.equal(flat["gripper_pos"], posed["gripper_pos"]), \
        "`pose=` no longer moves the gripper keypoints"
