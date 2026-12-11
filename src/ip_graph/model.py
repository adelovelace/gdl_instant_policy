"""GraphDiffusion: the policy.

Public surface mirrors the authors' compiled class, so both can be driven by
one evaluation harness:

    model = GraphDiffusion.load_from_checkpoint(path, device=..., strict=True)
    model.set_num_demos(2); model.set_num_diffusion_steps(4); model.eval()
    actions, grips = model.predict_actions(full_sample)

`instant_policy.pyi` declares only __init__/set_num_demos/
set_num_diffusion_steps/predict_actions; deploy.py also calls
load_from_checkpoint and eval, so the stub is incomplete and deploy.py is
authoritative.

Three stages, as in the paper:

  sigma  within each local graph  (scene <-> gripper)
  phi    demonstration context    (demo grippers -> current gripper)
  psi    action denoising         (scene/gripper -> action, action <-> action)
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from ip_graph.diffusion import FlowScheduler, apply_flow
from ip_graph.encoders import SceneEncoder
from ip_graph.graphs import (
    NUM_GRIPPER_KEYPOINTS,
    build_action_nodes,
    edge_attr_from_positions,
    fully_connected_edges,
    nerf_encoding_dim,
    radius_edges,
)
from ip_graph.layers import HeteroTransformerStack
from ip_graph.types import (
    NUM_DEMOS,
    NUM_DIFFUSION_STEPS,
    NUM_POINTS,
    NUM_TRAJ_WAYPOINTS,
    PRED_HORIZON,
)


class GraphDiffusion(nn.Module):
    """In-context imitation policy over heterogeneous graphs.

    Args:
        history_len: **Extension A**. 1 reproduces the paper (Markovian: one
            current local graph). >1 keeps a sliding window of past local
            graphs joined by temporal edges.
    """

    def __init__(
        self,
        device: str = "cpu",
        hidden_dim: int = 1024,
        num_heads: int = 16,
        num_layers: int = 2,
        num_scene_nodes: int = 16,
        scene_feat_dim: int = 512,
        num_frequencies: int = 10,
        pred_horizon: int = PRED_HORIZON,
        history_len: int = 1,
    ) -> None:
        super().__init__()
        self.device_str = device
        self.hidden_dim = hidden_dim
        self.num_scene_nodes = num_scene_nodes
        self.num_frequencies = num_frequencies
        self.pred_horizon = pred_horizon
        self.history_len = history_len
        self._num_demos = NUM_DEMOS
        self._num_diffusion_steps = NUM_DIFFUSION_STEPS

        edge_dim = nerf_encoding_dim(3, num_frequencies)
        self.encoder = SceneEncoder(num_nodes=num_scene_nodes, out_channels=scene_feat_dim)

        # Node feature lifts into the transformer width.
        self.scene_proj = nn.Linear(scene_feat_dim, hidden_dim)
        # gripper: grip flag + a learned embedding per keypoint index
        self.gripper_embed = nn.Embedding(NUM_GRIPPER_KEYPOINTS, hidden_dim)
        self.grip_proj = nn.Linear(1, hidden_dim)
        # action: keypoint identity + diffusion timestep
        self.action_embed = nn.Embedding(NUM_GRIPPER_KEYPOINTS, hidden_dim)
        # Which future step an action node belongs to. Without this every
        # action node is identical - same canonical keypoints, same keypoint
        # embedding, same relative-position edges - so the T predicted actions
        # collapse to T copies of one action, and a per-step gripper command
        # cannot be represented at all. Found by the overfit test, where the
        # gripper loss would not fall below ~0.6.
        self.action_step_embed = nn.Embedding(pred_horizon, hidden_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )

        common = dict(hidden_dim=hidden_dim, num_heads=num_heads,
                      num_layers=num_layers, edge_dim=edge_dim)
        self.sigma = HeteroTransformerStack(
            node_types=["scene", "gripper"],
            edge_types=[("scene", "to", "gripper"),
                        ("gripper", "to", "scene"),
                        ("gripper", "to", "gripper")],
            **common,
        )
        # phi also carries the temporal edge type used by Extension A; it is
        # simply never populated when history_len == 1.
        self.phi = HeteroTransformerStack(
            node_types=["scene", "gripper"],
            edge_types=[("gripper", "ctx", "gripper"),
                        ("scene", "ctx", "gripper"),
                        ("gripper", "hist", "gripper")],
            **common,
        )
        self.psi = HeteroTransformerStack(
            node_types=["scene", "gripper", "action"],
            edge_types=[("gripper", "act", "action"),
                        ("scene", "act", "action"),
                        ("action", "act", "action")],
            **common,
        )

        # Per-node flow eps in R^7: 3 translation, 3 rotation, 1 gripper.
        self.flow_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 7)
        )
        self.scheduler = FlowScheduler()
        self.to(torch.device(device))

    # --- authors' public API -------------------------------------------------

    @classmethod
    def load_from_checkpoint(cls, checkpoint_path: str, device: str = "cpu",
                             strict: bool = True, map_location: Optional[str] = None,
                             **kwargs) -> "GraphDiffusion":
        """Restore from a plain state_dict (see configs/README.md for why)."""
        # The checkpoints written here are plain tensors and config, so they
        # load with weights_only=True, which cannot execute code. The authors' released
        # model.pt is a pickled object and needs the unsafe path - so that is a
        # deliberate fallback with a warning, not the default.
        try:
            payload = torch.load(checkpoint_path,
                                 map_location=map_location or device,
                                 weights_only=True)
        except Exception:
            import warnings

            warnings.warn(
                f"{checkpoint_path} is not a plain state_dict; loading it "
                "unpickles and therefore EXECUTES code from that file. Expected "
                "for the authors' released weights; unexpected for those written here.",
                RuntimeWarning, stacklevel=2)
            payload = torch.load(checkpoint_path,
                                 map_location=map_location or device,
                                 weights_only=False)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        config = payload.get("config", {}) if isinstance(payload, dict) else {}
        config.update(kwargs)
        model = cls(device=device, **config)
        model.load_state_dict(state, strict=strict)
        return model

    def set_num_demos(self, num_demos: int) -> None:
        self._num_demos = num_demos

    def set_num_diffusion_steps(self, num_diffusion_steps: int) -> None:
        self._num_diffusion_steps = num_diffusion_steps

    # --- graph assembly ------------------------------------------------------

    def _encode_local(self, pcd: Tensor, grip: float,
                      pose: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """One local graph's node features and positions.

        Args:
            pose: [4, 4] placing this timestep's gripper keypoints. Used for
                history steps, whose gripper sat somewhere else relative to
                now; None means the current frame (identity).
        """
        feats, pos, _ = self.encoder(pcd)
        dev = pcd.device
        kp_idx = torch.arange(NUM_GRIPPER_KEYPOINTS, device=dev)
        from ip_graph.graphs import GRIPPER_KEYPOINTS

        g_pos = GRIPPER_KEYPOINTS.to(dev)
        if pose is not None:
            g_pos = g_pos @ pose[:3, :3].transpose(-1, -2) + pose[:3, 3]
        g_feat = self.gripper_embed(kp_idx) + self.grip_proj(
            torch.full((NUM_GRIPPER_KEYPOINTS, 1), float(grip), device=dev)
        )
        return {"scene_x": self.scene_proj(feats), "scene_pos": pos,
                "gripper_x": g_feat, "gripper_pos": g_pos}

    def _edges(self, src_pos: Tensor, dst_pos: Tensor, radius: Optional[float],
               dense: bool = False) -> Tuple[Tensor, Tensor]:
        if dense:
            ei = fully_connected_edges(src_pos.shape[0], dst_pos.shape[0], src_pos.device)
        else:
            ei = radius_edges(src_pos, dst_pos, radius, max_num_neighbors=32)
        return ei, edge_attr_from_positions(src_pos, dst_pos, ei, self.num_frequencies)

    def denoise_step(
        self,
        live_pcd: Tensor,
        live_grip: float,
        demos: List[Dict[str, Tensor]],
        action_pos: Tensor,
        action_id: Tensor,
        timestep: float,
        history: Optional[List[Tuple[Tensor, float]]] = None,
        capture: Optional[Dict[str, dict]] = None,
        capture_nodes: Optional[dict] = None,
        drop_edge_types: Optional[set] = None,
    ) -> Tensor:
        """One pass of sigma -> phi -> psi. Returns per-action-node flow [n, 7].

        Args:
            capture: dict to receive attention weights, keyed by stage
                ("sigma"/"phi"/"psi"); see HeteroTransformerStack.forward.
            drop_edge_types: relations to disable, for inference-time ablation.
        """
        dev = live_pcd.device
        live = self._encode_local(live_pcd, live_grip)

        # --- sigma: local structure, current observation --------------------
        x = {"scene": live["scene_x"], "gripper": live["gripper_x"]}
        sp, gp = live["scene_pos"], live["gripper_pos"]
        ei, ea = {}, {}
        for et, a, b, r in (
            (("scene", "to", "gripper"), sp, gp, 0.25),
            (("gripper", "to", "scene"), gp, sp, 0.25),
            (("gripper", "to", "gripper"), gp, gp, None),
        ):
            ei[et], ea[et] = self._edges(a, b, r, dense=(r is None))
        x = self.sigma(x, ei, ea,
                       capture=None if capture is None else capture.setdefault("sigma", {}),
                       drop_edge_types=drop_edge_types)

        # --- phi: demonstration context -------------------------------------
        # Demo waypoint grippers and scene nodes are extra source nodes that
        # send into the current graph. They are appended to the node tensors so
        # one HeteroConv call covers both, which is what "in-context" means
        # here: no weights change, the demos are just more nodes.
        # Node layout for phi, in this order:
        #   [current] [demo waypoints ...] [history, oldest -> newest]
        # Demonstrations and history are both extra source nodes, but they
        # reach the current graph through *different* edge types, so attention
        # over "what the demonstrator did" and "what I just did" is learned
        # separately.
        n_cur_g = gp.shape[0]
        demo_g_x = [d["gripper_x"] for d in demos]
        demo_g_p = [d["gripper_pos"] for d in demos]
        demo_s_x = [d["scene_x"] for d in demos]
        demo_s_p = [d["scene_pos"] for d in demos]

        hist_g_x: List[Tensor] = []
        hist_g_p: List[Tensor] = []
        for item in history or []:
            h_pcd, h_grip = item[0], item[1]
            T_rel = item[2] if len(item) > 2 else None
            h = self._encode_local(h_pcd, h_grip, pose=T_rel)
            hist_g_x.append(h["gripper_x"])
            hist_g_p.append(h["gripper_pos"])
            demo_s_x.append(h["scene_x"])
            demo_s_p.append(h["scene_pos"])

        all_g_x = torch.cat([x["gripper"]] + demo_g_x + hist_g_x, dim=0)
        all_g_p = torch.cat([gp] + demo_g_p + hist_g_p, dim=0)
        all_s_x = torch.cat([x["scene"]] + demo_s_x, dim=0) if demo_s_x else x["scene"]
        all_s_p = torch.cat([sp] + demo_s_p, dim=0) if demo_s_p else sp

        if capture_nodes is not None:
            # Analysis-only, like `capture`: the phi node layout and the node
            # positions, so captured attention weights can be drawn on the
            # graph they were computed over. Kept in its own dict rather than
            # in `capture`, whose consumers iterate it as stage -> relation ->
            # layers and would choke on an entry of a different shape.
            capture_nodes.update(
                gripper_pos=all_g_p.detach().cpu(),
                scene_pos=all_s_p.detach().cpu(),
                n_cur_gripper=int(n_cur_g),
                demo_gripper_counts=[int(t_.shape[0]) for t_ in demo_g_x],
                hist_gripper_counts=[int(t_.shape[0]) for t_ in hist_g_x],
                # Scene nodes follow the same subgraph order as the gripper
                # nodes - current, then the demo waypoints, then the history
                # frames - but they are a separate node type with its own
                # count per subgraph, so the offsets cannot be derived from
                # the gripper counts.
                scene_counts=([int(sp.shape[0])]
                              + [int(t_.shape[0]) for t_ in demo_s_p]),
            )

        ctx_ei, ctx_ea = {}, {}
        n_demo_g = sum(t_.shape[0] for t_ in demo_g_x)
        if n_demo_g:
            src_g = torch.arange(n_cur_g, n_cur_g + n_demo_g, device=dev)
            dst_g = torch.arange(n_cur_g, device=dev)
            e = torch.stack([src_g.repeat_interleave(n_cur_g), dst_g.repeat(src_g.numel())])
            ctx_ei[("gripper", "ctx", "gripper")] = e
            ctx_ea[("gripper", "ctx", "gripper")] = edge_attr_from_positions(
                all_g_p, all_g_p, e, self.num_frequencies)

        # --- Extension A: temporal edges ------------------------------------
        if hist_g_p:
            from ip_graph.history import temporal_edges

            base = n_cur_g + n_demo_g
            counts = [t_.shape[0] for t_ in hist_g_p] + [n_cur_g]
            e_hist = temporal_edges(counts, device=dev)
            # temporal_edges indexes a concatenation that puts the current step
            # last; remap onto the real layout, where it is first.
            total_hist = sum(counts[:-1])
            src, dst = e_hist[0], e_hist[1]
            remap = lambda idx: torch.where(  # noqa: E731
                idx >= total_hist, idx - total_hist, idx + base)
            e_hist = torch.stack([remap(src), remap(dst)], dim=0)
            ctx_ei[("gripper", "hist", "gripper")] = e_hist
            ctx_ea[("gripper", "hist", "gripper")] = edge_attr_from_positions(
                all_g_p, all_g_p, e_hist, self.num_frequencies)

        phi_x = self.phi({"scene": all_s_x, "gripper": all_g_x}, ctx_ei, ctx_ea,
                         capture=None if capture is None else capture.setdefault("phi", {}),
                         drop_edge_types=drop_edge_types)
        x = {"scene": phi_x["scene"][: sp.shape[0]], "gripper": phi_x["gripper"][:n_cur_g]}

        # --- psi: action denoising ------------------------------------------
        t_feat = self.time_proj(torch.full((action_pos.shape[0], 1), float(timestep), device=dev))
        a_x = (
            self.action_embed(
                torch.arange(NUM_GRIPPER_KEYPOINTS, device=dev).repeat(
                    action_pos.shape[0] // NUM_GRIPPER_KEYPOINTS))
            + self.action_step_embed(action_id.clamp(max=self.pred_horizon - 1))
            + t_feat
        )
        pei, pea = {}, {}
        for et, a, b, r in (
            (("gripper", "act", "action"), gp, action_pos, None),
            (("scene", "act", "action"), sp, action_pos, 0.3),
            (("action", "act", "action"), action_pos, action_pos, None),
        ):
            pei[et], pea[et] = self._edges(a, b, r, dense=(r is None))
        out = self.psi({"scene": x["scene"], "gripper": x["gripper"], "action": a_x},
                       pei, pea,
                       capture=None if capture is None else capture.setdefault("psi", {}),
                       drop_edge_types=drop_edge_types)
        return self.flow_head(out["action"])

    # --- inference -----------------------------------------------------------

    @torch.no_grad()
    def predict_actions(self, full_sample: dict, capture: Optional[Dict] = None,
                        drop_edge_types: Optional[set] = None,
                        capture_nodes: Optional[dict] = None,
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """Denoise a trajectory of end-effector actions.

        Returns:
            actions: [T, 4, 4] **relative** EE transforms; next world pose is
                ``T_w_e @ actions[j]``.
            grips: [T, 1] in {-1, +1}; -1 close, +1 open.
        """
        dev = torch.device(self.device_str)
        from ip_graph.history import from_live_obs

        live = full_sample["live"]
        # A history window is just a longer live list, newest last - so the
        # extension stays wire-compatible with the released model's format.
        live_pcd, live_grip, history = from_live_obs(live, device=dev)
        history = history[-(self.history_len - 1):] if self.history_len > 1 else []

        demos = []
        for demo in full_sample["demos"][: self._num_demos]:
            for pcd, grip in zip(demo["obs"], demo["grips"]):
                demos.append(self._encode_local(
                    torch.as_tensor(np.asarray(pcd), dtype=torch.float32, device=dev),
                    float(np.asarray(grip).reshape(-1)[0]),
                ))

        action_pos, action_id = build_action_nodes(self.pred_horizon, device=dev)
        gripper_logit = torch.zeros(self.pred_horizon, device=dev)

        steps = self.scheduler.timesteps(self._num_diffusion_steps, device=dev)
        for t in steps:
            flow = self.denoise_step(
                live_pcd, live_grip, demos, action_pos, action_id,
                timestep=float(t) / self.scheduler.num_train_steps,
                history=history, capture=capture, capture_nodes=capture_nodes,
                drop_edge_types=drop_edge_types,
            )
            # Translation and rotation components are decoupled; both act on
            # keypoint positions, the SVD turns them back into one transform.
            delta = flow[:, :3] + flow[:, 3:6]
            T = apply_flow(action_pos, delta, action_id, self.pred_horizon)
            from ip_graph.diffusion import transform_points

            kp = action_pos.view(self.pred_horizon, NUM_GRIPPER_KEYPOINTS, 3)
            action_pos = transform_points(T, kp).reshape(-1, 3)
            gripper_logit = gripper_logit + flow[:, 6].view(
                self.pred_horizon, NUM_GRIPPER_KEYPOINTS).mean(dim=1)

        from ip_graph.graphs import GRIPPER_KEYPOINTS

        canonical = GRIPPER_KEYPOINTS.to(dev).unsqueeze(0).expand(self.pred_horizon, -1, -1)
        final = svd_to_actions(canonical, action_pos.view(self.pred_horizon, -1, 3))
        grips = torch.sign(gripper_logit).clamp(min=-1.0).unsqueeze(-1)
        grips[grips == 0] = 1.0
        return final.cpu().numpy(), grips.cpu().numpy()

    # --- training ------------------------------------------------------------

    def encode_demos(self, demos: List[dict], device) -> List[Dict[str, Tensor]]:
        """Encode every demonstration waypoint into a local graph."""
        out = []
        for demo in demos[: self._num_demos]:
            for pcd, grip in zip(demo["obs"], demo["grips"]):
                out.append(self._encode_local(
                    torch.as_tensor(np.asarray(pcd), dtype=torch.float32, device=device),
                    float(np.asarray(grip).reshape(-1)[0]),
                ))
        return out

    def compute_loss(
        self,
        full_sample: dict,
        gt_actions: Tensor,
        gt_grips: Optional[Tensor] = None,
        timestep: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
        grip_weight: float = 1.0,
        capture: Optional[Dict[str, dict]] = None,
        drop_edge_types: Optional[set] = None,
    ) -> Dict[str, Tensor]:
        """Flow-matching loss against the ground-truth action trajectory.

        The target is the *denoising direction*: where each noisy action
        keypoint has to move to land on the ground-truth one. This matches what
        inference does - predict a per-keypoint displacement, then project onto
        SE(3) by SVD - so the objective trains exactly the quantity that is
        used at rollout time.

        Args:
            full_sample: as for predict_actions.
            gt_actions: [T, 4, 4] ground-truth relative EE transforms.
            gt_grips: [T] in {-1, +1}, or None to skip the gripper term.
            timestep: fixed noise level in [0, 1]; None samples one uniformly,
                which is what training should do (the model must denoise from
                any level, not one).
        """
        from ip_graph.diffusion import random_se3, transform_points
        from ip_graph.graphs import GRIPPER_KEYPOINTS

        dev = torch.device(self.device_str)
        # Ground truth arrives from the dataset as CPU tensors while the model's
        # own constants live on the device. Moving them here rather than at the
        # call site means every caller - train.py, evaluate(), a notebook -
        # gets it right. CPU-only tests cannot catch this class of bug, so it
        # has to be handled where the tensors enter the model.
        gt_actions = torch.as_tensor(gt_actions, dtype=torch.float32, device=dev)
        if gt_grips is not None:
            gt_grips = torch.as_tensor(gt_grips, dtype=torch.float32, device=dev)
        live = full_sample["live"]
        from ip_graph.history import from_live_obs

        live_pcd, live_grip, history = from_live_obs(live, device=dev)
        history = history[-(self.history_len - 1):] if self.history_len > 1 else []
        demos = self.encode_demos(full_sample["demos"], dev)

        T = gt_actions.shape[0]
        kp = GRIPPER_KEYPOINTS.to(dev)
        target_kp = transform_points(gt_actions, kp.unsqueeze(0).expand(T, -1, -1))

        if timestep is None:
            timestep = float(torch.rand(1, generator=generator).item())
        # Noise scales with the timestep: at t=0 the action is already correct,
        # at t=1 it is maximally corrupted.
        noise = random_se3(T, max_angle=math.pi * timestep,
                           max_translation=0.1 * timestep, device=dev)
        noisy_kp = transform_points(noise, target_kp)

        action_pos = noisy_kp.reshape(-1, 3)
        action_id = torch.arange(T, device=dev).repeat_interleave(kp.shape[0])

        # capture/drop_edge_types are analysis-only passthroughs: both default
        # to None, so training behaviour is unchanged. They exist so the edge
        # ablation can be measured in the same units as the validation loss
        # the training run reported, rather than in some separate action-space
        # distance that would not be comparable to it.
        flow = self.denoise_step(live_pcd, live_grip, demos, action_pos,
                                 action_id, timestep=timestep, history=history,
                                 capture=capture, drop_edge_types=drop_edge_types)
        pred_delta = flow[:, :3] + flow[:, 3:6]
        target_delta = (target_kp - noisy_kp).reshape(-1, 3)

        flow_loss = torch.nn.functional.mse_loss(pred_delta, target_delta)
        losses = {"flow": flow_loss}

        if gt_grips is not None:
            grip_logit = flow[:, 6].view(T, kp.shape[0]).mean(dim=1)
            losses["grip"] = torch.nn.functional.mse_loss(grip_logit, gt_grips)
        # Equal weighting. At 0.1 the gripper term's gradient was too small to
        # learn the +-1 targets in any reasonable number of steps, while the
        # flow term converged in ~20 - measured in the overfit run, not guessed.
        losses["loss"] = losses["flow"] + grip_weight * losses.get(
            "grip", torch.zeros((), device=dev))
        return losses

    def forward(self, full_sample: dict, gt_actions: Tensor,
                gt_grips: Optional[Tensor] = None, **kwargs):  # type: ignore[override]
        return self.compute_loss(full_sample, gt_actions, gt_grips, **kwargs)


def svd_to_actions(canonical: Tensor, moved: Tensor) -> Tensor:
    """[T, K, 3] canonical and moved keypoints -> [T, 4, 4] transforms."""
    from ip_graph.diffusion import svd_align

    return svd_align(canonical, moved)
