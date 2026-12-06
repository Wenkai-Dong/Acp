# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from typing import Any, NoReturn

from rsl_rl.env import VecEnv
from rsl_rl.modules import MLP, EmpiricalDiscountedVariationNormalization, EmpiricalNormalization, CNN, HiddenState
from rsl_rl.utils import resolve_class, unpad_trajectories
from torch import Tensor

from ..planner_cfg import RslRlPlannerCfg
from ..storage import ContactReplayBuffer


class LearnedContacts:

    def __init__(
        self,
        env: VecEnv,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        model: dict,
        affordance_loss_coef: float,
        occupancy_loss_coef: float,
        gaussian_target_bandwidth: float,
        minimum_replay_entries_before_updating: int,
        contact_occupancy_threshold: float,
        decoder_k: int,
        hindsight_labeling_storage_cfg: RslRlPlannerCfg.HindsightLabelingStorageCfg,
        device: str = "cpu",
    ) -> None:
        self.affordance_loss_coef = affordance_loss_coef
        self.occupancy_loss_coef = occupancy_loss_coef
        self.gaussian_target_bandwidth = gaussian_target_bandwidth
        self.device = device

        self.env = env.unwrapped
        self.contact_plans = self.env.command_manager.get_term("link_contact_pos_ref_command").contact_plans
        self.motion_reference = self.env.scene["motion_reference"]

        model_class, model_cfg = resolve_class(model)
        self.planner_model = model_class(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            contact_occupancy_threshold,
            decoder_k,
            **model_cfg,
        ).to(device)
        print(f"Planner Model: {self.planner_model}")
        self.model_forward = self.planner_model

        # Add contact storage
        self.contact_recorder = ContactReplayBuffer.Recorder(
            obs,
            self.planner_model.obs_groups,
            self.planner_model.obs_groups_2d,
            self.env.num_envs,
            max_episode_length=hindsight_labeling_storage_cfg.pop("maximum_recorded_steps_per_episode"),
            device=device,
        )
        self.contact_storage = ContactReplayBuffer(
            self.motion_reference.motion_buffers["ContactMotion"].motion_type_to_clips,
            capacity=10_000_000,
            max_memory_fraction=0.6,
            minimum_replay_entries_before_updating=minimum_replay_entries_before_updating,
            **hindsight_labeling_storage_cfg,
            device=device,
        )

    def act(self, obs: TensorDict) -> None:
        contact_plans, _, _ = self.model_forward(obs) # (N, 9, 3)
        self.contact_recorder.add_obs(obs, self.motion_reference)

        use_planner = torch.rand(contact_plans.shape[0], device=contact_plans.device) < self.env.eta_obs    # (N, )
        obs["actor_contact"] = torch.where(
            use_planner[:, None], contact_plans.flatten(1), obs["actor_contact"]
        )
        self.contact_plans.copy_(contact_plans)

    def compute_loss(self, batch: ContactReplayBuffer.Batch, use_mixed_precision):
        # Optionally use mixed precision for the forward pass and loss computation
        with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type, enabled=use_mixed_precision, dtype=torch.bfloat16
        ):
            _, contact_occupancy, weights = self.model_forward(batch.observations)


        with torch.no_grad():
            h = self.planner_model.get_map_scans(batch.observations).flatten(2).permute(0, 2, 1).unsqueeze(1)   # (B, 1, 187, 3)
            p_star = batch.link_contact_pos.float().unsqueeze(2)    # (B, 9, 1, 3)
            p_i_star = torch.softmax(
                -((h - p_star) ** 2).sum(dim=-1) / (2.0 * self.gaussian_target_bandwidth ** 2), dim=-1
            )

        c_star = batch.link_contact_flags.float()   # (B, 9)
        alpha = weights.float() # (B, 9, 187)
        c_hat = contact_occupancy.float()   # (B, 9)

        affordance_loss = -(c_star * (p_i_star * torch.log(alpha.clamp(min=1e-8))).sum(dim=-1)).sum() / c_star.sum().clamp(min=1.0)
        occupancy_loss = nn.functional.binary_cross_entropy(
            c_hat.clamp(1e-6, 1.0 - 1e-6), c_star
        )

        loss_planner = self.affordance_loss_coef * affordance_loss + self.occupancy_loss_coef * occupancy_loss

        return loss_planner, affordance_loss.detach(), occupancy_loss.detach()

class ContactPlannerModel(nn.Module):

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        num_outputs: int,
        contact_occupancy_threshold: float,
        decoder_k: int,
        activation: str = "elu",
        obs_normalization: bool = False,
        hidden_dims: list[int] = [512, 256, 128],
        cnn_cfg: dict[str, dict] | dict[str, Any] | None = None,
        distribution_cfg: dict | None = None,
    ) -> None:
        # Initialize parent class
        super().__init__()
        self.contact_occupancy_threshold = contact_occupancy_threshold
        self.decoder_k = decoder_k

        # Resolve observation groups and dimensions
        self.obs_groups, self.obs_dim = self._get_obs_dim(obs, obs_groups, obs_set)

        # Observation normalization
        self.obs_normalization = obs_normalization
        if obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(self.obs_dim)
        else:
            self.obs_normalizer = torch.nn.Identity()

        # Create height_map_encoder for each 2D observation
        self.height_map_encoder = CNN(input_dim=self.obs_dims_2d[0], input_channels=self.obs_channels_2d[0] - 2,
                                      **cnn_cfg)

        self.terrain_point_embedding = nn.Sequential(
            nn.Linear(3, 16),
            nn.ELU(),
        )
        self.terrain_feature_projection = nn.Linear(64, 96)
        self.terrain_context_encoder = MLP(96, 64, (64,), activation=activation)
        self.proprioception_goal_context_encoder = MLP(
            self.obs_dim + 64, 96, (128, 128), activation="relu"
        )
        self.body_embeddings = nn.Parameter(torch.randn(num_outputs, 96))
        self.fiLm_parameter_generator = MLP(96, 192, (64,), activation=activation)
        self.cross_attention = nn.MultiheadAttention(embed_dim=96, num_heads=32, bias=True, batch_first=True)

        self.contact_occupancy_head = nn.Sequential(
            MLP(160, 1, hidden_dims, activation=activation),
            nn.Sigmoid()
        )

        self.register_buffer("grid_xy", obs[self.obs_groups_2d[0]][0:1, :2].clone()) # (N, 1, 11, 17)

    def forward(
        self,
        obs: TensorDict,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> tuple[Tensor, Any | Tensor, Any | Tensor]:
        # If observations are padded for recurrent training but the model is non-recurrent, unpad the observations
        obs = unpad_trajectories(obs, masks) if masks is not None and not self.is_recurrent else obs
        proprio_goal = self.get_latent(obs, masks, hidden_state)
        map_scans = self.get_map_scans(obs)  # (N, 3, 11, 17)
        height_map = self.height_map_encoder(map_scans[:, 2:3]).flatten(2).permute(0, 2, 1)  # (N, 187, 48)
        terrain_point = self.terrain_point_embedding(map_scans.flatten(2).permute(0, 2, 1))  # (N, 187, 16)
        map_features = self.terrain_feature_projection(
            torch.cat([height_map, terrain_point], dim=-1))  # (N, 187, 96)
        terrain_context = self.terrain_context_encoder(map_features).max(dim=1).values  # (N, 64)
        # Select and concatenate observations
        proprio_goal_terrain_context = torch.cat([proprio_goal, terrain_context], dim=-1)  # (N, 375+3+64)
        proprioception_goal_context = self.proprioception_goal_context_encoder(
            proprio_goal_terrain_context).unsqueeze(1)  # (N, 1, 96)
        gamma, beta = self.fiLm_parameter_generator(self.body_embeddings).unsqueeze(0).chunk(2,
                                                                                             dim=-1)  # (1, num_outputs, 96), (1, num_outputs, 96)
        query = proprioception_goal_context * gamma + beta  # (N, num_outputs, 96)
        map_encoding, weights = self.cross_attention(query, map_features, map_features, need_weights=True)
        contact_occupancy = self.contact_occupancy_head(
            torch.cat([map_encoding, terrain_context.unsqueeze(1).expand(-1, query.shape[1], -1)], dim=-1)
        ).squeeze(-1)
        contact_plans = self._compute_contact_plans(contact_occupancy, weights, map_scans)

        return contact_plans, contact_occupancy, weights

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        # Select and concatenate observations
        latent = torch.cat([obs[obs_group] for obs_group in self.obs_groups], dim=-1)
        # Normalize observations
        latent = self.obs_normalizer(latent)
        return latent

    def get_map_scans(self, obs: TensorDict) -> torch.Tensor:
        map_scans = torch.cat([obs[obs_group] for obs_group in self.obs_groups_2d], dim=-1)  # (N, 1, 11, 17)
        if map_scans.shape[1] ==1:
            xy = self.grid_xy.expand(map_scans.shape[0], -1, -1, -1)
            map_scans = torch.cat([xy, map_scans], dim=1)
        return map_scans

    @torch.no_grad()
    def _compute_contact_plans(self, contact_occupancy, weights, map_scans) -> torch.Tensor:
        map_scans = map_scans.flatten(2).permute(0, 2, 1).unsqueeze(1).expand(-1, weights.shape[1], -1,
                                                                              -1)  # (N, num_outputs, 187, 3)
        w_top, idx = torch.topk(weights, k=self.decoder_k, dim=-1)  # (N，num_outputs, top_k), (N, num_outputs, top_k)
        w_top = w_top / w_top.sum(dim=-1, keepdim=True)  # (N, num_outputs, top_k)
        map_scans_top = torch.gather(map_scans, 2,
                                     idx.unsqueeze(-1).expand(-1, -1, -1, 3))  # (N, num_outputs, top_k, 3)
        contact_plans = (w_top.unsqueeze(-1) * map_scans_top).sum(dim=2)
        return contact_plans * (contact_occupancy > self.contact_occupancy_threshold).unsqueeze(-1)

    def update_normalization(self, obs: TensorDict) -> None:
        """Update state-normalization statistics from observations."""
        if self.obs_normalization and self.obs_groups:
            # Select and concatenate observations
            obs_list = [obs[obs_group] for obs_group in self.obs_groups]
            mlp_obs = torch.cat(obs_list, dim=-1)
            # Update the normalizer parameters
            self.obs_normalizer.update(mlp_obs)  # type: ignore

    def _get_obs_dim(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str) -> tuple[
        list[str], int]:
        """Select active observation groups and compute observation dimension."""
        active_obs_groups = obs_groups[obs_set]
        obs_dim_1d = 0
        obs_groups_1d = []
        obs_dims_2d = []
        obs_channels_2d = []
        obs_groups_2d = []
        obs_dims_his = []
        obs_channels_his = []
        obs_groups_his = []

        # Iterate through active observation groups and separate 1D and 2D observations
        for obs_group in active_obs_groups:
            if len(obs[obs_group].shape) == 4:  # B, C, H, W
                obs_groups_2d.append(obs_group)
                obs_dims_2d.append(obs[obs_group].shape[2:4])
                obs_channels_2d.append(obs[obs_group].shape[1])
            elif len(obs[obs_group].shape) == 2:  # B, C
                obs_groups_1d.append(obs_group)
                obs_dim_1d += obs[obs_group].shape[-1]
            elif len(obs[obs_group].shape) == 3:  # B, H, C
                obs_groups_his.append(obs_group)
                obs_dims_his.append(obs[obs_group].shape[-1])
                obs_channels_his.append(obs[obs_group].shape[1])
            else:
                raise ValueError(f"Invalid observation shape for {obs_group}: {obs[obs_group].shape}")

        if not obs_groups_2d:
            raise ValueError("No 2D observations are provided. If this is intentional, use the MLP model instead.")

        # Store active 2D observation groups and dimensions directly as attributes
        self.obs_dims_2d = obs_dims_2d
        self.obs_channels_2d = obs_channels_2d
        self.obs_groups_2d = obs_groups_2d
        # Store active history observation groups and dimensions directly as attributes
        self.obs_dims_his = obs_dims_his
        self.obs_channels_his = obs_channels_his
        self.obs_groups_his = obs_groups_his
        # Return active 1D observation groups and dimension for parent class
        return obs_groups_1d, obs_dim_1d