# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import RandomNetworkDistillation, Symmetry, resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import (
    compile_model,
    reduce_gradients_in_buckets,
    resolve_class,
    resolve_obs_groups,
    resolve_optimizer,
)

from ..extensions import LearnedContacts
from ..planner_cfg import RslRlPlannerCfg

class AcpPPO(PPO):
    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        planner_cfg: RslRlPlannerCfg | None = None,
        **kwargs,
    ) -> None:
        self.learned_contacts: LearnedContacts | None = None
        self.planner_optimizer: torch.optim.Adam | None = None
        super().__init__(actor, critic, storage, **kwargs)

    def act(self, obs: TensorDict) -> torch.Tensor:
        # Compute the planner
        self.learned_contacts.act(obs)
        return super().act(obs)

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        step_dict = super().process_env_step(obs, rewards, dones, extras)
        # Record the recorder
        self.learned_contacts.contact_storage.add_recorder(self.learned_contacts.contact_recorder, extras["time_outs"])

        self.learned_contacts.contact_recorder.reset(dones.nonzero(as_tuple=False).squeeze(-1))

        return step_dict

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        loss_dict, stats_dict = super().update()

        if self.learned_contacts.contact_storage.size >= self.minimum_replay_entries_before_updating:
            # Planner loss
            mean_planner_loss = 0.0
            mean_affordance_loss = 0.0
            mean_occupancy_loss = 0.0

            for i in range(self.planner_updates_per_ppo_iteration):
                self.planner_optimizer.zero_grad()
                for j in range(self.gradient_accumulation_sub_batches):
                    batch = self._sample_batch()
                    loss_planner, affordance_loss, occupancy_loss = self.learned_contacts.compute_loss(
                        batch, self.use_mixed_precision
                    )

                    (loss_planner / self.gradient_accumulation_sub_batches).backward()

                    mean_planner_loss += loss_planner.item()
                    mean_affordance_loss += affordance_loss.item()
                    mean_occupancy_loss += occupancy_loss.item()

                nn.utils.clip_grad_norm_(self.learned_contacts.planner_model.parameters(), self.max_grad_norm)
                self.planner_optimizer.step()

            # Divide the losses by the number of updates
            num_sub_batches = self.planner_updates_per_ppo_iteration * self.gradient_accumulation_sub_batches

            loss_dict["planner"] = mean_planner_loss / num_sub_batches
            loss_dict["affordance"] = mean_affordance_loss / num_sub_batches
            loss_dict["occupancy"] = mean_occupancy_loss / num_sub_batches

        obs = self.storage.observations.flatten(0, 1)
        self.learned_contacts.planner_model.update_normalization(obs)  # type: ignore

        return loss_dict, stats_dict

    def _sample_batch(self):
        # Accumulate discounted rewards over valid replay transitions
        batch = self.learned_contacts.contact_storage.sample(self.batch_size)

        # Apply symmetry data augmentation if enabled
        if self.symmetry is not None and self.symmetry.use_data_augmentation:
            # Apply the same augmentation to current and next observations
            augment = self.symmetry.data_augmentation_func
            batch.observations, batch.link_contact_pos, batch.link_contact_flags = augment(
                env=self.symmetry.env,
                obs=batch.observations,
                link_contact_pos=batch.link_contact_pos,
                link_contact_flags=batch.link_contact_flags,
            )
            # Repeat scalar targets to match the augmented observations and actions
            num_aug = batch.link_contact_flags.shape[0] // self.batch_size

        return batch

    def train_mode(self) -> None:
        super().train_mode()
        self.learned_contacts.planner_model.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        self.learned_contacts.planner_model.eval()

    def save(self) -> dict:
        saved_dict = super().save()
        saved_dict["planner_state_dict"] = self.learned_contacts.planner_model.state_dict()
        saved_dict["planner_optimizer_state_dict"] = self.planner_optimizer.state_dict()
        return saved_dict

    def get_default_load_cfg(self) -> dict:
        load_cfg = super().get_default_load_cfg()
        load_cfg["planner"] = True
        return load_cfg

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        # 情况 1：从第一阶段 checkpoint 启动第二阶段（还没有 Planner 权重，轮数从 0 开始）
        if "planner_state_dict" not in loaded_dict:
            self._raw_actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
            self._raw_critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
            return False

        # 情况 2：第二阶段自身的 checkpoint 断点续训
        if load_cfg is None:
            load_cfg = self.get_default_load_cfg()

        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("planner"):
            self.learned_contacts.planner_model.load_state_dict(loaded_dict["planner_state_dict"], strict=strict)
        if load_cfg.get("optimizer"):
            self.planner_optimizer.load_state_dict(loaded_dict["planner_optimizer_state_dict"])
        return load_iteration

    # TODO: play模式
    def get_policy(self) -> MLPModel:
        return super().get_policy()

    def compile(self, mode: str | None = None) -> None:
        super().compile(mode)
        if self.learned_contacts is not None:
            self.learned_contacts.model_forward = compile_model(self.learned_contacts.planner_model, mode)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> PPO:
        alg = PPO.construct_algorithm(obs, env, cfg, device)

        planner_class, planner_cfg = resolve_class(cfg["algorithm"]["planner_cfg"])

        planner_learning_rate = planner_cfg.pop("planner_learning_rate")
        alg.planner_updates_per_ppo_iteration = planner_cfg.pop("planner_updates_per_ppo_iteration")
        alg.minimum_replay_entries_before_updating = planner_cfg["minimum_replay_entries_before_updating"]
        alg.gradient_accumulation_sub_batches = planner_cfg.pop("gradient_accumulation_sub_batches")
        alg.batch_size = planner_cfg.pop("replay_samples_per_optimizer_update") // alg.gradient_accumulation_sub_batches

        # Initialize the planner
        alg.learned_contacts = planner_class(
            env=env,
            obs=obs,
            obs_groups=cfg["obs_groups"],
            obs_set="planner",
            output_dim=9,
            device = device,
            **planner_cfg,
        )

        # Create the optimizer
        alg.planner_optimizer = resolve_optimizer(cfg["algorithm"]["optimizer"])(
            alg.learned_contacts.planner_model.parameters(), lr=planner_learning_rate
        )  # type: ignore

        # Compile the algorithm's models if requested
        alg.compile(cfg.get("torch_compile_mode"))

        return alg