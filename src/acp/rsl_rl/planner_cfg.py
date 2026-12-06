# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlCNNModelCfg


@configclass
class RslRlPlannerCfg:

    class_name: str = "acp.rsl_rl.extensions.learned_contact:LearnedContacts"

    model: RslRlCNNModelCfg = MISSING

    planner_learning_rate: float = MISSING

    affordance_loss_coef: float = MISSING

    occupancy_loss_coef: float = MISSING

    gaussian_target_bandwidth: float = MISSING

    planner_updates_per_ppo_iteration: int = MISSING

    replay_samples_per_optimizer_update: int = MISSING

    gradient_accumulation_sub_batches: int = MISSING

    minimum_replay_entries_before_updating: int = MISSING

    contact_occupancy_threshold: float = MISSING

    decoder_k: int = 1

    hindsight_labeling_storage_cfg: HindsightLabelingStorageCfg | None = None

    @configclass
    class HindsightLabelingStorageCfg:

        vertical_contact_force_threshold: float = MISSING

        minimum_contact_segment_duration: int = MISSING

        contact_lookahead_horizon: int = MISSING

        target_footprint_in_body_yaw_coordinates: list[list[float]] =MISSING

        maximum_recorded_steps_per_episode: int = 500

        # goal_reaching_replay_truncation_distance: float = MISSING
        #
        # minimum_distance_used_for_quality_normalization: float = MISSING



