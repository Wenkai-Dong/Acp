# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlCNNModelCfg

from acp.rsl_rl.planner_cfg import RslRlPlannerCfg
from acp.rsl_rl.rl_cfg import RslRlAcpPpoAlgorithmCfg

NUM_STEPS_PER_ENV = 24


@configclass
class G1CoTrainingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    init_at_random_ep_len = False
    clip_actions = 20.0
    check_for_nan = False
    num_steps_per_env = NUM_STEPS_PER_ENV
    max_iterations = 50000
    save_interval = 250
    experiment_name = "co_training"
    obs_groups = {
        "actor": ["actor_prop_his", "actor_map", "actor_contact", "actor_goal"],
        "critic": ["critic_prop", "critic_map", "critic_ref_kin"],
        "planner": ["actor_prop_his", "actor_goal", "planner_map"]
    }
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlAcpPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        planner_cfg=RslRlPlannerCfg(
            model=RslRlCNNModelCfg(
                class_name="acp.rsl_rl.extensions.learned_contact:ContactPlannerModel",
                hidden_dims=[512, 512, 512],
                activation="relu",
                obs_normalization=True,
                cnn_cfg=RslRlCNNModelCfg.CNNCfg(
                    output_channels=[16, 48],
                    kernel_size=5,
                    stride=1,
                    dilation=1,
                    padding="zeros",
                    norm="none",
                    activation="elu",
                    flatten=False,
                ),
            ),
            planner_learning_rate=1e-4,
            affordance_loss_coef=1.0,
            occupancy_loss_coef=1.0,
            gaussian_target_bandwidth=0.1,
            planner_updates_per_ppo_iteration=10,
            replay_samples_per_optimizer_update=4096,
            gradient_accumulation_sub_batches=8,
            minimum_replay_entries_before_updating=1000,
            contact_occupancy_threshold=0.5,
            decoder_k=1,
            hindsight_labeling_storage_cfg=RslRlPlannerCfg.HindsightLabelingStorageCfg(
                vertical_contact_force_threshold=1.0,
                minimum_contact_segment_duration=10,
                contact_lookahead_horizon=75,
                target_footprint_in_body_yaw_coordinates=[[-0.8, 0.8], [-0.5, 0.5]],
                maximum_recorded_steps_per_episode=500,
                # goal_reaching_replay_truncation_distance=0.2,
                # minimum_distance_used_for_quality_normalization=0.5,
            ),
        ),
    )
