# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for the velocity-tracking locomotion environments on rough terrain."""

import math
from dataclasses import MISSING

import instinctlab.envs.mdp as instinct_mdp
from instinctlab.envs.manager_based_rl_env_cfg import InstinctLabRLEnvCfg
from instinctlab.monitors import MonitorTermCfg as MonitorTerm
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg
from instinctlab.terrains.terrain_importer_cfg import TerrainImporterCfg
from instinctlab.terrains.trimesh import MotionMatchedTerrainCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg

# from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, RecorderManagerBaseCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.physics import PhysxAutoCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg

# from isaaclab.terrains import TerrainImporterCfg
# from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import (
    KaminoPADMMSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
)
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg

from acp.envs import mdp
from acp.envs.mdp import ContactRecorderManagerCfg
from acp.utils.noise import ContactLabelUniformNoiseCfg as ContactLabelUnoise
from acp.utils.noise import GoalRotUniformNoiseCfg as GoalRotUnoise
from acp.utils.noise import ExteroceptionGaussianNoiseCfg as ExteroceptionGanoise
from acp.tasks.pre_training.controller_env_cfg import ControllerEnvCfg, EventsCfg, RewardsCfg, ObservationsCfg, MySceneCfg
from acp.tasks.co_training.config.g1.agents.rsl_rl_ppo_cfg import NUM_STEPS_PER_ENV

LINK_OF_CONTACTS=[
    "pelvis",
    "left_knee_link", "right_knee_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_elbow_link", "right_elbow_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]


##
# Scene definition
##


@configclass
class Stage2MySceneCfg(MySceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    planner_height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        ray_cast_drift_range={"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
    )
    pelvis = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
        track_pose=True,
    )
    left_knee_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_knee_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    right_knee_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_knee_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    left_ankle_roll_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    right_ankle_roll_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    left_elbow_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_elbow_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    right_elbow_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_elbow_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    left_wrist_yaw_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_wrist_yaw_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )
    right_wrist_yaw_link = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_wrist_yaw_link",
        track_contact_points=True,
        max_contact_data_count_per_prim=64,
        history_length=4,
        filter_prim_paths_expr=["/World/ground/terrain/mesh"],
    )


##
# MDP settings
##


@configclass
class Stage2ObservationsCfg(ObservationsCfg):

    @configclass
    class PlannerMapObsCfg(ObsGroup):

        # observation terms (order preserved)
        height_scan = ObsTerm(
            func=mdp.elevation_map,
            params={"sensor_cfg": SceneEntityCfg("planner_height_scanner"), "size":(11, 17)},
            noise=ExteroceptionGanoise(mean=0.0, std=0.03),
            delay_min_lag=2,
            delay_max_lag=5,
            clip=(-1.5, 1.5),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    planner_map: PlannerMapObsCfg = PlannerMapObsCfg()

    @configclass
    class HindsightContactLabelingCfg(ObsGroup):

        # observation terms (order preserved)
        contact_force_z = ObsTerm(
            func=mdp.contact_force_z,
            params={"sensor_list": LINK_OF_CONTACTS},
        )
        contact_pos_w = ObsTerm(
            func=mdp.contact_pos_w,
            params={"sensor_list": LINK_OF_CONTACTS},
        )
        sensor_pose_w = ObsTerm(
            func=mdp.sensor_pose_w,
            params={"sensor_cfg": SceneEntityCfg("pelvis")},
        )
        clip_progress = ObsTerm(func=mdp.clip_progress)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    hindsight_contact_labeling: HindsightContactLabelingCfg = HindsightContactLabelingCfg()


@configclass
class Stage2RewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    # -- Task
    track_planned_contact = RewTerm(
        func=mdp.track_planned_contact,
        weight=1.5,
        params={"sigma_c": 1.0},
    )


@configclass
class Stage2CurriculumCfg:
    """Curriculum terms for the MDP."""

    contact_reward_annealing = CurrTerm(
        func=mdp.contact_reward_annealing,
        params={
            "iter_offset": 0,
            "num_steps_per_env": NUM_STEPS_PER_ENV,
            "u_rew": 3000,
            "u_obs": 1000,
            "n_ann": 4000,
        },
    )


##
# Environment configuration
##


@configclass
class PlannerEnvCfg(ControllerEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: Stage2MySceneCfg = Stage2MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: Stage2ObservationsCfg = Stage2ObservationsCfg()
    # MDP settings
    rewards: Stage2RewardsCfg = Stage2RewardsCfg()
    curriculum: Stage2CurriculumCfg = Stage2CurriculumCfg()
    # Monitor Settings

    # Recorders Settings


    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 13.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        # terminal
        self.terminations.out_of_border.time_out = False

    def play_mode(self):
        """Play-mode overrides shared by the velocity-tracking environments."""
        super().play_mode()