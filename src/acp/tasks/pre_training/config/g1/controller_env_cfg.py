# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Unitree G1 velocity-tracking environment on rough terrain."""

import os

from instinctlab.monitors import MonitorTermCfg as MonitorTerm
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinctlab.motion_reference.utils import motion_interpolate_bilinear
from instinctlab.tasks.utils.backends import backend_preset
from instinctlab.utils.config import set_cfg_joint_order

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from acp.assets import ACP_ASSETS_DIR
from acp.assets.robots.unitree import UNITREE_G1_29DOF_MIMIC_CFG, G1_REFERENCE_CFG, UNITREE_G1_29DOF_MIMIC_ACTION_SCALE
from acp.motion_reference import ContactReferenceManagerCfg
from acp.motion_reference.motion_files.contact_motion_cfg import ContactMotionCfg as ContactMotionCfgBase

from ...controller_env_cfg import (
    ControllerEnvCfg,
)

G1_CFG = UNITREE_G1_29DOF_MIMIC_CFG

MOTION_FOLDER = f"{ACP_ASSETS_DIR}/motion_data"


@configclass
class ContactMotionCfg(ContactMotionCfgBase):
    path = os.path.expanduser(MOTION_FOLDER)
    metadata_yaml = os.path.expanduser(f"{MOTION_FOLDER}/metadata.yaml")
    max_origins_per_motion = 49
    use_csi = True
    init_start_phase = 0.9
    ensure_link_below_zero_ground = False
    motion_start_from_middle_range = [0.0, 0.0]
    motion_start_height_offset = 0.0
    motion_bin_length_s = None
    buffer_device = "output_device"
    motion_interpolate_func = motion_interpolate_bilinear
    velocity_estimation_method = "frontbackward"
    env_starting_stub_sampling_strategy = "independent"


@configclass
class AMASSMotionCfg(AmassMotionCfgBase):
    path = os.path.expanduser(MOTION_FOLDER)
    filtered_motion_selection_filepath = None
    ensure_link_below_zero_ground = False
    motion_start_from_middle_range = [0.0, 0.0]
    motion_start_height_offset = 0.0
    motion_bin_length_s = 1.0
    buffer_device = "output_device"
    motion_interpolate_func = motion_interpolate_bilinear
    velocity_estimation_method = "frontbackward"
    env_starting_stub_sampling_strategy = "concat_motion_bins"


motion_reference_cfg = ContactReferenceManagerCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    robot_model_path=G1_CFG.spawn.asset_path,
    reference_prim_path="/World/envs/env_[^/]+/RobotReference",
    link_of_interests=[
        "pelvis",
        "left_knee_link", "right_knee_link",
        "left_ankle_roll_link", "right_ankle_roll_link",
        "left_elbow_link", "right_elbow_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link",
        "torso_link",
        "left_hip_roll_link", "right_hip_roll_link",
        "left_shoulder_roll_link", "right_shoulder_roll_link"
    ],
    link_of_contacts=[
        "pelvis",
        "left_knee_link", "right_knee_link",
        "left_ankle_roll_link", "right_ankle_roll_link",
        "left_elbow_link", "right_elbow_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link",
    ],
    symmetric_augmentation_link_mapping=None,
    symmetric_augmentation_joint_mapping=None,
    symmetric_augmentation_joint_reverse_buf=None,
    symmetric_augmentation_joint_names=list(G1_CFG.joint_sdk_names),
    frame_interval_s=0.0,
    update_period=0.02,
    num_frames=1,
    data_start_from="current_time",
    # set the robot_reference directly at where they are in the scene
    # DO NOT FORGET to change this when in actual training
    visualizing_robot_offset=(2.0, 0.0, 0.0),
    visualizing_robot_from="reference_frame",
    visualizing_marker_types=["relative_links", "links"],
    contact_visualizing_marker_types=["link_contact_pos_w"],
    motion_buffers={
        "ContactMotion": ContactMotionCfg(),
    },
    mp_split_method="None",
)


@configclass
class G1ControllerEnvCfg(ControllerEnvCfg):
    """Configuration for the Unitree G1 velocity-tracking environment on rough terrain."""

    def __post_init__(self):
        super().__post_init__()

        # scene
        self.scene.robot = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.motion_reference = motion_reference_cfg
        self.events.reset_robot.params["position_offset"] = backend_preset([0.0, 0.0, 0.0], newton=[0.0, 0.0, 0.0])
        # actions
        action_joint_order = list(G1_CFG.joint_sdk_names)
        set_cfg_joint_order(self.actions.joint_pos, action_joint_order)
        self.actions.joint_pos.scale = UNITREE_G1_29DOF_MIMIC_ACTION_SCALE
        # observations
        self.observations.actor_prop_his.joint_pos.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.observations.actor_prop_his.joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.observations.critic_prop.joint_pos.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.observations.critic_prop.joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.observations.critic_ref_kin.ref_joint_pos_rel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("motion_reference"), action_joint_order
        )
        self.observations.critic_ref_kin.ref_joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("motion_reference"), action_joint_order
        )
        # rewards
        self.rewards.track_joint_pos.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.rewards.track_joint_vel.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.rewards.joint_torque.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.rewards.torque_limits.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.rewards.dof_pos_limits.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        self.rewards.dof_vel_limits.params["asset_cfg"] = set_cfg_joint_order(
            SceneEntityCfg("robot"), action_joint_order
        )
        # motion_reference
        MOTION_NAME = list(self.scene.motion_reference.motion_buffers.keys())[0]
        self.scene.motion_reference.motion_buffers[MOTION_NAME].metadata_yaml = os.path.join(
            self.scene.motion_reference.motion_buffers[MOTION_NAME].path, "metadata.yaml"
        )
        PLANE_TERRAIN = False
        if PLANE_TERRAIN:
            self.scene.motion_reference.motion_buffers.pop(MOTION_NAME)
            self.scene.motion_reference.motion_buffers["AMASSMotion"] = AMASSMotionCfg()
            self.scene.terrain.terrain_type = "plane"
            self.scene.terrain.terrain_generator = None
        else:
            self.scene.terrain.terrain_generator.sub_terrains["motion_matched"].path = (
                self.scene.motion_reference.motion_buffers[MOTION_NAME].path
            )
            self.scene.terrain.terrain_generator.sub_terrains["motion_matched"].metadata_yaml = os.path.join(
                self.scene.motion_reference.motion_buffers[MOTION_NAME].path, "metadata.yaml"
            )

    def play_mode(self):
        """Play-mode overrides shared by the velocity-tracking environments."""
        super().play_mode()
        self.scene.motion_reference.debug_vis = True
        self.scene.robot_reference = G1_REFERENCE_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotReference")
        self.curriculum.beyond_adaptive_sampling = None

        # deactivate adaptive sampling and start from the 0.0s of the motion
        MOTION_NAME = list(self.scene.motion_reference.motion_buffers.keys())[0]
        self.scene.motion_reference.motion_buffers[MOTION_NAME].use_csi = False
        self.scene.motion_reference.motion_buffers[MOTION_NAME].motion_start_from_middle_range = [0.0, 0.0]
        self.scene.motion_reference.motion_buffers[MOTION_NAME].init_start_phase = 0.0
        self.scene.motion_reference.motion_buffers[MOTION_NAME].motion_bin_length_s = None
        self.scene.motion_reference.motion_buffers[MOTION_NAME].env_starting_stub_sampling_strategy = "independent"
        self.scene.motion_reference.motion_buffers[MOTION_NAME].metadata_yaml = os.path.join(
            self.scene.motion_reference.motion_buffers[MOTION_NAME].path, "metadata.yaml"
        )
        if self.scene.terrain.terrain_type == "hacked_generator":
            self.scene.terrain.terrain_generator.sub_terrains["motion_matched"].path = (
                self.scene.motion_reference.motion_buffers[MOTION_NAME].path
            )
            self.scene.terrain.terrain_generator.sub_terrains["motion_matched"].metadata_yaml = os.path.join(
                self.scene.motion_reference.motion_buffers[MOTION_NAME].path, "metadata.yaml"
            )

        # Use non-terrain-matching motion and plane to hack the scene.
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1
        # remove some terimation terms
        self.terminations.base_pos_too_far = None
        self.terminations.base_pg_too_far = None
        self.terminations.foot_pos_too_far = None
        self.terminations.base_xy_too_far = None

        # remove some randomizations
        self.events.torso_added_mass = None
        self.events.Leg_link_mass = None
        self.events.torso_com_offset = None
        self.events.joint_zero_position_bias = None
        self.events.joint_armature = None
        self.events.pd_gains = None
        self.events.reset_robot.params["randomize_pose_range"]["x"] = [0.0] * 2  # (+-0.6)
        self.events.reset_robot.params["randomize_pose_range"]["y"] = [0.0] * 2  # (+-0.6)
        self.events.reset_robot.params["randomize_pose_range"]["z"] = (0.0, 0.0)
        self.events.reset_robot.params["randomize_pose_range"]["roll"] = (0.0, 0.0)
        self.events.reset_robot.params["randomize_pose_range"]["pitch"] = (0.0, 0.0)
        self.events.reset_robot.params["randomize_pose_range"]["yaw"] = (0.0, 0.0)
        self.events.reset_robot.params["randomize_velocity_range"] = {}
        self.events.reset_robot.params["randomize_joint_pos_range"] = (0.0, 0.0)

        # add some additional monitor terms
        self.monitors.shadowing_position_stats = MonitorTerm(
            func="instinctlab.monitors.monitors:ShadowingBasePosMonitorTerm",
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
            ),
        )
        self.monitors.right_ankle_pitch_actuator = MonitorTerm(
            func="instinctlab.monitors.monitors:ActuatorMonitorTerm",
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names="right_ankle_pitch.*"),
            ),
        )
        self.monitors.left_ankle_pitch_actuator = MonitorTerm(
            func="instinctlab.monitors.monitors:ActuatorMonitorTerm",
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names="left_ankle_pitch.*"),
            ),
        )
        self.monitors.right_knee_actuator = MonitorTerm(
            func="instinctlab.monitors.monitors:ActuatorMonitorTerm",
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names="right_knee.*"),
            ),
        )
        self.monitors.left_knee_actuator = MonitorTerm(
            func="instinctlab.monitors.monitors:ActuatorMonitorTerm",
            params=dict(
                asset_cfg=SceneEntityCfg("robot", joint_names="left_knee.*"),
            ),
        )