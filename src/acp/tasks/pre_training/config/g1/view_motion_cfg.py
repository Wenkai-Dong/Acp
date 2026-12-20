from isaaclab.utils import configclass

from acp.assets.robots.unitree import G1_23DOF_REFERENCE_CFG
from acp.tasks.pre_training.config.g1.controller_env_cfg import G1ControllerEnvCfg


@configclass
class ViewMotionEnvCfg(G1ControllerEnvCfg):
    """只用来看数据集：影子机器人播放动作，站在配套的地形上。"""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.num_rows = 1
        self.scene.terrain.terrain_generator.num_cols = 1

        # ① 放一个"影子机器人"，并打开动作显示
        self.scene.robot_reference = G1_23DOF_REFERENCE_CFG.replace(prim_path="{ENV_REGEX_NS}/RobotReference")
        self.scene.motion_reference = self.scene.motion_reference.replace(debug_vis=True)

        self.scene.motion_reference.visualizing_robot_offset = (0.0, 0.0, 0.0)
        self.events.reset_robot.params["position_offset"] = [2.0, 0.0, 0.0]
        self.events.reset_robot.params["randomize_pose_range"]["z"] = (0.0, 0.0)
        self.events.reset_robot.params["randomize_joint_pos_range"] = (0.0, 0.0)

        # ③ 每段动作从头播到尾，中途不重置
        self.episode_length_s = 60.0
        self.curriculum.beyond_adaptive_sampling = None

        motion = self.scene.motion_reference.motion_buffers["ContactMotion"]
        motion.use_csi = False
        motion.init_start_phase = 0.0
        motion.motion_start_from_middle_range = [0.0, 0.0]
        motion.motion_bin_length_s = None
        motion.env_starting_stub_sampling_strategy = "independent"

        self.terminations.base_pos_too_far = None
        self.terminations.base_pg_too_far = None
        self.terminations.foot_pos_too_far = None
        self.terminations.base_xy_too_far = None