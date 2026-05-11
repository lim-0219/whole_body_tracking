from isaaclab.utils import configclass

from whole_body_tracking.robots.p73 import P73_ACTION_SCALE, P73_CFG
from whole_body_tracking.tasks.tracking.config.p73.agents.rsl_rl_ppo_cfg import LOW_FREQ_SCALE
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


@configclass
class P73FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = P73_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = P73_ACTION_SCALE
        self.commands.motion.anchor_body_name = "base_link"
        self.commands.motion.body_names = [
            "base_link",
            "WaistYaw_Link",
            "L_HipPitch_Link",
            "L_Knee_Link",
            "L_Foot_Link",
            "R_HipPitch_Link",
            "R_Knee_Link",
            "R_Foot_Link",
        ]

        # Override G1-specific link names from TrackingEnvCfg
        self.events.base_com.params["asset_cfg"].body_names = "base_link"
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
            r"^(?!L_Foot_Link$)(?!R_Foot_Link$).+$"
        ]
        self.terminations.ee_body_pos.params["body_names"] = [
            "L_Foot_Link",
            "R_Foot_Link",
        ]


@configclass
class P73FlatWoStateEstimationEnvCfg(P73FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class P73FlatLowFreqEnvCfg(P73FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.decimation = round(self.decimation / LOW_FREQ_SCALE)
        self.rewards.action_rate_l2.weight *= LOW_FREQ_SCALE
