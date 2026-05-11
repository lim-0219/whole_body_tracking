import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.robots.actuator import ActuatorNetLSTMWalkerCfg

P73_URDF_PATH = "/home/user/ros2_ws/src/p73_walker_description/urdf/p73_walker_isaac.urdf"

# Per-joint LSTM weights (TorchScript) and 4-bar linkage torque LUTs ported
# from Walker_isaaclab5.1.
_WALKER_DATA_DIR = "/home/user/Walker_isaaclab5.1/source/isaaclab_walker/isaaclab_walker/assets/data/p73_walker"
_ACTUATOR_NET_DIR = os.path.join(_WALKER_DATA_DIR, "actuator_nets")
_TORQUE_LUT_DIR = os.path.join(
    os.path.dirname(__file__), "data", "p73", "lut"
)

# Joint name -> per-joint LSTM TorchScript file (relative to _ACTUATOR_NET_DIR).
_LSTM_NETWORK_FILES = {
    "L_HipRoll_Joint":     "p73_lstm_left_hip_roll.pt",
    "L_HipPitch_Joint":    "p73_lstm_left_hip_pitch.pt",
    "L_HipYaw_Joint":      "p73_lstm_left_hip_yaw.pt",
    "L_Knee_Joint":        "p73_lstm_left_knee_pitch.pt",
    "L_AnklePitch_Joint":  "p73_lstm_left_ankle_pitch.pt",
    "L_AnkleRoll_Joint":   "p73_lstm_left_ankle_roll.pt",
    "R_HipRoll_Joint":     "p73_lstm_right_hip_roll.pt",
    "R_HipPitch_Joint":    "p73_lstm_right_hip_pitch.pt",
    "R_HipYaw_Joint":      "p73_lstm_right_hip_yaw.pt",
    "R_Knee_Joint":        "p73_lstm_right_knee_pitch.pt",
    "R_AnklePitch_Joint":  "p73_lstm_right_ankle_pitch.pt",
    "R_AnkleRoll_Joint":   "p73_lstm_right_ankle_roll.pt",
}

_LEG_JOINT_NAMES = list(_LSTM_NETWORK_FILES.keys())


P73_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=P73_URDF_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.881),
        joint_pos={
            "L_HipPitch_Joint": 0.18,
            "R_HipPitch_Joint": -0.18,
            "L_Knee_Joint": 0.35,
            "R_Knee_Joint": -0.35,
            "L_AnklePitch_Joint": -0.17,
            "R_AnklePitch_Joint": 0.17,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # 12 leg joints share one actuator group; each joint runs its own LSTM
        # (state=None per call). DC-motor BEMF clipping plus 4-bar linkage LUT
        # provides the speed- and angle-dependent torque envelope.
        "walker_motors": ActuatorNetLSTMWalkerCfg(
            joint_names_expr=_LEG_JOINT_NAMES,
            network_files=_LSTM_NETWORK_FILES,
            network_dir=_ACTUATOR_NET_DIR,
            torque_scale=100.0,
            # Continuous (rated/thermal) torque — sustained operating limit.
            effort_limit={
                ".*_HipRoll_Joint": 264.0,
                ".*_HipPitch_Joint": 165.0,
                ".*_HipYaw_Joint": 69.0,
                ".*_Knee_Joint": 165.0,
                ".*_AnklePitch_Joint": 69.0,
                ".*_AnkleRoll_Joint": 69.0,
            },
            effort_limit_sim={
                ".*_HipRoll_Joint": 264.0,
                ".*_HipPitch_Joint": 165.0,
                ".*_HipYaw_Joint": 69.0,
                ".*_Knee_Joint": 165.0,
                ".*_AnklePitch_Joint": 69.0,
                ".*_AnkleRoll_Joint": 69.0,
            },
            # Peak / stall torque (drives the BEMF torque-speed curve).
            saturation_effort={
                ".*_HipRoll_Joint": 352.0,
                ".*_HipPitch_Joint": 220.0,
                ".*_HipYaw_Joint": 95.0,
                ".*_Knee_Joint": 220.0,
                ".*_AnklePitch_Joint": 95.0,
                ".*_AnkleRoll_Joint": 95.0,
            },
            # No-load speed (used by both PhysX and the BEMF clipping curve).
            velocity_limit={
                ".*_HipRoll_Joint": 4.86,
                ".*_HipPitch_Joint": 7.78,
                ".*_HipYaw_Joint": 11.81,
                ".*_Knee_Joint": 7.78,
                ".*_AnklePitch_Joint": 11.81,
                ".*_AnkleRoll_Joint": 11.81,
            },
            velocity_limit_sim={
                ".*_HipRoll_Joint": 4.86,
                ".*_HipPitch_Joint": 7.78,
                ".*_HipYaw_Joint": 11.81,
                ".*_Knee_Joint": 7.78,
                ".*_AnklePitch_Joint": 11.81,
                ".*_AnkleRoll_Joint": 11.81,
            },
            # NOTE: this IsaacLab version's ActuatorBaseCfg only exposes a
            # single ``friction`` field (no static/dynamic/viscous split). We
            # use the static (Coulomb) values from system ID; viscous and
            # dynamic terms from Walker_isaaclab5.1 are dropped because the API
            # doesn't accept them.
            friction={
                "L_HipRoll_Joint": 15.0000,
                "L_HipPitch_Joint": 14.2060,
                "L_HipYaw_Joint": 3.1658,
                "L_Knee_Joint": 0.056750,
                "L_AnklePitch_Joint": 2.4292,
                "L_AnkleRoll_Joint": 0.62729,
                "R_HipRoll_Joint": 15.0000,
                "R_HipPitch_Joint": 10.4270,
                "R_HipYaw_Joint": 0.00041395,
                "R_Knee_Joint": 1.3967,
                "R_AnklePitch_Joint": 2.6899,
                "R_AnkleRoll_Joint": 0.000034422,
            },
            armature={
                "L_HipRoll_Joint": 0.96,
                "L_HipPitch_Joint": 0.375,
                "L_HipYaw_Joint": 0.0625,
                "L_Knee_Joint": 0.35630,
                "L_AnklePitch_Joint": 0.12886,
                "L_AnkleRoll_Joint": 0.12883,
                "R_HipRoll_Joint": 0.96,
                "R_HipPitch_Joint": 0.375,
                "R_HipYaw_Joint": 0.0625,
                "R_Knee_Joint": 0.35630,
                "R_AnklePitch_Joint": 0.12886,
                "R_AnkleRoll_Joint": 0.12883,
            },
            torque_lut_dir=_TORQUE_LUT_DIR,
            rand_motor_scale_range=None,
        ),
        # Waist: no trained network, keep simple delayed PD.
        "waist": DelayedPDActuatorCfg(
            joint_names_expr=["WaistYaw_Joint"],
            stiffness={"WaistYaw_Joint": 576.0},
            damping={"WaistYaw_Joint": 19.2},
            effort_limit={"WaistYaw_Joint": 152.0},
            effort_limit_sim={"WaistYaw_Joint": 152.0},
            velocity_limit_sim={"WaistYaw_Joint": 4.03},
            friction={"WaistYaw_Joint": 7.7742},
            armature={"WaistYaw_Joint": 0.16},
        ),
    },
)


# Action scale for JointPositionAction. Stiffness is no longer in the actuator
# cfg (LSTM replaces PD), so scales are hard-coded to keep the policy's action
# units consistent with the prior PD configuration: 0.25 * effort / stiffness
# using the original PD gains and motor effort limits.
_PRIOR_PD_STIFFNESS = {
    "HipRoll": 1536.0, "HipPitch": 937.5, "HipYaw": 625.0,
    "Knee": 747.552, "AnklePitch": 490.644, "AnkleRoll": 490.104,
}
_PRIOR_PD_EFFORT = {
    "HipRoll": 352.0, "HipPitch": 220.0, "HipYaw": 95.0,
    "Knee": 220.0, "AnklePitch": 95.0, "AnkleRoll": 95.0,
}


def _action_scale(token: str) -> float:
    return 0.25 * _PRIOR_PD_EFFORT[token] / _PRIOR_PD_STIFFNESS[token]


P73_ACTION_SCALE = {
    "L_HipRoll_Joint":    _action_scale("HipRoll"),
    "L_HipPitch_Joint":   _action_scale("HipPitch"),
    "L_HipYaw_Joint":     _action_scale("HipYaw"),
    "L_Knee_Joint":       _action_scale("Knee"),
    "L_AnklePitch_Joint": _action_scale("AnklePitch"),
    "L_AnkleRoll_Joint":  _action_scale("AnkleRoll"),
    "R_HipRoll_Joint":    _action_scale("HipRoll"),
    "R_HipPitch_Joint":   _action_scale("HipPitch"),
    "R_HipYaw_Joint":     _action_scale("HipYaw"),
    "R_Knee_Joint":       _action_scale("Knee"),
    "R_AnklePitch_Joint": _action_scale("AnklePitch"),
    "R_AnkleRoll_Joint":  _action_scale("AnkleRoll"),
    "WaistYaw_Joint":     0.25 * 152.0 / 576.0,
}
