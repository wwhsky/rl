"""Qmini asset and shared constants for RL training."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg

from pace_sim2real.utils import PaceDCMotorCfg, project_root


QMINI_USD_PATH = str(project_root() / "model" / "Qmini" / "q1" / "q1.usd")

QMINI_JOINT_ORDER = [
    "LL_joint1",
    "LL_joint2",
    "LL_joint3",
    "LL_joint4",
    "LL_joint5",
    "RL_joint1",
    "RL_joint2",
    "RL_joint3",
    "RL_joint4",
    "RL_joint5",
]

QMINI_JOINT_ORDER_SANITIZED = list(QMINI_JOINT_ORDER)

# Derived from the official RoboTamer reference pose, but projected into the current Qmini URDF
# joint limits and kept away from hard limits so the robot can start from a relaxed crouched pose.
# The right leg mirrors the left leg under the local IsaacLab sign convention.
QMINI_REF_JOINT_POS = [0.394, 0.10, -0.296, 0.722, -1.003, -0.394, -0.10, -0.296, 0.722, -1.003]

# Conservative actuator defaults. PACE fit can overwrite armature/friction/bias/delay,
# while RL training should randomize around identified means rather than trust one point.
QMINI_PACE_ACTUATOR_CFG = PaceDCMotorCfg(
    joint_names_expr=["LL_joint.*", "RL_joint.*"],
    saturation_effort=140.0,
    effort_limit=89.0,
    velocity_limit=8.5,
    stiffness={
        ".*joint1": 55.0,
        ".*joint2": 105.0,
        ".*joint3": 75.0,
        ".*joint4": 45.0,
        ".*joint5": 30.0,
    },
    damping={
        ".*joint1": 0.3,
        ".*joint2": 2.5,
        ".*joint3": 0.3,
        ".*joint4": 0.5,
        ".*joint5": 0.25,
    },
    encoder_bias={".*": 0.0},
    torque_scale={".*": 1.0},
    joint_effort_offset={
        "LL_joint1": 0.6,
        "LL_joint2": 1.0,
        "LL_joint3": 0.0,
        "LL_joint4": 0.7,
        "LL_joint5": 0.0,
        "RL_joint1": -0.6,
        "RL_joint2": -1.0,
        "RL_joint3": 0.0,
        "RL_joint4": -0.7,
        "RL_joint5": 0.0,
    },
    joint_velocity_friction={
        ".*joint1": 0.0,
        ".*joint2": 3.5,
        ".*joint3": 0.0,
        ".*joint4": 0.0,
        ".*joint5": 0.0,
    },
    friction={".*": 0.0},
    dynamic_friction={".*": 0.0},
    viscous_friction={".*": 0.0},
    max_delay=10,
)

QMINI_ROBO_TAMER_ACTUATOR_CFG = PaceDCMotorCfg(
    joint_names_expr=["LL_joint.*", "RL_joint.*"],
    saturation_effort=140.0,
    effort_limit=89.0,
    velocity_limit=8.5,
    stiffness={
        ".*joint1": 55.0,
        ".*joint2": 105.0,
        ".*joint3": 75.0,
        ".*joint4": 45.0,
        ".*joint5": 30.0,
    },
    damping={
        ".*joint1": 0.3,
        ".*joint2": 2.5,
        ".*joint3": 0.3,
        ".*joint4": 0.5,
        ".*joint5": 0.25,
    },
    encoder_bias={".*": 0.0},
    torque_scale={".*": 1.0},
    joint_effort_offset={
        "LL_joint1": 0.6,
        "LL_joint2": 1.0,
        "LL_joint3": 0.0,
        "LL_joint4": 0.7,
        "LL_joint5": 0.0,
        "RL_joint1": -0.6,
        "RL_joint2": -1.0,
        "RL_joint3": 0.0,
        "RL_joint4": -0.7,
        "RL_joint5": 0.0,
    },
    joint_velocity_friction={
        ".*joint1": 0.0,
        ".*joint2": 3.5,
        ".*joint3": 0.0,
        ".*joint4": 0.0,
        ".*joint5": 0.0,
    },
    friction={".*": 0.0},
    dynamic_friction={".*": 0.0},
    viscous_friction={".*": 0.0},
    max_delay=10,
    use_robo_tamer_effort_pd=True,
)

QMINI_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=QMINI_USD_PATH,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=False,
            enabled_self_collisions=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.45),
        joint_pos={joint: pos for joint, pos in zip(QMINI_JOINT_ORDER, QMINI_REF_JOINT_POS)},
    ),
    actuators={"legs": QMINI_PACE_ACTUATOR_CFG},
)

QMINI_ROBO_TAMER_CFG = QMINI_CFG.replace(actuators={"legs": QMINI_ROBO_TAMER_ACTUATOR_CFG})
