# © 2025 ETH Zurich, Robotic Systems Lab
# Licensed under the Apache License 2.0

"""Qmini 的 PACE 固定基座参数辨识环境配置。

这个文件和 locomotion/RL 训练环境是两套不同任务：

- PACE：固定 base，只输入 chirp/轨迹关节目标，拟合关节侧动力学参数。
- locomotion：浮动 base，使用训练好的 policy 行走，并可加载 PACE 辨识结果做域随机化。
"""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from pace_sim2real import PaceCfg, PaceSim2realEnvCfg, PaceSim2realSceneCfg
from pace_sim2real.utils import PaceDCMotorCfg, project_root


QMINI_USD_PATH = project_root() / "model" / "Qmini" / "q1" / "q1.usd"


# PACE 辨识阶段使用的执行器模型。CMA-ES 会修改其中的 armature/friction/bias/delay，
# stiffness/damping/effort_limit 等是辨识时的基础电机模型设置。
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
    use_robo_tamer_effort_pd=True,
)


QMINI_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(QMINI_USD_PATH),
        activate_contact_sensors=False,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.65),
        # 固定基座辨识时的初始关节角。它需要和 data_collection.py 采集 chirp 数据时的站立角一致。
        joint_pos={
            "LL_joint1": 0.394,
            "LL_joint2": 0.10,
            "LL_joint3": -0.296,
            "LL_joint4": 0.722,
            "LL_joint5": -1.003,
            "RL_joint1": -0.394,
            "RL_joint2": -0.10,
            "RL_joint3": -0.296,
            "RL_joint4": 0.722,
            "RL_joint5": -1.003,
        },
    ),
    actuators={"legs": QMINI_PACE_ACTUATOR_CFG},
)


@configclass
class QminiPaceCfg(PaceCfg):
    """Qmini 机器人 PACE 辨识专用配置。"""

    robot_name: str = "qmini"
    data_dir: str = "qmini/chirp_data1.pt"
    joint_order: list[str] = [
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
    # 参数维度为 4*num_joints + 1：
    # armature(10) + viscous friction(10) + static/dynamic friction(10) + encoder bias(10) + delay(1)。
    bounds_params: torch.Tensor = torch.zeros((41, 2))  # 10 + 10 + 10 + 10 + 1 parameters

    def __post_init__(self):
        num_joints = len(self.joint_order)

        # 转子惯量/等效 armature。越大，高频跟踪会更迟缓。
        self.bounds_params[:num_joints, 0] = 1e-5
        self.bounds_params[:num_joints, 1] = 0.5  # armature [kg m^2]

        # 粘性摩擦/阻尼项，和关节速度成比例。
        self.bounds_params[num_joints:2 * num_joints, 0] = 0.0
        self.bounds_params[num_joints:2 * num_joints, 1] = 5.0  # viscous friction [Nm s/rad]

        # 库伦摩擦/静动摩擦项，主要影响低速启动、换向和小幅振荡。
        self.bounds_params[2 * num_joints:3 * num_joints, 0] = 0.0
        self.bounds_params[2 * num_joints:3 * num_joints, 1] = 0.5  # static/dynamic friction [Nm]

        # 编码器偏置。仿真和实机同一个目标角下姿态不一致时，这个量会被辨识出来。
        self.bounds_params[3 * num_joints:4 * num_joints, 0] = -0.1
        self.bounds_params[3 * num_joints:4 * num_joints, 1] = 0.1  # encoder bias [rad]

        # 执行器输入/力矩延迟，单位是 physics simulation steps。dt=0.001 时，10 step = 10ms。
        self.bounds_params[4 * num_joints, 0] = 0.0
        self.bounds_params[4 * num_joints, 1] = 10.0  # delay [simulation steps]


@configclass
class QminiPaceSceneCfg(PaceSim2realSceneCfg):
    """把通用 PACE 场景里的 robot 替换成 Qmini。"""

    robot: ArticulationCfg = QMINI_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class QminiPaceEnvCfg(PaceSim2realEnvCfg):
    """最终注册/运行的 Qmini PACE 环境配置。"""

    scene: QminiPaceSceneCfg = QminiPaceSceneCfg()
    sim2real: PaceCfg = QminiPaceCfg()

    def __post_init__(self):
        super().__post_init__()

        # Match RoboTamer training and SDK deployment timing:
        # 1 kHz physics, 15 physics steps per high-level target update -> 66.7 Hz control.
        self.sim.dt = 0.001
        self.decimation = 15
        self.sim.render_interval = self.decimation
