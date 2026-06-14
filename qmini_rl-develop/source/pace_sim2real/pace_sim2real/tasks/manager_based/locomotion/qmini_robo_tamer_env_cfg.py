"""QMINI RoboTamer manager-based locomotion environment.

这个文件是当前双足 RL 训练任务的“总装配图”。IsaacLab 的 manager-based
环境会把 scene、command、action、observation、event、reward、termination
这些配置类分别交给对应的 manager。训练时的 MDP 数据流大致是：

1. command manager 采样期望前进速度 vx 和期望 yaw rate。
2. policy 根据 observation 输出 12 维 action。
3. action term 把 action 转为左右步频 + 10 个关节位置目标。
4. articulation/actuator 根据关节目标输出力矩并推进仿真。
5. observation/reward/termination manager 读取仿真状态，生成下一步训练信号。

这里尽量复刻原始 RoboTamer 训练框架，并让仿真和实机使用同一套关节角语义。
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.terrains import HfRandomUniformTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from pace_sim2real.assets import QMINI_JOINT_ORDER, QMINI_REF_JOINT_POS, QMINI_ROBO_TAMER_CFG

from . import mdp


@configclass
class QminiSceneCfg(InteractiveSceneCfg):
    """训练场景配置：地形、机器人、接触传感器和灯光。"""

    # Match the original IsaacGym RoboTamer terrain: trimesh-style generated
    # height field with random uniform roughness as the only active terrain type.
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            curriculum=False,
            size=(3.0, 3.0),
            border_width=5.0,
            horizontal_scale=0.1,
            vertical_scale=0.01,
            slope_threshold=0.0,
            num_rows=64,
            num_cols=64,
            sub_terrains={
                "random_rough": HfRandomUniformTerrainCfg(
                    proportion=1.0,
                    noise_range=(0.0, 0.04),
                    noise_step=0.01,
                    downsampled_scale=0.1,
                ),
            },
        ),
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.05),
        debug_vis=False,
    )
    # 训练使用专门的 RoboTamer actuator 配置，而不是 PACE 固定基座辨识环境里的机器人配置。
    robot = QMINI_ROBO_TAMER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # ContactSensor 覆盖所有刚体，reward/termination 会通过 body_names 选择脚、膝盖、髋部、base。
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """指令采样配置。

    原始 RoboTamer 主要训练 x 方向线速度和 yaw 角速度，因此这里没有加入 stand_probability、
    slow_walk 等额外采样逻辑，避免改变原版任务分布。
    """

    gait_command = mdp.QminiGaitCommandCfg(
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),
        lin_vel_x_range=(-0.3, 0.7),
        yaw_rate_range=(-1.0, 1.0),
    )


@configclass
class ActionsCfg:
    """策略动作配置。

    policy 输出 12 维：前 2 维是左右腿步频，后 10 维是关节增量。关节目标以
    QMINI_REF_JOINT_POS 为初始直立/参考姿态，并直接写入仿真关节目标。
    """

    robo_tamer_action = mdp.RoboTamerIncrementalJointActionCfg(
        asset_name="robot",
        joint_names=list(QMINI_JOINT_ORDER),
        ref_joint_pos=list(QMINI_REF_JOINT_POS),
        frequency_low=0.5,
        frequency_high=3.5,
        increment_low=-15.0,
        increment_high=15.0,
    )


@configclass
class ObservationsCfg:
    """actor/critic 观测配置。

    policy 观测保持接近实机 SDK 可部署格式；critic 观测可以包含仿真中特权信息，
    例如脚速度、脚接触力、base 加速度等，用来帮助 PPO 训练更稳定。
    """

    @configclass
    class PolicyCfg(ObsGroup):
        # 单帧 43 维，IsaacLab observation manager 再堆叠 3 帧历史 -> 129 维，匹配原 SDK 输入结构。
        robo_tamer = ObsTerm(
            func=mdp.robo_tamer_observation,
            history_length=3,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "command_name": "gait_command",
                "action_name": "robo_tamer_action",
                "add_original_noise": True,
            },
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        # critic 使用 privileged observation。它不会部署到实机，只参与训练时 value function 拟合。
        robo_tamer = ObsTerm(
            func=mdp.robo_tamer_critic_observation,
            history_length=3,
            flatten_history_dim=True,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "command_name": "gait_command",
                "action_name": "robo_tamer_action",
                "feet_cfg": SceneEntityCfg("robot", body_names=".*ankle.*"),
                "contact_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*"),
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    """环境随机化与 reset 事件配置。

    startup 事件只在环境创建时执行；reset 事件在每个 env reset 时执行；interval 事件按固定
    时间间隔扰动。这里的域随机化用于提升 sim2real 鲁棒性。
    """

    debug_collision_prims = EventTerm(
        func=mdp.debug_collision_prims,
        mode="startup",
        params={
            "terrain_prim_path": "/World/ground",
            "robot_prim_path": "/World/envs/env_0/Robot",
            "max_print": 20,
        },
    )

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.2, 1.5),
            "dynamic_friction_range": (0.2, 1.5),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    randomize_body_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "recompute_inertia": False,
        },
    )
    randomize_body_inertia = EventTerm(
        func=mdp.randomize_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "inertia_scale_range": (0.5, 1.5),
        },
    )
    pace_actuator_params = EventTerm(
        func=mdp.apply_pace_actuator_params,
        mode="reset",
        params={
            # 从 PACE 辨识结果读取 armature/friction/bias/delay，再围绕辨识结果做小范围随机化。
            # 如果文件不存在，events.py 会回退到保守默认值，方便先训练/调试。
            "asset_cfg": SceneEntityCfg("robot"),
            "action_name": "robo_tamer_action",
            "params_path": "logs/pace/qmini/26_06_09_18-21-16/mean_199.pt",
            "armature_scale_range": (0.8, 1.2),
            "damping_scale_range": (0.7, 1.3),
            "friction_scale_range": (0.7, 1.3),
            "bias_noise_range": (-0.02, 0.02),
            "delay_noise_range": (0, 0),
            "stiffness_scale_range": (0.9, 1.1),
            "actuator_damping_scale_range": (0.9, 1.1),
            "torque_scale_range": (0.9, 1.1),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_robo_tamer,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "xy_position_range": (-1.0, 1.0),
            "rpy_range": (-0.2, 0.2),
            "lin_vel_xy_range": (-0.5, 0.5),
            "lin_vel_z_range": (-0.2, 0.2),
            "ang_vel_range": (-0.5, 0.5),
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.1, 0.1), "velocity_range": (-2.0, 2.0)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(3.0, 3.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )


@configclass
class RewardsCfg:
    """训练奖励项。

    这里的奖励项大多来自原始 RoboTamer 任务：速度跟踪、姿态/高度稳定、脚相位接触、
    摆动脚高度、动作平滑、关节/力矩约束等。IsaacLab 的 RewardManager 会把每个 term
    乘以 weight 和 step_dt 后求和，因此权重数值不需要和 IsaacGym 的裸 reward 完全同量级。
    """

    # These terms mirror the original BIRLTask rew_dict.  Functions return the
    # same signed raw quantities as the IsaacGym implementation where possible;
    # RewardManager then applies weight * step_dt.
    alive = RewTerm(func=mdp.is_alive, weight=0.3)
    track_vx = RewTerm(func=mdp.track_lin_vel_x_exp, weight=2.3, params={"command_name": "gait_command", "std": 0.5})
    track_yaw = RewTerm(func=mdp.track_yaw_rate_exp, weight=2.5, params={"command_name": "gait_command", "std": 0.5})
    height = RewTerm(func=mdp.base_height_exp, weight=1.0, params={"target_height": 0.45, "std": 0.12})
    balance = RewTerm(func=mdp.flat_orientation_exp, weight=1.5, params={"std": 0.45})
    lateral_vel = RewTerm(func=mdp.lateral_lin_vel_exp, weight=0.7, params={"command_name": "gait_command", "std": 0.45})
    vertical_vel = RewTerm(func=mdp.vertical_lin_vel_exp, weight=0.6, params={"std": 0.45})
    ang_vel_xy = RewTerm(func=mdp.base_ang_vel_xy_exp, weight=0.6, params={"std": 0.6})
    base_acc = RewTerm(func=mdp.base_acc_l2, weight=-0.1, params={"command_name": "gait_command"})
    twist = RewTerm(func=mdp.base_twist_l2, weight=-2.5, params={"command_name": "gait_command"})
    foot_clear = RewTerm(
        func=mdp.foot_clearance_alignment,
        weight=1.0,
        params={"action_name": "robo_tamer_action", "command_name": "gait_command", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*")},
    )
    foot_support = RewTerm(
        func=mdp.foot_support_alignment,
        weight=0.7,
        params={"action_name": "robo_tamer_action", "command_name": "gait_command", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*")},
    )
    foot_height = RewTerm(
        func=mdp.swing_foot_height,
        weight=0.7,
        params={
            "action_name": "robo_tamer_action",
            "command_name": "gait_command",
            "sensor_cfg": SceneEntityCfg("robot", body_names=".*ankle.*"),
            "contact_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*"),
        },
    )
    leg_width = RewTerm(
        func=mdp.leg_width_l1,
        weight=-0.5,
        params={"target_width": 0.14, "sensor_cfg": SceneEntityCfg("robot", body_names=".*ankle.*")},
    )
    action_constraint = RewTerm(func=mdp.robo_tamer_action_constraint, weight=0.2, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    static_action_constraint = RewTerm(
        func=mdp.robo_tamer_static_action_constraint,
        weight=0.1,
        params={"action_name": "robo_tamer_action", "command_name": "gait_command", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*")},
    )
    foot_phase = RewTerm(func=mdp.foot_phase_opposition, weight=-0.3, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    action_smooth = RewTerm(func=mdp.action_smoothness_l2, weight=-1.5, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    net_smooth = RewTerm(func=mdp.net_output_smoothness_balanced_l2, weight=-2.0e-4, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    net_value = RewTerm(func=mdp.action_value_balanced_l2, weight=-4.0e-5, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    joint_error = RewTerm(func=mdp.joint_target_error_l2, weight=-0.2, params={"action_name": "robo_tamer_action"})
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.003, params={"action_name": "robo_tamer_action"})
    torque_over_limit = RewTerm(func=mdp.joint_torque_over_limit_l1, weight=-1.0e-3, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})
    foot_slide = RewTerm(
        func=mdp.feet_slide_l2,
        weight=0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*"), "feet_cfg": SceneEntityCfg("robot", body_names=".*ankle.*")},
    )
    foot_vz = RewTerm(
        func=mdp.foot_vertical_velocity_l2,
        weight=-0.2,
        params={"action_name": "robo_tamer_action", "command_name": "gait_command", "sensor_cfg": SceneEntityCfg("robot", body_names=".*ankle.*")},
    )
    foot_acc = RewTerm(func=mdp.foot_acc_l2, weight=-0.05, params={"sensor_cfg": SceneEntityCfg("robot", body_names=".*ankle.*")})
    foot_force = RewTerm(
        func=mdp.foot_contact_force_l2,
        weight=-1.0e-3,
        params={"action_name": "robo_tamer_action", "command_name": "gait_command", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*")},
    )
    foot_force_change = RewTerm(func=mdp.foot_contact_force_change_l2, weight=-2.7, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle.*")})
    foot_yaw_pitch = RewTerm(func=mdp.feet_yaw_pitch_rate_l2, weight=-0.25, params={"sensor_cfg": SceneEntityCfg("robot", body_names=".*ankle.*")})
    phase_frequency = RewTerm(func=mdp.robo_tamer_phase_frequency, weight=-0.03, params={"action_name": "robo_tamer_action", "command_name": "gait_command"})


@configclass
class TerminationsCfg:
    """终止条件。

    除 timeout 外，base/knee/hip 接触、姿态过大、base 太低都会终止 episode。
    这些项对双足训练很关键，否则策略可能学会趴地、膝盖蹭地或叉腿支撑来获得局部稳定。
    """

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(func=mdp.illegal_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"), "threshold": 1.0})
    knee_contact = DoneTerm(func=mdp.illegal_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*knee.*"), "threshold": 1.0})
    hip_contact = DoneTerm(func=mdp.illegal_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*hip.*"), "threshold": 1.0})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.9})
    base_too_low = DoneTerm(func=mdp.base_height_below, params={"minimum_height": 0.28})


@configclass
class QminiRoboTamerManagerEnvCfg(ManagerBasedRLEnvCfg):
    """最终注册给 Gym 的 Qmini RoboTamer manager-based 环境配置。"""

    scene: QminiSceneCfg = QminiSceneCfg(num_envs=4096, env_spacing=3.0)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def set_terrain_grid_from_num_envs(self):
        """Resize generated terrain tiles to match the requested number of environments."""
        terrain_generator = getattr(self.scene.terrain, "terrain_generator", None)
        if terrain_generator is None:
            return
        num_envs = max(1, int(self.scene.num_envs))
        num_cols = int(math.ceil(math.sqrt(num_envs)))
        num_rows = int(math.ceil(num_envs / num_cols))
        terrain_generator.num_rows = num_rows
        terrain_generator.num_cols = num_cols

    def __post_init__(self):
        # 原始 RoboTamer 以 1 kHz physics、15 倍 decimation 近似 66.7 Hz policy/control 频率。
        self.decimation = 15
        self.episode_length_s = 10.0
        self.sim.dt = 0.001
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.set_terrain_grid_from_num_envs()
        self.viewer.eye = (1.5, 1.5, 1.0)
        self.viewer.lookat = (0.0, 0.0, 0.45)
