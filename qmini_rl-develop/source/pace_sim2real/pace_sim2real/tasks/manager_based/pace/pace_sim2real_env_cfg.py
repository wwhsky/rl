# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

from dataclasses import MISSING
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from . import mdp


##
# Scene definition
##


@configclass
class PaceSim2realSceneCfg(InteractiveSceneCfg):
    """PACE 辨识环境的通用场景配置。

    这个场景配置只定义所有机器人都共用的部分：地面、环境间距、环境数量、灯光，
    以及一个待具体机器人配置填充的 `robot` 字段。

    Qmini / ANYmal 等具体机器人不会直接修改这个通用类，而是在各自的配置文件中
    继承它，并把 `robot` 替换成对应的 `ArticulationCfg`。
    """

    # 地面。PACE 数据采集/辨识通常固定基座，因此地面不是主要研究对象，
    # 但保留地面能让 viewer 和通用环境结构保持完整。
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # 多环境并行时，每个环境之间的空间间隔。fit.py 会用 num_envs 并行评估 CMA-ES population。
    env_spacing: float = 2.5

    # 默认环境数量。脚本里通常会通过 `--num_envs` 覆盖。
    num_envs: int = 4096

    # 机器人资产由具体机器人配置提供。这里用 MISSING 强制子类/具体配置填入，
    # 否则创建环境时会报错，避免无意中创建没有机器人的环境。
    robot: ArticulationCfg = MISSING

    # 天空光，仅影响可视化；headless 训练/辨识时不影响物理。
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """PACE 环境的动作配置。

    PACE 数据采集和拟合不是训练 policy，而是直接给机器人发送关节位置目标。
    因此这里使用 Isaac Lab 的 `JointPositionActionCfg`：action 每一维就是一个关节
    的目标位置。
    """

    # `joint_names=[".*"]` 表示匹配 robot 的所有关节。
    # `scale=1.0` 表示 action 数值不再额外缩放。
    # `use_default_offset=False` 表示 action 是绝对关节角目标，而不是相对默认姿态的增量。
    # data_collection.py / fit.py 会负责按 joint id 把目标写到正确 action 维度。
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=1.0, use_default_offset=False)


@configclass
class ObservationsCfg:
    """PACE 环境的观测配置。

    PACE 脚本主要直接访问 articulation.data 来记录/比较轨迹，policy observation
    不是核心。但 Isaac Lab 的 ManagerBasedRLEnv 仍需要一个合法 observation 配置。
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """policy 观测组。

        这里保留关节位置、速度和上一帧 action，便于调试，也让环境接口和普通 RL
        环境保持一致。
        """

        # 相对默认关节角的位置观测。
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)

        # 相对默认关节速度的速度观测。
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)

        # 上一次 action。PACE 采集/拟合时通常不依赖它，但保留可用于调试。
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            # PACE 辨识需要确定性的仿真响应，因此默认关闭 observation noise/corruption。
            self.enable_corruption = False

            # 不把多个 observation term 拼成一个 tensor，而是以 dict 形式保留。
            # 这样打印和调试时更清楚。
            self.concatenate_terms = False

    # Isaac Lab 的 observation manager 至少需要一个 observation group。
    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """PACE 环境的 reward 配置。

    PACE 辨识不靠 reward 优化 policy，CMA-ES 的 loss 在 `CMAESOptimizer.tell()`
    中根据仿真轨迹和真实/采集轨迹的误差计算。因此这里 reward 权重设为 0，
    只是保留一个合法的 reward term。
    """

    # 关节限位 reward，权重为 0，不参与 PACE 优化。
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)


@configclass
class TerminationsCfg:
    """PACE 环境的终止条件配置。

    数据采集和参数拟合通常需要完整执行一段固定时长轨迹，因此不希望环境中途因为
    episode timeout 自动 reset。
    """

    # time_out=False 表示即使 episode_length 到了，也不把它当作 terminated。
    # 脚本自己通过 counter/num_steps 控制何时停止。
    time_out = DoneTerm(func=mdp.time_out, time_out=False)


@configclass
class CMAESOptimizerCfg:
    """CMA-ES 参数辨识优化器配置。

    这些参数会被 `scripts/pace/fit.py` 读取，用来控制 CMA-ES 的迭代次数、初始搜索
    方差、收敛阈值和保存频率。
    """

    # 最大优化迭代次数。
    max_iteration: int = 200

    # 收敛阈值。population 中 score 差异很小时可提前停止。
    epsilon: float = 1e-2

    # CMA-ES 在归一化参数空间中的初始标准差，越大探索越广。
    sigma: float = 0.5

    # 每隔多少次迭代保存一次 mean 参数和 best trajectory。
    save_interval: int = 10

    # 是否保存完整优化过程。打开后会保存每次迭代、每个 population 的参数和 score，
    # 便于分析，但会明显增加磁盘占用。
    save_optimization_process: bool = False


@configclass
class PaceCfg:
    """具体机器人 PACE 任务需要提供的 sim2real 配置。

    这是一个抽象/通用配置壳。ANYmal、Qmini 等具体机器人会继承它，并填入：

    - `robot_name`：用于 data/log 路径。
    - `data_dir`：fit.py 读取的采集数据路径。
    - `joint_order`：数据列、参数列和仿真关节之间的标准顺序。
    - `bounds_params`：CMA-ES 要搜索的参数上下界。
    """

    # CMA-ES 优化器设置。
    cmaes: CMAESOptimizerCfg = CMAESOptimizerCfg()

    # 机器人名称，例如 "qmini"。用于组织 data/log 目录。
    robot_name: str = MISSING

    # 采集数据相对 data/ 的路径，例如 "qmini/chirp_data.pt"。
    data_dir: str = MISSING

    # PACE 使用的关节顺序。data_collection.py、fit.py、CMAESOptimizer 都依赖它保持一致。
    joint_order: list = MISSING

    # CMA-ES 参数搜索上下界，形状通常是 [4*num_joints + 1, 2]。
    # 依次是 armature、viscous friction、friction、encoder bias、delay。
    bounds_params: torch.Tensor = MISSING

##
# Environment configuration
##


@configclass
class PaceSim2realEnvCfg(ManagerBasedRLEnvCfg):
    """PACE sim-to-real 参数辨识环境的通用配置。

    这是所有 PACE 机器人任务的基础环境配置。它不是最终具体任务；具体任务会继承它，
    替换 `scene.robot` 和 `sim2real`。例如：

    - `AnymalDPaceEnvCfg`
    - `QminiPaceEnvCfg`

    这个环境使用 ManagerBasedRLEnv 的框架，但实际用途是数据采集和参数拟合，
    不是训练强化学习 policy。
    """

    # 场景设置：地面、灯光、机器人等。
    scene: PaceSim2realSceneCfg = PaceSim2realSceneCfg()

    # 动作设置：action 表示绝对关节位置目标。
    actions: ActionsCfg = ActionsCfg()

    # ManagerBasedRLEnv 需要 observation/reward/termination 配置，即使 PACE 不通过 reward 学习。
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # PACE 专用 sim2real 配置。具体机器人配置会覆盖这个字段。
    sim2real: PaceCfg = PaceCfg()

    def __post_init__(self) -> None:
        """初始化后统一设置通用仿真参数。"""

        # 每个 action 只执行 1 个 physics step，等价于控制频率等于物理频率。
        # PACE chirp 采集希望高频、精确地更新目标位置，所以这里不做 decimation。
        self.decimation = 1

        # 设置很长的 episode，避免环境自动 reset。脚本用自己的 counter 控制采集/拟合长度。
        self.episode_length_s = 99999.0

        # viewer 默认视角。只影响可视化，不影响物理和拟合。
        self.viewer.lookat = (0.0, 0.0, 0.8)
        self.viewer.eye = (2.0, 2.0, 1.5)

        # 物理仿真步长：0.0025s -> 400Hz。
        # data_collection.py 中的采样率也由这个 dt 决定。
        self.sim.dt = 0.0025

        # 渲染频率：每 4 个 physics step 渲染一次，即约 100Hz。
        self.sim.render_interval = 4

        # PACE 辨识阶段通常固定机器人 base，只辨识关节/执行器动力学，避免浮动基座、接触、
        # 平衡控制等因素干扰关节响应。RL 训练环境会使用另一套 floating-base 配置。
        self.scene.robot.spawn.articulation_props.fix_root_link = True
