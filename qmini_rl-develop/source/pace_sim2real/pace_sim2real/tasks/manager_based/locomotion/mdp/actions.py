"""QMINI RoboTamer-style manager-based action term.

这个 action term 是 RL 策略和机器人执行器之间最重要的接口。它把策略输出的归一化
action 转换成 RoboTamer 风格的控制量：左右腿步频和 10 个关节位置目标。

注意：这里的关节目标 `joint_act` 使用和仿真/实机一致的关节角语义，并直接写入 IsaacLab。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import math as math_utils
from isaaclab.utils import configclass


class RoboTamerIncrementalJointAction(ActionTerm):
    """12-D action term matching the deployed RoboTamer SDK policy contract.

    action[0:2] controls left/right gait frequency. action[2:12] is mapped to
    joint target increments and integrated into absolute joint position targets.
    """

    cfg: "RoboTamerIncrementalJointActionCfg"
    _asset: Articulation

    def __init__(self, cfg: "RoboTamerIncrementalJointActionCfg", env):
        super().__init__(cfg, env)
        # 按 QMINI_JOINT_ORDER 固定关节顺序。后续 observation、reward、PACE 参数都假设这个顺序一致。
        self._joint_ids, self._joint_names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        if len(self._joint_ids) != cfg.num_joints:
            raise ValueError(f"Expected {cfg.num_joints} joints, got {len(self._joint_ids)}: {self._joint_names}")
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        # _raw_actions 保存 policy 原始输出，shape=[num_envs, 12]，数值被限制在 [-1, 1]。
        # _processed_actions 保存映射后的控制含义，前 2 维是步频，后 10 维是绝对关节目标。
        # pm_f 是左右腿各自的 gait frequency；phase 是按频率积分出来的相位。
        self.pm_f = torch.full((self.num_envs, 2), cfg.frequency_low, device=self.device)
        self.phase = torch.zeros(self.num_envs, 2, device=self.device)

        # ref_joint_pos 是策略和实机共用的参考站立角度。
        self.ref_joint_pos = torch.tensor(cfg.ref_joint_pos, dtype=torch.float, device=self.device).unsqueeze(0).repeat(self.num_envs, 1)

        # joint_act 是当前累计出来的绝对关节目标。prev* 用于动作平滑 reward。
        self.joint_act = self.ref_joint_pos.clone()
        self.prev_joint_act = self.joint_act.clone()
        self.prev_prev_joint_act = self.joint_act.clone()
        self.prev_net_out = torch.zeros_like(self._raw_actions)
        self.prev_prev_net_out = torch.zeros_like(self._raw_actions)
        self.scaled_net_out = torch.zeros_like(self._raw_actions)
        # scaled_net_out 保存“已经映射到物理范围”的网络输出：
        # [left_freq, right_freq, joint_increment_0, ..., joint_increment_9]。
        # reward 和 critic 会读取它来约束网络输出幅值和平滑性。
        self.joint_increment = torch.zeros(self.num_envs, cfg.num_joints, device=self.device)
        # 下面三个字典用于记录 physics-step 级别的 noisy history。
        # 原始 IsaacGym RoboTamer 是在每个物理步刷新状态并写 history，observation 再从 history 取延迟值。
        # IsaacLab observation term 只在 RL step 调用，所以这里把 history 记录放到 apply_actions()。
        self._physics_obs_history = {}
        self._physics_obs_lag = {}
        self._physics_obs_noise = {}
        self._state_filter_weights = (
            {
                "joint_pos": 0.9,
                "joint_vel": 0.3,
                "base_lin_vel": 0.7,
                "base_euler": 0.9,
                "base_ang_vel": 0.5,
                "base_acc": 0.1,
            }
            if cfg.use_state_filter
            else {}
        )
        setattr(env, "_qmini_robo_tamer_foot_force_filter_alpha", 0.2 if cfg.use_state_filter else 1.0)

    def _persistent_noise(self, name: str, value: torch.Tensor, scale: float) -> torch.Tensor:
        """生成并缓存一份持续噪声，模拟原始任务里传感器偏置/低频噪声的效果。"""
        if not self.cfg.add_observation_noise or scale <= 0.0:
            return torch.zeros_like(value)
        noise = self._physics_obs_noise.get(name)
        if noise is None or noise.shape != value.shape:
            noise = scale * (2.0 * torch.rand_like(value) - 1.0)
            self._physics_obs_noise[name] = noise
        return noise

    def _append_physics_observation(self, name: str, value: torch.Tensor, max_lag: int):
        """把当前物理步状态加入 history，只保留最大延迟需要的窗口。"""
        history = self._physics_obs_history.get(name)
        weight = self._state_filter_weights.get(name, 0.0)
        if history is not None and history[0].shape == value.shape and weight > 0.0:
            value = history[-1] * weight + value * (1.0 - weight)
        if history is None or history[0].shape != value.shape:
            history = [value.clone() for _ in range(max_lag + 1)]
            self._physics_obs_history[name] = history
        else:
            history.append(value.clone())
            self._physics_obs_history[name] = history[-(max_lag + 1) :]
        if name not in self._physics_obs_lag:
            self._physics_obs_lag[name] = max_lag

    def delayed_physics_observation(self, name: str, fallback: torch.Tensor, lag_range: tuple[int, int]) -> torch.Tensor:
        """从 physics history 中读取延迟观测。

        每 200 个 common step 重新采样一次 lag，避免每一步随机延迟导致观测时间结构过于跳变。
        fallback 用于 history 还没有建立时保证环境可以正常初始化。
        """
        history = self._physics_obs_history.get(name)
        if history is None or len(history) == 0:
            return fallback
        if not self.cfg.randomize_observation_delay:
            return history[-1]
        counter = int(getattr(self._env, "common_step_counter", 0))
        lag_key = f"{name}_lag"
        lag_state = self._physics_obs_lag.get(lag_key)
        if lag_state is None or counter - lag_state["last_update"] >= 200:
            lag = int(torch.randint(lag_range[0], lag_range[1] + 1, (1,), device=self.device).item())
            lag_state = {"lag": lag, "last_update": counter}
            self._physics_obs_lag[lag_key] = lag_state
        lag = min(lag_state["lag"], len(history) - 1)
        return history[-(lag + 1)]

    def _record_physics_observation_history(self):
        """记录带噪声的关节和 IMU/base 状态历史。

        噪声先加进 history，再由 observation 端读取延迟值。这一点是为了尽量贴近原始
        RoboTamer：延迟的是“已经带传感器噪声的状态”，而不是先延迟真值再临时加噪声。
        """
        joint_pos = self._asset.data.joint_pos[:, self._joint_ids]
        joint_vel = self._asset.data.joint_vel[:, self._joint_ids]
        # joint_pos/joint_vel 来自 IsaacLab ArticulationData，顺序由 self._joint_ids 固定。
        gravity = self._asset.data.projected_gravity_b
        # projected_gravity_b 是世界重力方向投影到 base 坐标系后的向量，常用于估算 roll/pitch。
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2]).unsqueeze(1)
        pitch = torch.atan2(gravity[:, 0], torch.sqrt(gravity[:, 1] ** 2 + gravity[:, 2] ** 2)).unsqueeze(1)
        base_euler = torch.cat([roll, pitch], dim=1)
        base_lin_vel = self._asset.data.root_lin_vel_b
        base_ang_vel = self._asset.data.root_ang_vel_b
        # root_lin_vel_b/root_ang_vel_b 是 base 坐标系下的线速度/角速度，直接用于速度跟踪 reward 和 critic。
        base_acc = math_utils.quat_rotate_inverse(self._asset.data.root_quat_w, self._asset.data.body_lin_acc_w[:, 0, :])
        base_acc[:, 2] += 9.8
        # body_lin_acc_w[:, 0, :] 是 base link 世界系线加速度；旋回 body frame 后补回重力项，近似 IMU 加速度。

        self._append_physics_observation("joint_pos", joint_pos + self._persistent_noise("joint_pos", joint_pos, 0.1), 40)
        self._append_physics_observation("joint_vel", joint_vel + self._persistent_noise("joint_vel", joint_vel, 1.2), 40)
        self._append_physics_observation("base_lin_vel", base_lin_vel + self._persistent_noise("base_lin_vel", base_lin_vel, 0.3), 50)
        self._append_physics_observation("base_euler", base_euler + self._persistent_noise("base_euler", base_euler, 0.15), 50)
        self._append_physics_observation("base_ang_vel", base_ang_vel + self._persistent_noise("base_ang_vel", base_ang_vel, 0.3), 50)
        self._append_physics_observation("base_acc", (base_acc + self._persistent_noise("base_acc", base_acc, 3.0)).clamp(min=-30.0, max=30.0), 50)

    @property
    def action_dim(self) -> int:
        return 2 + self.cfg.num_joints

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def joint_ids(self):
        return self._joint_ids

    def process_actions(self, actions: torch.Tensor):
        """把 policy 输出的 [-1, 1] action 映射到真实控制量。"""
        self.prev_prev_net_out = self.prev_net_out.clone()
        self._raw_actions[:] = actions.clamp(-1.0, 1.0)
        net = (self._raw_actions + 1.0) * 0.5
        # net 是 [0, 1] 空间，便于按上下界线性映射。不要把 net 当作实际动作物理量使用。

        # 前两维映射到左右腿步频 [frequency_low, frequency_high]。
        self.pm_f = net[:, :2] * (self.cfg.frequency_high - self.cfg.frequency_low) + self.cfg.frequency_low

        # 后 10 维映射到关节增量范围，再乘 step_dt 积分到绝对关节目标。
        self.joint_increment = net[:, 2:] * (self.cfg.increment_high - self.cfg.increment_low) + self.cfg.increment_low
        self.prev_net_out = self.scaled_net_out.clone()
        self.scaled_net_out = torch.cat([self.pm_f, self.joint_increment], dim=1)
        self.phase = torch.remainder(self.phase + 2.0 * math.pi * self.pm_f * self._env.step_dt, 2.0 * math.pi)
        # phase 是左右腿各自的周期相位，reward 中用它区分支撑相/摆动相。

        self.prev_prev_joint_act = self.prev_joint_act.clone()
        self.prev_joint_act = self.joint_act.clone()
        self.joint_act = self.joint_act + self.joint_increment * self._env.step_dt
        # 原始 RoboTamer 的后 10 维输出是“速度式/增量式”关节命令，这里通过积分变成位置目标。
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids, :]
        self.joint_act = torch.max(torch.min(self.joint_act, limits[..., 1]), limits[..., 0])
        self._processed_actions = torch.cat([self.pm_f, self.joint_act], dim=1)

    def apply_actions(self):
        self._asset.set_joint_position_target(self.joint_act, joint_ids=self._joint_ids)
        self._record_physics_observation_history()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """reset action 内部状态。

        每个 episode 重新从参考站立姿态开始，并清空延迟观测 history，避免上一个 episode
        的状态泄漏到新 episode。
        """
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self.pm_f[env_ids] = self.cfg.frequency_low
        self.phase[env_ids] = 0.0
        self.joint_act[env_ids] = self.ref_joint_pos[env_ids]
        self.prev_joint_act[env_ids] = self.ref_joint_pos[env_ids]
        self.prev_prev_joint_act[env_ids] = self.ref_joint_pos[env_ids]
        self.prev_net_out[env_ids] = 0.0
        self.prev_prev_net_out[env_ids] = 0.0
        self.scaled_net_out[env_ids] = 0.0
        self.joint_increment[env_ids] = 0.0
        if self.cfg.randomize_phase_on_reset:
            if isinstance(env_ids, slice):
                self.phase[env_ids] = 2.0 * math.pi * torch.rand_like(self.phase[env_ids])
            else:
                self.phase[env_ids] = 2.0 * math.pi * torch.rand(len(env_ids), 2, device=self.device)
        self._physics_obs_history.clear()
        self._physics_obs_lag.clear()


@configclass
class RoboTamerIncrementalJointActionCfg(ActionTermCfg):
    """RoboTamer action term 的配置。

    这些范围基本来自原始 RoboTamer：2 维步频 + 10 维关节增量。训练部署时必须保证
    joint_names/ref_joint_pos 的顺序完全一致。
    """

    class_type: type[ActionTerm] = RoboTamerIncrementalJointAction
    joint_names: list[str] = None
    num_joints: int = 10
    ref_joint_pos: list[float] = None
    frequency_low: float = 0.5
    frequency_high: float = 3.5
    increment_low: float = -15.0
    increment_high: float = 15.0
    randomize_phase_on_reset: bool = True
    use_state_filter: bool = False
    add_observation_noise: bool = True
    randomize_observation_delay: bool = True
