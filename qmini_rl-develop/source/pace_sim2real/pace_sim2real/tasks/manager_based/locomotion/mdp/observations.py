"""Observation terms for Qmini manager-based locomotion.

这里定义 actor policy 和 critic value function 使用的观测。policy 观测尽量保持和
原始 RoboTamer SDK/实机部署接口一致；critic 观测可以包含仿真中特权状态，帮助 PPO
更快估计 value，但不会导出到实机策略。
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from . import state as robo_state


def _delayed_observation(env, name: str, value: torch.Tensor, lag_range: tuple[int, int]) -> torch.Tensor:
    """Return a delayed copy of an observation tensor.

    这是没有 action-term physics history 时的备用实现。原始 IsaacGym 任务会把 q/dq/IMU
    延迟 10-50 个物理步；manager-based observation term 默认只在 RL step 调用，因此这里
    保存的是较粗粒度的 history。当前主路径优先使用 actions.py 中记录的 physics-step history。
    """
    state = getattr(env, "_qmini_robo_tamer_obs_delay", None)
    if state is None:
        state = {}
        setattr(env, "_qmini_robo_tamer_obs_delay", state)
    entry = state.get(name)
    max_lag = lag_range[1]
    counter = int(getattr(env, "common_step_counter", 0))
    if entry is None or entry["history"][0].shape != value.shape:
        lag = int(torch.randint(lag_range[0], lag_range[1] + 1, (1,), device=value.device).item())
        entry = {"history": [value.clone() for _ in range(max_lag + 1)], "lag": lag, "last_update": counter}
        state[name] = entry
    elif counter - entry["last_update"] >= 200:
        entry["lag"] = int(torch.randint(lag_range[0], lag_range[1] + 1, (1,), device=value.device).item())
        entry["last_update"] = counter
    entry["history"].append(value.clone())
    entry["history"] = entry["history"][-(max_lag + 1) :]
    return entry["history"][-(entry["lag"] + 1)]


def _physics_delayed_observation(action_term, env, name: str, value: torch.Tensor, lag_range: tuple[int, int]) -> torch.Tensor:
    """优先从 action term 的物理步历史读取延迟状态，缺失时退回 RL-step 近似。"""
    if hasattr(action_term, "delayed_physics_observation"):
        return action_term.delayed_physics_observation(name, value, lag_range)
    return _delayed_observation(env, name, value, (max(1, lag_range[0] // 15), max(1, lag_range[1] // 15)))


def robo_tamer_observation(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "gait_command",
    action_name: str = "robo_tamer_action",
    add_original_noise: bool = True,
) -> torch.Tensor:
    """返回 SDK 兼容的单帧 43 维 policy observation。

    ObservationManager 会在配置里再堆叠 3 帧历史，所以最终 actor 输入是 129 维。
    单帧顺序为：command、base roll/pitch、base angular velocity、关节位置误差、关节速度、
    目标-实测误差、相位 sin/cos、步频编码。
    """
    robot = env.scene[asset_cfg.name]
    action_term = env.action_manager.get_term(action_name)
    joint_ids = action_term.joint_ids
    # robot.data 来自 IsaacLab 每步刷新后的 ArticulationData；action_term 保存策略内部状态，
    # 包括关节目标、相位和步频。两者共同组成 policy observation。

    joint_pos = robot.data.joint_pos[:, joint_ids]
    joint_vel = robot.data.joint_vel[:, joint_ids]

    gravity = robot.data.projected_gravity_b
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2]).unsqueeze(1)
    pitch = torch.atan2(gravity[:, 0], torch.sqrt(gravity[:, 1] ** 2 + gravity[:, 2] ** 2)).unsqueeze(1)
    base_euler = _physics_delayed_observation(action_term, env, "base_euler", torch.cat([roll, pitch], dim=1), (20, 50))
    base_ang_vel = _physics_delayed_observation(action_term, env, "base_ang_vel", robot.data.root_ang_vel_b, (20, 50))
    joint_pos = _physics_delayed_observation(action_term, env, "joint_pos", joint_pos, (10, 40))
    joint_vel = _physics_delayed_observation(action_term, env, "joint_vel", joint_vel, (10, 40))
    # 延迟范围单位是 physics step：关节状态用 10-40 step，IMU/base 状态用 20-50 step。
    # 在 dt=0.001、decimation=15 下，这相当于约 10-50ms 级别传感器/通信延迟。
    # ``add_original_noise`` is kept for config compatibility.  Noise is added before the
    # physics-step history is stored, matching the original RoboTamer delay/noise ordering.
    joint_error = action_term.joint_act - joint_pos

    # command 只取 vx 和 yaw_rate。static_flag 用于低速/站立时关闭相位和频率输入。
    command = env.command_manager.get_command(command_name)[:, [0, 1]]
    static_flag = (torch.norm(command, dim=1, keepdim=True) >= 0.15).float()
    phase_sin_cos = torch.cat([torch.sin(action_term.phase), torch.cos(action_term.phase)], dim=1)

    return torch.cat(
        [
            command,  # 2 维：vx、yaw_rate，来自 command manager。
            base_euler,  # 2 维：roll、pitch，由 projected gravity 估算并延迟。
            base_ang_vel * 0.5,  # 3 维：base 坐标系角速度，缩放后进入网络。
            joint_pos - action_term.ref_joint_pos,  # 10 维：当前关节角相对参考站姿。
            joint_vel * 0.1,  # 10 维：关节速度，缩放降低数值量级。
            joint_error,  # 10 维：当前动作目标和延迟关节位置的误差。
            phase_sin_cos * static_flag,  # 4 维：左右腿 phase 的 sin/cos，低速时置零。
            (action_term.pm_f * 0.3 - 1.0) * static_flag,  # 2 维：左右腿步频编码，低速时置零。
        ],
        dim=1,
    ).clamp(-3.0, 3.0)


def robo_tamer_critic_observation(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "gait_command",
    action_name: str = "robo_tamer_action",
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*ankle.*"),
    contact_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*ankle.*"),
) -> torch.Tensor:
    """返回接近原始 RoboTamer critic 输入结构的 privileged observation。

    policy observation 保持可部署；critic group 可以读取仿真专有信息，例如 base 线速度、
    脚端速度、脚端高度、接触力和 base acceleration。训练结束导出 policy 时，critic 不会部署。
    """
    robot = env.scene[asset_cfg.name]
    action_term = env.action_manager.get_term(action_name)
    joint_ids = action_term.joint_ids
    # critic 使用和 policy 同源的延迟/noisy joint/base 状态，再额外加入仿真专有 foot/contact 状态。

    joint_pos_now = robot.data.joint_pos[:, joint_ids]
    joint_vel_now = robot.data.joint_vel[:, joint_ids]

    gravity = robot.data.projected_gravity_b
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2]).unsqueeze(1)
    pitch = torch.atan2(gravity[:, 0], torch.sqrt(gravity[:, 1] ** 2 + gravity[:, 2] ** 2)).unsqueeze(1)
    euler_rp_now = torch.cat([roll, pitch], dim=1)
    euler_rp = _physics_delayed_observation(action_term, env, "base_euler", euler_rp_now, (20, 50))
    base_lin_vel = _physics_delayed_observation(action_term, env, "base_lin_vel", robot.data.root_lin_vel_b, (20, 50))
    base_ang_vel = _physics_delayed_observation(action_term, env, "base_ang_vel", robot.data.root_ang_vel_b, (20, 50))
    joint_pos = _physics_delayed_observation(action_term, env, "joint_pos", joint_pos_now, (10, 40))
    joint_vel = _physics_delayed_observation(action_term, env, "joint_vel", joint_vel_now, (10, 40))
    base_acc = _physics_delayed_observation(action_term, env, "base_acc", robot.data.body_lin_acc_w[:, 0, :], (20, 50))
    joint_error = action_term.joint_act - joint_pos
    # base_acc 使用 action.py 中记录的近似 IMU 数据；fallback 是 IsaacLab 当前 base link world acceleration。

    command = env.command_manager.get_command(command_name)[:, [0, 1]]
    static_flag = (torch.norm(command, dim=1, keepdim=True) >= 0.15).float()
    phase_sin_cos = torch.cat([torch.sin(action_term.phase), torch.cos(action_term.phase)], dim=1)

    foot_ids = feet_cfg.body_ids
    # foot_* 使用 heading frame：只去掉 yaw，把状态表达在机器人朝向坐标系中，减少全局朝向干扰。
    foot_vel_hd = robo_state.foot_vel_heading(robot, foot_ids)
    foot_height = robo_state.foot_height_relative(env, robot, foot_ids)
    foot_force = robo_state.foot_forces_filtered(env, contact_cfg)
    base_height = robo_state.base_height_relative(env, robot).unsqueeze(1)
    # scaled_net_out 保存的是映射到真实范围后的网络输出；除以 15 后回到近似 [-1, 1]。
    net_joint_out = action_term.scaled_net_out[:, 2:] / 15.0

    return torch.cat(
        [
            command,
            command[:, [0]] - base_lin_vel[:, [0]],  # 1 维：vx 跟踪误差，给 critic 直接速度偏差信息。
            command[:, [1]] - base_ang_vel[:, [2]],  # 1 维：yaw rate 跟踪误差。
            base_lin_vel,  # 3 维：base 坐标系线速度。
            euler_rp,  # 2 维：roll/pitch。
            base_ang_vel * 0.5,  # 3 维：base 坐标系角速度。
            joint_pos - action_term.ref_joint_pos,  # 10 维：关节相对参考姿态。
            joint_vel * 0.1,  # 10 维：关节速度。
            action_term.joint_act - action_term.ref_joint_pos,  # 10 维：当前动作目标相对参考姿态。
            joint_error,  # 10 维：目标-实测误差。
            phase_sin_cos * static_flag,  # 4 维：相位。
            (action_term.pm_f * 0.3 - 1.0) * static_flag,  # 2 维：步频编码。
            net_joint_out,  # 10 维：网络关节增量输出，归一化到近似 [-1, 1]。
            foot_height.clamp(min=-0.5, max=0.5) * 10.0,  # 2 维：脚端相对地形高度。
            (base_height - 0.4) * 10.0,  # 1 维：base 高度相对 0.4m。
            foot_vel_hd.reshape(env.num_envs, -1).clamp(min=-8.0, max=8.0) * 0.5,  # 6 维：左右脚 heading frame 速度。
            base_acc.clamp(min=-20.0, max=20.0) * 0.2,  # 3 维：近似 IMU/base 加速度。
            foot_force.clamp(min=0.0, max=200.0) * 0.01,  # 2 维：滤波脚端接触力。
            net_joint_out,  # 重复原版 critic 结构中的网络输出段。
            euler_rp,  # 重复段：贴近原始 RoboTamer critic 拼接结构。
            base_ang_vel * 0.5,
            joint_pos - action_term.ref_joint_pos,
            joint_vel * 0.1,
            joint_error,
        ],
        dim=1,
    ).clamp(min=-5.0, max=5.0)
