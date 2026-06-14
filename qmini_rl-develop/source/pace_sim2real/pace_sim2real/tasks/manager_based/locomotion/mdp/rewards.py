"""Reward terms for QMINI RoboTamer manager-based locomotion.

本文件是双足训练 MDP 中“目标函数”的主体。每个函数返回 shape=[num_envs] 的 reward
或 penalty，最终由 IsaacLab RewardManager 按配置文件中的 weight 和 step_dt 加权求和。

设计原则：

- 速度、姿态、脚端相位等核心公式尽量靠近原始 RoboTamer。
- 对数值可能过大的项做 clamp/normalization，适配 IsaacLab reward 聚合方式。
- 关节姿态相关项直接使用与实机一致的关节角语义。
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from . import state as robo_state


def _robot(env, asset_cfg: SceneEntityCfg):
    robot = env.scene[asset_cfg.name]
    if not hasattr(robot, "_qmini_robo_tamer_env"):
        robot._qmini_robo_tamer_env = env
    return robot


def _action(env, action_name: str):
    return env.action_manager.get_term(action_name)


def _body_key(body_ids) -> str:
    if body_ids is None:
        return "None"
    if isinstance(body_ids, slice):
        return f"slice:{body_ids.start}:{body_ids.stop}:{body_ids.step}"
    if isinstance(body_ids, torch.Tensor):
        return f"tensor:{id(body_ids)}"
    try:
        return str(tuple(body_ids))
    except TypeError:
        return str(body_ids)


def _reward_cache(env) -> dict:
    """Per-step cache for shared reward state.

    IsaacLab calls every RewardTerm independently, while the original RoboTamer reward computed
    common tensors once in a large function.  This cache restores that sharing without changing
    reward formulas.
    """
    step = int(getattr(env, "common_step_counter", 0))
    cache = getattr(env, "_qmini_robo_tamer_reward_cache", None)
    if cache is None or cache.get("step") != step:
        cache = {"step": step}
        env._qmini_robo_tamer_reward_cache = cache
    return cache


def _cached(env, key, fn):
    # Keep the helper interface, but deliberately recompute every reward term.
    # Some shared signals such as filtered foot forces carry per-step state, so
    # caching them can subtly change the reward timing compared with the original
    # RoboTamer implementation where each term computed its own values.
    return fn()


def _command(env, command_name: str) -> torch.Tensor:
    return _cached(env, ("command", command_name), lambda: env.command_manager.get_command(command_name))


def _static_flag(env, command_name: str) -> torch.Tensor:
    """根据 command 判断当前是否处于“需要行走”的状态。

    原始 RoboTamer 在低速/站立时会关闭部分相位相关 reward，避免机器人为了刷相位奖励而原地乱摆。
    """
    return _cached(env, ("static_flag", command_name), lambda: (torch.norm(_command(env, command_name)[:, :2], dim=1) >= 0.15).float())


def _lin_vel_norm(env, command_name: str) -> torch.Tensor:
    """速度相关 reward/penalty 的归一化因子。

    command 越小，某些姿态/关节惩罚越强；command 较大时放宽一点，允许迈步产生必要摆动。
    """
    return _cached(env, ("lin_vel_norm", command_name), lambda: torch.clamp(torch.abs(_command(env, command_name)[:, 0]), min=0.3, max=2.0) + 0.2)


def _yaw_rate_norm(env, command_name: str) -> torch.Tensor:
    """yaw rate 相关 reward/penalty 的归一化因子。"""
    return _cached(env, ("yaw_rate_norm", command_name), lambda: torch.clamp(torch.abs(_command(env, command_name)[:, 1]), min=0.3, max=1.5) + 0.2)


def _base_rp(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """由 projected gravity 估算 base roll/pitch。"""
    def _compute():
        robot = _robot(env, asset_cfg)
        gravity = robot.data.projected_gravity_b
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        pitch = torch.atan2(gravity[:, 0], torch.sqrt(gravity[:, 1] ** 2 + gravity[:, 2] ** 2))
        return torch.stack([roll, pitch], dim=1)

    return _cached(env, ("base_rp", asset_cfg.name), _compute)


def _balance_rew(env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """原始 RoboTamer 风格的平衡调制项。

    它同时考虑 base 高度和 roll/pitch 倾斜。很多 penalty 会乘这个值：机器人越接近平衡，
    penalty 越正常生效；严重失衡时防止某些项数值主导整个 episode。
    """
    def _compute():
        robot = _robot(env, asset_cfg)
        lin_norm = _lin_vel_norm(env, command_name)
        base_height = _base_height_relative(env, robot)
        base_height_rew = torch.exp(-70.0 * torch.square(base_height - 0.45))
        tilt = torch.norm(_base_rp(env, asset_cfg), dim=1)
        return 0.5 * (base_height_rew * torch.exp(-torch.clamp(5.0 / lin_norm, min=2.0, max=8.0) * tilt) + 1.0)

    return _cached(env, ("balance_rew", command_name, asset_cfg.name), _compute)


def _foot_forces(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    return _cached(env, ("foot_forces", sensor_cfg.name, _body_key(sensor_cfg.body_ids)), lambda: robo_state.foot_forces_filtered(env, sensor_cfg))


def _base_pos_heading(robot) -> torch.Tensor:
    env = getattr(robot, "_qmini_robo_tamer_env", None)
    if env is None:
        return robo_state.base_pos_heading(robot)
    return _cached(env, ("base_pos_heading", id(robot)), lambda: robo_state.base_pos_heading(robot))


def _foot_pos_heading(robot, foot_ids) -> torch.Tensor:
    env = getattr(robot, "_qmini_robo_tamer_env", None)
    if env is None:
        return robo_state.foot_pos_heading(robot, foot_ids)
    return _cached(env, ("foot_pos_heading", id(robot), _body_key(foot_ids)), lambda: robo_state.foot_pos_heading(robot, foot_ids))


def _foot_vel_heading(robot, foot_ids) -> torch.Tensor:
    env = getattr(robot, "_qmini_robo_tamer_env", None)
    if env is None:
        return robo_state.foot_vel_heading(robot, foot_ids)
    return _cached(env, ("foot_vel_heading", id(robot), _body_key(foot_ids)), lambda: robo_state.foot_vel_heading(robot, foot_ids))


def _foot_height_relative(env, robot, foot_ids) -> torch.Tensor:
    return _cached(env, ("foot_height_relative", id(robot), _body_key(foot_ids)), lambda: robo_state.foot_height_relative(env, robot, foot_ids))


def _base_height_relative(env, robot) -> torch.Tensor:
    return _cached(env, ("base_height_relative", id(robot)), lambda: robo_state.base_height_relative(env, robot))


def _foot_euler(robot, foot_ids) -> torch.Tensor:
    env = getattr(robot, "_qmini_robo_tamer_env", None)
    if env is None:
        return robo_state.foot_euler(robot, foot_ids)
    return _cached(env, ("foot_euler", id(robot), _body_key(foot_ids)), lambda: robo_state.foot_euler(robot, foot_ids))


def _support_mask(env, action_name: str) -> torch.Tensor:
    """根据 gait phase 判断每只脚是否处于期望支撑相。

    返回 shape=[num_envs, 2] 的 bool tensor，列 0/1 分别对应左脚/右脚。原始 RoboTamer
    约定 phase 在 [0, 1.2*pi) 为支撑相，其余为摆动相。
    """
    action = _action(env, action_name)
    return _cached(env, ("support_mask", action_name), lambda: (action.phase >= 0.0) & (action.phase < 1.2 * torch.pi))


def track_lin_vel_x_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """x 方向速度跟踪 reward，使用 command-dependent scale。"""
    robot = _robot(env, asset_cfg)
    cmd = env.command_manager.get_command(command_name)
    lin_norm = _lin_vel_norm(env, command_name)
    # scale 随 command 大小变化：低速时跟踪误差更严格，高速时允许一定动态误差。
    scale = torch.clamp(5.0 / lin_norm, min=2.0, max=10.0)
    return torch.exp(-scale * torch.square(cmd[:, 0] - robot.data.root_lin_vel_b[:, 0]))


def track_yaw_rate_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """yaw rate 跟踪 reward，鼓励机器人按指令转向。"""
    robot = _robot(env, asset_cfg)
    cmd = env.command_manager.get_command(command_name)
    yaw_norm = _yaw_rate_norm(env, command_name)
    scale = torch.clamp(2.0 / yaw_norm, min=2.0, max=6.0)
    return torch.exp(-scale * torch.square(cmd[:, 1] - robot.data.root_ang_vel_b[:, 2]))


def base_height_exp(env, target_height: float, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Base height reward using terrain-relative height on generated terrain."""
    robot = _robot(env, asset_cfg)
    base_height = _base_height_relative(env, robot)
    return torch.exp(-70.0 * torch.square(base_height - target_height))


def base_height_below(env, minimum_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    return _base_height_relative(env, robot) < minimum_height


def flat_orientation_exp(env, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _balance_rew(env, "gait_command", asset_cfg)


def joint_target_error_l2(env, action_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """实际关节位置和 action 目标之间的误差。

    这个项太大通常说明腿“跟不上”策略给的目标，可能是力矩/PD 太软、目标变化太快或接触冲击过大。
    """
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    joint_pos = robot.data.joint_pos[:, action.joint_ids]
    err = torch.sum(torch.square(action.joint_act - joint_pos), dim=1)
    return 0.4 * err * torch.clamp(1.0 / _lin_vel_norm(env, "gait_command"), 0.0, 1.0) * _balance_rew(env, "gait_command", asset_cfg)


def joint_vel_l2(env, action_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """关节速度惩罚，抑制抖动和高频摆腿。"""
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    joint_vel = robot.data.joint_vel[:, action.joint_ids]
    base = 0.4 * torch.sum(torch.square(joint_vel), dim=1)
    hip_yaw_roll = torch.sum(torch.square(joint_vel[:, [0, 1, 5, 6]]), dim=1)
    return (base + hip_yaw_roll) * torch.clamp(1.0 / _lin_vel_norm(env, "gait_command"), 0.0, 1.0) * _balance_rew(env, "gait_command", asset_cfg)


def joint_torque_l2(env, action_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    return torch.sum(torch.square(robot.data.applied_torque[:, action.joint_ids]), dim=1)


def joint_torque_over_limit_l1(env, action_name: str, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """只惩罚超过 actuator effort limit 的力矩部分。

    相比直接惩罚 torque^2，这更接近原版 RoboTamer，也不会过度压低正常迈步所需力矩。
    """
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    torque = torch.abs(robot.data.applied_torque[:, action.joint_ids])
    # applied_torque 是 IsaacLab/PhysX 当前实际施加到关节的力矩，不是 policy 直接输出。
    limit = None
    for actuator in robot.actuators.values():
        if hasattr(actuator, "effort_limit"):
            limit = actuator.effort_limit
            break
    if limit is None:
        limit = torch.full_like(torque, 89.0)
    lin_norm = _lin_vel_norm(env, command_name)
    return 0.4 * torch.clamp(1.0 / lin_norm, min=0.0, max=2.0) * torch.sum(torch.clamp(torque - limit, min=0.0), dim=1) * _static_flag(env, command_name)


def action_smoothness_l2(env, action_name: str, command_name: str = "gait_command") -> torch.Tensor:
    """关节目标二阶差分惩罚，减少目标轨迹突变。"""
    action = _action(env, action_name)
    smooth = torch.norm(action.prev_prev_joint_act - 2.0 * action.prev_joint_act + action.joint_act, dim=1)
    return 0.3 * smooth * torch.clamp(1.0 / _lin_vel_norm(env, command_name), 0.0, 2.0) * _balance_rew(env, command_name)


def phase_contact_alignment(env, action_name: str, sensor_cfg: SceneEntityCfg, support_threshold: float = 10.0) -> torch.Tensor:
    """脚相位和真实接触的一致性。

    phase 在支撑区间时希望脚接触地面，在摆动区间时希望离地。
    """
    action = _action(env, action_name)
    forces = _foot_forces(env, sensor_cfg)
    # forces 来自 ContactSensor 的 net_forces_w_history，经 state.py 加噪/滤波后得到 shape=[num_envs, 2]。
    in_contact = forces > support_threshold
    support_mask = (action.phase >= 0.0) & (action.phase < 1.2 * torch.pi)
    return torch.mean((in_contact == support_mask).float(), dim=1)


def feet_slide_l2(
    env,
    sensor_cfg: SceneEntityCfg,
    feet_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*ankle.*"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """脚底滑移相关 reward/penalty。

    该项在 heading frame 中计算脚速度：摆动脚沿指令方向前摆给正向项，支撑脚水平滑动给惩罚。
    """
    robot = _robot(env, asset_cfg)
    command = _command(env, "gait_command")
    static = _static_flag(env, "gait_command").unsqueeze(1)
    lin_norm = _lin_vel_norm(env, "gait_command").unsqueeze(1)
    support = _support_mask(env, "robo_tamer_action").float()
    swing = 1.0 - support
    foot_vel = _foot_vel_heading(robot, feet_cfg.body_ids)
    foot_height = torch.abs(_foot_height_relative(env, robot, feet_cfg.body_ids)) + 0.03
    # foot_vel/foot_height 都按脚端顺序 [left, right] 排列。height 加 0.03 是为了避免除以过小高度导致数值爆炸。
    swing_forward = 2.0 * torch.clamp(
        lin_norm * torch.sum(foot_vel[..., 0] * torch.sign(command[:, [0]]) * swing, dim=1, keepdim=True), min=0.0, max=1.0
    ) * static
    # swing_forward 奖励摆动脚沿 command 方向前摆；lateral_penalty 惩罚脚端横向速度。
    lateral_penalty = -0.5 * torch.norm(torch.abs(foot_vel[..., 1]), dim=1, keepdim=True) * static
    stand_motion = 0.3 * torch.norm(torch.norm(foot_vel[..., :2], dim=-1), dim=1, keepdim=True) * (static - 1.0)
    support_slip = -0.3 / lin_norm * torch.norm(0.1 * torch.norm(foot_vel[..., :2], dim=-1) / foot_height * support, dim=1, keepdim=True) * static
    # support_slip 惩罚支撑脚贴地时仍在水平滑动，是防止“滑步”的关键项。
    reward = (swing_forward + lateral_penalty + stand_motion + support_slip).squeeze(1) * _balance_rew(env, "gait_command", asset_cfg)
    return torch.clamp(reward, min=-4.0, max=5.0)


def stand_joint_deviation_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    """低速/站立 command 下，约束关节目标不要远离参考站立姿态。"""
    action = _action(env, action_name)
    cmd = env.command_manager.get_command(command_name)
    stand_weight = (torch.norm(cmd[:, :2], dim=1) < 0.15).float()
    return torch.sum(torch.square(action.joint_act - action.ref_joint_pos), dim=1) * stand_weight


def robo_tamer_action_constraint(env, action_name: str, command_name: str) -> torch.Tensor:
    """Original BIRL action constraint around the reference standing pose."""
    action = _action(env, action_name)
    lin_norm = _lin_vel_norm(env, command_name)
    static = _static_flag(env, command_name)
    error = action.joint_act - action.ref_joint_pos
    rew = -0.1 * torch.clamp(1.0 / lin_norm, 0.0, 1.0) * torch.norm(error, dim=1)
    rew += -3.0 * torch.norm(error[:, [0, 1, 5, 6]], dim=1) * static
    return rew * _balance_rew(env, command_name)


def robo_tamer_static_action_constraint(
    env,
    action_name: str,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Original BIRL support-leg/static joint posture constraint."""
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    lin_norm = _lin_vel_norm(env, command_name)
    static = _static_flag(env, command_name)
    joint_pos = robot.data.joint_pos[:, action.joint_ids]
    support_contact = (_foot_forces(env, sensor_cfg) >= 10.0).float()
    action_error = action.joint_act - action.ref_joint_pos
    rew = -0.1 * torch.clamp(1.0 / lin_norm, 0.0, 1.0) * torch.sum(torch.square(action_error), dim=1) * static
    rew += -static * torch.clamp(1.0 / lin_norm, 0.0, 1.0) * torch.sum(
        torch.square((joint_pos - action.ref_joint_pos)[:, :5] * support_contact[:, [0]]), dim=1
    )
    rew += -static * torch.clamp(1.0 / lin_norm, 0.0, 1.0) * torch.sum(
        torch.square((joint_pos - action.ref_joint_pos)[:, 5:] * support_contact[:, [1]]), dim=1
    )
    return rew * _balance_rew(env, command_name, asset_cfg)


def action_deviation_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    action = _action(env, action_name)
    lin_norm = _lin_vel_norm(env, command_name)
    return torch.sum(torch.square(action.joint_act - action.ref_joint_pos), dim=1) * torch.clamp(1.0 / lin_norm, 0.0, 1.0)


def support_joint_deviation_l2(
    env,
    action_name: str,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """支撑脚所在腿的关节姿态约束。

    当某只脚接触地面时，惩罚该侧腿偏离参考姿态过大，减少叉腿、膝盖塌陷等局部稳定解。
    """
    robot = _robot(env, asset_cfg)
    action = _action(env, action_name)
    joint_pos = robot.data.joint_pos[:, action.joint_ids]
    forces = _foot_forces(env, sensor_cfg)
    support_contact = (forces >= 10.0).float()
    # support_contact 是真实接触判断；与 _support_mask 的期望支撑相不同，这里只在脚确实接触时约束该侧腿。
    left_error = torch.sum(torch.square(joint_pos[:, :5] - action.ref_joint_pos[:, :5]), dim=1) * support_contact[:, 0]
    right_error = torch.sum(torch.square(joint_pos[:, 5:] - action.ref_joint_pos[:, 5:]), dim=1) * support_contact[:, 1]
    lin_norm = _lin_vel_norm(env, command_name)
    return (left_error + right_error) * _static_flag(env, command_name) * torch.clamp(1.0 / lin_norm, 0.0, 1.0)


def lateral_lin_vel_exp(env, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """横向速度约束，减少无指令侧滑。"""
    robot = _robot(env, asset_cfg)
    lin_norm = _lin_vel_norm(env, command_name)
    scale = torch.clamp(5.0 / lin_norm, min=3.0, max=15.0)
    reward = torch.exp(-scale * torch.square(robot.data.root_lin_vel_b[:, 1]))
    reward = reward - 0.6 / lin_norm * torch.abs(robot.data.root_lin_vel_b[:, 1]) * _static_flag(env, command_name)
    return torch.clamp(reward, min=-4.0, max=5.0)


def vertical_lin_vel_exp(env, std: float, command_name: str = "gait_command", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """竖直速度约束，减少跳跃/跌落式运动。"""
    robot = _robot(env, asset_cfg)
    lin_norm = _lin_vel_norm(env, command_name)
    scale = torch.clamp(5.0 / lin_norm, min=2.0, max=10.0)
    reward = torch.exp(-scale * torch.square(robot.data.root_lin_vel_b[:, 2]))
    reward = reward - 0.2 / lin_norm * torch.norm(robot.data.root_lin_vel_b[:, 1:], dim=1) * _static_flag(env, command_name)
    return torch.clamp(reward, min=-4.0, max=5.0)


def base_ang_vel_xy_exp(env, std: float, command_name: str = "gait_command", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    lin_norm = _lin_vel_norm(env, command_name)
    scale = torch.clamp(2.0 / lin_norm, min=0.7, max=6.0)
    return torch.exp(-scale * torch.sum(torch.square(robot.data.root_ang_vel_b[:, :2]), dim=1))


def base_twist_l2(env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return torch.norm(_base_rp(env, asset_cfg), dim=1) * _balance_rew(env, command_name, asset_cfg)


def base_acc_l2(env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """base 加速度惩罚。

    从 action term 的延迟/noisy history 中读取 base_acc，使 reward 使用的状态来源更接近 observation。
    """
    robot = _robot(env, asset_cfg)
    lin_norm = _lin_vel_norm(env, command_name)
    static = _static_flag(env, command_name)
    action = _action(env, "robo_tamer_action")
    base_acc = action.delayed_physics_observation("base_acc", torch.zeros(env.num_envs, 3, device=env.device), (20, 50))
    acc_error = (base_acc - torch.tensor([0.0, 0.0, 9.81], device=env.device).unsqueeze(0)) * 0.1
    return 0.4 * torch.norm(acc_error, dim=1) / lin_norm * static * _balance_rew(env, command_name, asset_cfg)


def leg_width_l1(
    env,
    target_width: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """脚距约束，防止训练过程中双腿过度叉开来获得静态稳定。"""
    robot = _robot(env, asset_cfg)
    foot_y = _foot_pos_heading(robot, sensor_cfg.body_ids)[..., 1]
    base_y = _base_pos_heading(robot)[:, [1]]
    # foot_y/base_y 都在 heading frame 中，目标是左右脚相对 base 的横向距离接近 target_width。
    return torch.norm(torch.abs(foot_y - base_y) - target_width, dim=1) * _balance_rew(env, "gait_command", asset_cfg)


def hip_yaw_roll_deviation_l2(env, action_name: str) -> torch.Tensor:
    action = _action(env, action_name)
    idx = torch.tensor([0, 1, 5, 6], device=env.device)
    return torch.sum(torch.square(action.joint_act[:, idx] - action.ref_joint_pos[:, idx]), dim=1)


def action_value_l2(env, action_name: str) -> torch.Tensor:
    """网络关节增量输出幅值惩罚，防止长期饱和。"""
    action = _action(env, action_name)
    return torch.clamp(torch.sum(torch.square(action.scaled_net_out[:, 2:]), dim=1), max=2500.0)


def action_value_balanced_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    return action_value_l2(env, action_name) * torch.clamp(1.0 / _lin_vel_norm(env, command_name), 0.0, 1.0) * _balance_rew(env, command_name)


def net_output_smoothness_l2(env, action_name: str) -> torch.Tensor:
    """网络输出二阶差分惩罚。和 action_smoothness 不同，这里直接作用在网络输出空间。"""
    action = _action(env, action_name)
    second_diff = action.prev_prev_net_out - 2.0 * action.prev_net_out + action.scaled_net_out
    return torch.clamp(torch.sum(torch.square(second_diff[:, 2:]), dim=1), max=2500.0)


def net_output_smoothness_balanced_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    return net_output_smoothness_l2(env, action_name) * torch.clamp(1.0 / _lin_vel_norm(env, command_name), 0.0, 2.0) * _balance_rew(env, command_name)


def phase_frequency_smoothness_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    action = _action(env, action_name)
    static = _static_flag(env, command_name)
    second_diff = action.prev_prev_net_out - 2.0 * action.prev_net_out + action.scaled_net_out
    return torch.norm(second_diff[:, :2], dim=1) * torch.clamp(1.0 / _lin_vel_norm(env, command_name), 0.0, 1.0) * static


def support_phase_frequency_l2(env, action_name: str, command_name: str) -> torch.Tensor:
    action = _action(env, action_name)
    static = _static_flag(env, command_name)
    support = _support_mask(env, action_name).float()
    return torch.sum(torch.square(action.scaled_net_out[:, :2] * support), dim=1) * torch.clamp(1.0 / _lin_vel_norm(env, command_name), 0.0, 1.0) * static


def foot_clearance_alignment(env, action_name: str, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    forces = _foot_forces(env, sensor_cfg)
    swing = ~_support_mask(env, action_name)
    clear = forces < 1.0
    return torch.mean((clear & swing).float(), dim=1) * _static_flag(env, command_name)


def foot_support_alignment(env, action_name: str, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    forces = _foot_forces(env, sensor_cfg)
    support = _support_mask(env, action_name)
    static = _static_flag(env, command_name)
    return torch.mean(((forces >= 10.0) & support).float(), dim=1) * static


def swing_foot_height(
    env,
    action_name: str,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    contact_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*ankle.*"),
    target_height: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """摆动脚高度 reward。

    摆动相希望脚抬高到约 5cm；支撑相或已经接触地面的脚不希望抬得过高。当前高度使用
    terrain-relative 计算，平地时等价于 world z 减地面高度。
    """
    robot = _robot(env, asset_cfg)
    support = _support_mask(env, action_name).float()
    swing = 1.0 - support
    static = _static_flag(env, command_name).unsqueeze(1)
    foot_height = _foot_height_relative(env, robot, sensor_cfg.body_ids)
    support_contact = (_foot_forces(env, contact_cfg) >= 10.0).float()
    # foot_height 是脚相对地形高度，shape=[num_envs, 2]。当前平地时地形高度为 0。
    foot_height_score = 40.0 * torch.clamp(foot_height, min=0.0, max=0.05)
    reward = torch.sum(swing * foot_height_score, dim=1, keepdim=True).clamp(max=2.0) * static
    # 第一项奖励摆动脚抬高，但单步最多给 2，避免抬脚过高刷分。
    reward += -20.0 * torch.sum(torch.clamp(foot_height - 0.06, min=0.0), dim=1, keepdim=True)
    # 第二项惩罚超过 6cm 的过高抬脚。
    reward += -0.2 * torch.sum(support * foot_height_score, dim=1, keepdim=True) * static
    reward += -0.2 * torch.sum(support_contact * foot_height_score, dim=1, keepdim=True) * static
    # 后两项惩罚支撑相/真实接触中的脚被抬高，防止支撑脚离地导致不稳定。
    return reward.squeeze(1)


def foot_phase_opposition(env, action_name: str, command_name: str) -> torch.Tensor:
    action = _action(env, action_name)
    static = _static_flag(env, command_name)
    sin_err = torch.sin(action.phase[:, 0]) + torch.sin(action.phase[:, 1])
    cos_err = torch.cos(action.phase[:, 0]) + torch.cos(action.phase[:, 1])
    return (torch.square(sin_err) + torch.square(cos_err)) * static


def foot_vertical_velocity_l2(
    env,
    action_name: str,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """脚端竖直速度惩罚。

    重点惩罚支撑相脚向下砸地，以及站立时脚端无意义的上下运动。
    """
    robot = _robot(env, asset_cfg)
    static = _static_flag(env, command_name).unsqueeze(1)
    lin_norm = _lin_vel_norm(env, command_name).unsqueeze(1)
    foot_vz = _foot_vel_heading(robot, sensor_cfg.body_ids)[..., 2]
    foot_height = torch.abs(_foot_height_relative(env, robot, sensor_cfg.body_ids)) + 0.03
    # 这里只惩罚 foot_vz 的负方向，即脚向下砸地/下落速度；向上摆腿不直接惩罚。
    support_penalty = 0.1 * torch.clamp(1.0 / lin_norm, min=0.0, max=1.0) * torch.norm(torch.clamp(foot_vz, max=0.0) / foot_height, dim=1, keepdim=True) * static
    stand_term = -0.8 * torch.clamp(1.0 / lin_norm, min=0.0, max=1.0) * torch.norm(torch.clamp(foot_vz, max=0.0), dim=1, keepdim=True) * (static - 1.0)
    return (support_penalty + stand_term).squeeze(1) * _balance_rew(env, command_name, asset_cfg)


def foot_acc_l2(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    foot_vel = _foot_vel_heading(robot, sensor_cfg.body_ids)
    return 0.4 * torch.norm(foot_vel[..., 2], dim=1) * torch.clamp(1.0 / _lin_vel_norm(env, "gait_command"), 0.0, 2.0) * _balance_rew(env, "gait_command", asset_cfg)


def foot_contact_force_l2(env, action_name: str, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """接触力惩罚。

    摆动相出现接触力会被惩罚；支撑相允许一定接触力，但过大冲击也会被惩罚。
    """
    forces = _foot_forces(env, sensor_cfg)
    support = _support_mask(env, action_name).float()
    swing = 1.0 - support
    static = _static_flag(env, command_name).unsqueeze(1)
    swing_force = forces * swing * static
    # 摆动相有接触力通常代表拖脚/踢地，因此直接惩罚。
    support_force_error = torch.clamp(torch.abs(forces - 55.0) - 55.0, min=0.0) * support
    # 支撑相以约 55N 为中心做宽容区间，超过较多才惩罚，避免正常承重被过度压制。
    return torch.norm(swing_force, dim=1) + torch.norm(support_force_error, dim=1)


def foot_contact_force_change_l2(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """相邻步接触力变化惩罚，用来抑制脚底冲击和接触抖动。"""
    current = _foot_forces(env, sensor_cfg)
    previous = robo_state.previous_foot_forces_filtered(env, current)
    lin_norm = _lin_vel_norm(env, "gait_command")
    return 0.1 * torch.clamp(1.0 / lin_norm, min=0.0, max=1.5) * torch.norm(current - previous, dim=1) / 100.0 * _balance_rew(env, "gait_command")


def feet_yaw_pitch_rate_l2(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """脚端 pitch/yaw 姿态惩罚，减少脚掌姿态过度扭转。"""
    robot = _robot(env, asset_cfg)
    foot_euler = _foot_euler(robot, sensor_cfg.body_ids)
    # Original BIRL used pitch columns [1, 4] from flattened foot_euler.
    return torch.norm(foot_euler[..., 1], dim=1) * _balance_rew(env, "gait_command", asset_cfg)


def robo_tamer_phase_frequency(env, action_name: str, command_name: str) -> torch.Tensor:
    """Original BIRL pmf reward for phase-frequency smoothness and support phase suppression."""
    action = _action(env, action_name)
    lin_norm = _lin_vel_norm(env, command_name)
    static = _static_flag(env, command_name)
    second_diff = action.prev_prev_net_out - 2.0 * action.prev_net_out + action.scaled_net_out
    support = _support_mask(env, action_name).float()
    penalty = 0.02 * torch.clamp(1.0 / lin_norm, min=0.0, max=1.0) * torch.norm(second_diff[:, :2], dim=1)
    penalty += 0.5 * torch.clamp(1.0 / lin_norm, 0.0, 1.0) * torch.norm(action.scaled_net_out[:, :2] * support, dim=1) ** 2
    return penalty * static * _balance_rew(env, command_name)
