"""Shared RoboTamer state helpers used by observations and rewards.

这个文件放 observation 和 reward 都会用到的状态处理函数，避免 critic、reward 各自维护
一套不一致的数据来源。尤其是脚端接触力滤波、heading frame 坐标变换、terrain-relative
脚高，这些都会直接影响步态 reward 和 critic 输入。
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import math as math_utils


def foot_forces_filtered(env, contact_cfg: SceneEntityCfg, noise_scale: float = 5.0, alpha: float = 1.0) -> torch.Tensor:
    """Return the shared noisy/filtered foot force used by both critic and rewards.

    原始 RoboTamer 会给 foot force 加一点噪声并维护滤波历史。这里把滤波结果缓存在 env 上，
    让 critic observation 和 reward 读取同一份接触信号，避免“critic 看到的接触”和
    “reward 使用的接触”不一致。
    """
    alpha = float(getattr(env, "_qmini_robo_tamer_foot_force_filter_alpha", alpha))
    contact_sensor: ContactSensor = env.scene.sensors[contact_cfg.name]
    force = torch.norm(contact_sensor.data.net_forces_w_history[:, :, contact_cfg.body_ids, :], dim=-1).max(dim=1)[0]
    counter = int(getattr(env, "common_step_counter", 0))

    filt = getattr(env, "_qmini_robo_tamer_foot_force_filter", None)
    last_step = getattr(env, "_qmini_robo_tamer_foot_force_filter_step", None)
    if filt is not None and filt.shape == force.shape and last_step == counter:
        return filt.clamp(min=0.0, max=1000.0)

    if filt is None or filt.shape != force.shape:
        filt = force.clone()
        env._qmini_robo_tamer_prev_foot_force_filter = filt.clone()

    noise = getattr(env, "_qmini_robo_tamer_foot_force_noise", None)
    if noise is None or noise.shape != force.shape:
        noise = noise_scale * (2.0 * torch.rand_like(force) - 1.0)
        env._qmini_robo_tamer_foot_force_noise = noise

    env._qmini_robo_tamer_prev_foot_force_filter = filt.clone()
    noisy_force = force + noise
    filt = (1.0 - alpha) * filt + alpha * noisy_force
    env._qmini_robo_tamer_foot_force_filter = filt
    env._qmini_robo_tamer_foot_force_filter_step = counter
    return filt.clamp(min=0.0, max=1000.0)


def previous_foot_forces_filtered(env, current: torch.Tensor | None = None) -> torch.Tensor:
    """Return the previous filtered force sample, initializing it from ``current`` when needed."""
    prev = getattr(env, "_qmini_robo_tamer_prev_foot_force_filter", None)
    if prev is None:
        if current is None:
            return torch.zeros(env.num_envs, 2, device=env.device)
        prev = current.clone()
        env._qmini_robo_tamer_prev_foot_force_filter = prev
    return prev


def base_pos_heading(robot) -> torch.Tensor:
    """把 base world position 旋转到 heading frame。"""
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w)
    return math_utils.quat_rotate_inverse(yaw_q, robot.data.root_pos_w)


def foot_pos_heading(robot, foot_ids) -> torch.Tensor:
    """把脚端 world position 表达到 heading frame。

    heading frame 只移除 yaw 朝向，不移除 roll/pitch。这样脚端前后/左右关系和机器人朝向绑定，
    reward 不会依赖全局世界坐标方向。
    """
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w)
    foot_pos = robot.data.body_pos_w[:, foot_ids].clone()
    foot_pos[..., 2] -= 0.1
    num_envs, num_feet, _ = foot_pos.shape
    yaw_q = yaw_q.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4)
    return math_utils.quat_apply_inverse(yaw_q, foot_pos.reshape(-1, 3)).reshape(num_envs, num_feet, 3)


def foot_vel_heading(robot, foot_ids) -> torch.Tensor:
    """把脚端 world linear velocity 表达到 heading frame。"""
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w)
    foot_vel = robot.data.body_lin_vel_w[:, foot_ids]
    num_envs, num_feet, _ = foot_vel.shape
    yaw_q = yaw_q.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4)
    return math_utils.quat_apply_inverse(yaw_q, foot_vel.reshape(-1, 3)).reshape(num_envs, num_feet, 3)


def terrain_height_at_points(env, points_w: torch.Tensor) -> torch.Tensor:
    """Best-effort terrain height query for generated terrain, with flat-ground fallback.

    IsaacLab's generated mesh terrain does not expose a universal per-point height API in every
    version.  For the current flat Qmini terrain this correctly returns 0.  If future terrain code
    attaches a callable query to the terrain object, this helper will use it automatically.
    """
    terrain = getattr(env.scene, "terrain", None)
    if terrain is None:
        return torch.zeros(points_w.shape[:-1], device=points_w.device)
    for name in ("get_height", "get_heights", "height_query"):
        query = getattr(terrain, name, None)
        if callable(query):
            try:
                height = query(points_w[..., :2].reshape(-1, 2)).reshape(points_w.shape[:-1])
                return height.to(device=points_w.device, dtype=points_w.dtype)
            except TypeError:
                pass
    for owner in (terrain, getattr(terrain, "terrain_generator", None), getattr(terrain, "cfg", None)):
        if owner is None:
            continue
        samples = None
        for name in ("height_samples", "heightsamples", "height_field_raw"):
            value = getattr(owner, name, None)
            if value is not None:
                samples = value
                break
        if samples is None:
            continue
        samples = torch.as_tensor(samples, device=points_w.device, dtype=points_w.dtype)
        if samples.ndim != 2:
            continue
        cfg = getattr(owner, "cfg", owner)
        horizontal_scale = float(getattr(cfg, "horizontal_scale", getattr(owner, "horizontal_scale", 0.1)))
        vertical_scale = float(getattr(cfg, "vertical_scale", getattr(owner, "vertical_scale", 1.0)))
        border = float(getattr(cfg, "border_width", getattr(cfg, "border_size", getattr(owner, "border_width", 0.0))))
        x = ((points_w[..., 0] + border) / horizontal_scale).long().clamp(0, samples.shape[0] - 1)
        y = ((points_w[..., 1] + border) / horizontal_scale).long().clamp(0, samples.shape[1] - 1)
        return samples[x, y] * vertical_scale
    return torch.zeros(points_w.shape[:-1], device=points_w.device, dtype=points_w.dtype)


def terrain_height_at_feet(env, foot_pos_w: torch.Tensor) -> torch.Tensor:
    return terrain_height_at_points(env, foot_pos_w)


def base_height_relative(env, robot) -> torch.Tensor:
    """Base/root height relative to the local terrain under the base."""
    base_pos_w = robot.data.root_pos_w
    terrain_h = terrain_height_at_points(env, base_pos_w)
    return base_pos_w[:, 2] - terrain_h


def foot_height_relative(env, robot, foot_ids) -> torch.Tensor:
    """脚端相对地形高度。

    目前平地训练时 terrain height 为 0；如果后续打开复杂地形，需要确认 terrain object
    是否提供可用的高度查询接口，否则摆动脚高度 reward 仍会按平地近似。
    """
    foot_pos_w = robot.data.body_pos_w[:, foot_ids]
    terrain_h = terrain_height_at_feet(env, foot_pos_w)
    return foot_pos_w[..., 2] - terrain_h - 0.1


def foot_euler(robot, foot_ids) -> torch.Tensor:
    """读取脚端刚体姿态欧拉角，用于脚掌 pitch/yaw 姿态惩罚。"""
    roll, pitch, yaw = math_utils.euler_xyz_from_quat(robot.data.body_quat_w[:, foot_ids].reshape(-1, 4))
    euler = torch.stack([math_utils.wrap_to_pi(roll), math_utils.wrap_to_pi(pitch), math_utils.wrap_to_pi(yaw)], dim=-1)
    return euler.reshape(robot.data.body_quat_w.shape[0], len(foot_ids), 3)
