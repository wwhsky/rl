"""Command generators for QMINI manager-based locomotion.

command 是 RL 任务里的“外部目标”。当前 Qmini RoboTamer 任务只采样两个量：
前进速度 vx 和 yaw 角速度。policy observation 和 reward 都会读取这个 command，
从而训练出可按速度指令行走/转向的策略。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass


class QminiGaitCommand(CommandTerm):
    """匹配原始 RoboTamer 的 vx/yaw command sampler。"""

    cfg: "QminiGaitCommandCfg"

    def __init__(self, cfg: "QminiGaitCommandCfg", env):
        super().__init__(cfg, env)
        # command_buffer 保留 4 维是为了和一些原始接口/扩展接口兼容；当前只使用前两维。
        self.command_buffer = torch.zeros(self.num_envs, 4, device=self.device)  # vx, yaw_rate, reserved, reserved
        self.metrics["lin_vel_x_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["yaw_rate_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.command_buffer

    def _resample_command(self, env_ids: Sequence[int]):
        """按固定时间间隔为指定环境重新采样速度指令。"""
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        r = torch.empty(len(env_ids), device=self.device)
        self.command_buffer[env_ids, 0] = r.uniform_(*self.cfg.lin_vel_x_range)
        self.command_buffer[env_ids, 1] = r.uniform_(*self.cfg.yaw_rate_range)
        self.command_buffer[env_ids, 2:] = 0.0

        # Match the original IsaacGym RoboTamer sampler: keep a fixed block of
        # environments at zero command and suppress tiny commands below 0.15.
        num_static = min(self.cfg.num_static_envs, self.num_envs)
        if num_static > 0:
            self.command_buffer[:num_static, [0, 1]] = 0.0
        static = torch.norm(self.command_buffer[env_ids, :2], dim=1, keepdim=True) >= self.cfg.static_threshold
        self.command_buffer[env_ids, :2] *= static.float()
        vx_active = torch.abs(self.command_buffer[env_ids, 0:1]) >= self.cfg.static_threshold
        yaw_active = torch.abs(self.command_buffer[env_ids, 1:2]) >= self.cfg.static_threshold
        self.command_buffer[env_ids, 0:1] *= vx_active.float()
        self.command_buffer[env_ids, 1:2] *= yaw_active.float()

    def _update_command(self):
        # 当前 command 是 piecewise constant，不需要每步连续更新。
        pass

    def _update_metrics(self):
        # metrics 会出现在训练日志里，用于观察速度/yaw 跟踪误差是否下降。
        robot = self._env.scene[self.cfg.asset_name]
        self.metrics["lin_vel_x_error"] = torch.abs(self.command_buffer[:, 0] - robot.data.root_lin_vel_b[:, 0])
        self.metrics["yaw_rate_error"] = torch.abs(self.command_buffer[:, 1] - robot.data.root_ang_vel_b[:, 2])


@configclass
class QminiGaitCommandCfg(CommandTermCfg):
    """Qmini gait command 的配置范围。"""

    class_type: type = QminiGaitCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (5.0, 5.0)
    lin_vel_x_range: tuple[float, float] = (-0.3, 0.7)
    yaw_rate_range: tuple[float, float] = (-1.0, 1.0)
    num_static_envs: int = 96
    static_threshold: float = 0.15
