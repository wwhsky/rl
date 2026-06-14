# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.actuators import DCMotor
from isaaclab.utils.types import ArticulationActions
from isaaclab.utils import DelayBuffer
if TYPE_CHECKING:
    # 只在类型检查阶段导入，避免运行时出现循环 import。
    from .pace_actuator_cfg import PaceDCMotorCfg


class PaceDCMotor(DCMotor):
    """带编码器偏置和力矩延迟的 PACE 直流电机模型。

    这个类继承 Isaac Lab 的 :class:`DCMotor`。基础 `DCMotor` 会根据目标关节位置、
    当前关节位置和关节速度计算 PD 力矩，并考虑电机力矩/速度饱和。PACE 在此基础上
    增加两个用于 sim-to-real 的非理想因素：

    1. `encoder_bias`：模拟编码器零点误差。控制器看到的关节角不是仿真真实角度，
       而是 `joint_pos - encoder_bias`。这样可以模拟实机上编码器标定不准的情况。
    2. `torques_delay_buffer`：模拟执行延迟。PD 算出的力矩不会立即作用到关节，
       而是经过若干个仿真 step 的延迟后再输出。

    注意：这里的 `encoder_bias` 是执行器/传感器模型里的偏置，和轨迹生成时的
    `trajectory_bias`、仿真/实机坐标补偿 offset 不是同一个概念。
    """

    cfg: PaceDCMotorCfg

    def __init__(self, cfg: PaceDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # 如果用户直接给每个关节一个 bias 列表，长度必须和该 actuator 管辖的关节数一致。
        # 如果是 float 或 dict，则交给 Isaac Lab 的参数解析逻辑按关节名展开。
        if isinstance(cfg.encoder_bias, (list, tuple)):
            if len(cfg.encoder_bias) != self.num_joints:
                raise ValueError(
                    f"encoder_bias must have {self.num_joints} elements (one per joint), "
                    f"but got {len(cfg.encoder_bias)}: {cfg.encoder_bias}"
                )
        # `_parse_joint_parameter` 是 Isaac Lab actuator 的工具函数：它能把 float / dict / list
        # 解析成形状适合当前 actuator 的 tensor。
        self.encoder_bias = self._parse_joint_parameter(cfg.encoder_bias, 0.0)
        self.torque_scale = self._parse_joint_parameter(cfg.torque_scale, 1.0)
        self.joint_effort_offset = self._parse_joint_parameter(cfg.joint_effort_offset, 0.0)
        self.joint_velocity_friction = self._parse_joint_parameter(cfg.joint_velocity_friction, 0.0)

        # DelayBuffer 以“环境”为 batch 维度保存历史力矩。`max_delay + 1` 是因为 delay=0
        # 也需要一个当前值槽位；真正每个环境使用多少步延迟由 `set_time_lag` 决定。
        self.torques_delay_buffer = DelayBuffer(cfg.max_delay + 1, self._num_envs, device=self._device)
        self.torques_delay_buffer.set_time_lag(cfg.max_delay, torch.arange(self._num_envs, device=self._device))

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # 环境 reset 时要清空延迟队列，避免上一段 episode 的历史力矩泄漏到新 episode。
        self.torques_delay_buffer.reset(env_ids)

    def update_encoder_bias(self, encoder_bias: torch.Tensor, env_ids: Sequence[int] | None = None):
        """更新编码器偏置。

        `env_ids=None` 时更新所有环境，常用于 PACE fit/data_collection 中一次性写入一批
        参数；传入 `env_ids` 时只更新指定环境，常用于 RL 训练 reset 时做 per-env 随机化。
        """
        if env_ids is None:
            self.encoder_bias = encoder_bias
            return
        self.encoder_bias[env_ids] = encoder_bias

    def update_time_lags(self, delay: int | torch.Tensor, env_ids: Sequence[int] | None = None):
        """更新执行延迟，单位是仿真 step。

        Isaac Lab 的 `DelayBuffer` 内部保存 delay 的 dtype 可能是 int32，而外部随机化常产生
        int64 tensor。这里先把 dtype/device 对齐，避免按 env 写入时发生类型不匹配。
        """
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self._device)
        if isinstance(delay, torch.Tensor):
            delay = delay.to(device=self._device, dtype=self.torques_delay_buffer._time_lags.dtype)
        self.torques_delay_buffer.set_time_lag(delay, env_ids)

    def update_torque_scale(self, torque_scale: torch.Tensor, env_ids: Sequence[int] | None = None):
        """更新最终力矩缩放，对应原始 RoboTamer 的 `tau_gains`。"""
        if env_ids is None:
            self.torque_scale = torque_scale
            return
        self.torque_scale[env_ids] = torque_scale

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        if self.cfg.use_robo_tamer_effort_pd:
            measured_joint_pos = joint_pos - self.encoder_bias
            joint_pos_error = control_action.joint_positions - measured_joint_pos
            joint_efforts = (
                self.stiffness * joint_pos_error
                - self.damping * joint_vel
                + self.joint_effort_offset
                - self.joint_velocity_friction * torch.sign(joint_vel)
            ) * self.torque_scale
            self.computed_effort = joint_efforts
            self.applied_effort = torch.clip(joint_efforts, min=-self.effort_limit, max=self.effort_limit)
            control_action.joint_efforts = self.torques_delay_buffer.compute(self.applied_effort)
            control_action.joint_positions = None
            control_action.joint_velocities = None
            return control_action

        # 第一步：用带编码器偏置的关节角计算基础 DCMotor 输出。
        # `joint_pos - encoder_bias` 表示控制器“看到”的编码器角度；仿真真实关节角仍是 joint_pos。
        control_action_sim = super().compute(control_action, joint_pos - self.encoder_bias, joint_vel)

        # 第二步：加入原始 RoboTamer effort PD 中的固定力矩偏置和速度符号摩擦补偿，
        # 再用 per-env/per-joint torque_scale 做最终力矩随机化。
        control_action_sim.joint_efforts = (
            control_action_sim.joint_efforts
            + self.joint_effort_offset
            - self.joint_velocity_friction * torch.sign(joint_vel)
        ) * self.torque_scale

        # 第三步：把 PD/DCMotor 算出的力矩送入延迟队列，取出经过 time lag 后的力矩。
        # 这样可以模拟控制计算、通讯、电机驱动等环节造成的执行延迟。
        control_action_sim.joint_efforts = self.torques_delay_buffer.compute(control_action_sim.joint_efforts)
        return control_action_sim
