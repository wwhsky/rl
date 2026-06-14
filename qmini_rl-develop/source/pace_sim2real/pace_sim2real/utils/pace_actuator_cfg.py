# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

from __future__ import annotations
import torch

from isaaclab.utils import configclass

from isaaclab.actuators import DCMotorCfg
from pace_sim2real.utils import pace_actuator


@configclass
class PaceDCMotorCfg(DCMotorCfg):
    """PACE 直流电机执行器的配置类。

    Isaac Lab 里的 actuator 通常由一个 `Cfg` 类描述，再由 `class_type` 指定真正要
    实例化的执行器类。这里继承基础的 :class:`DCMotorCfg`，保留原本的 stiffness、
    damping、effort_limit、velocity_limit 等电机/PD 参数，同时增加 PACE 需要的
    编码器偏置和最大执行延迟。

    这个配置会在机器人资产配置里使用，例如：

    - PACE 辨识：固定基座，给关节施加 chirp 轨迹，辨识 armature/friction/bias/delay。
    - RL 训练：浮动基座，使用同一个执行器模型，并可在 reset 时随机化这些参数。
    """

    # 告诉 Isaac Lab：看到这个 cfg 时，要创建 `PaceDCMotor`，而不是默认的 `DCMotor`。
    class_type: type = pace_actuator.PaceDCMotor

    # 编码器零点偏置，单位 rad。可以是：
    # - 一个 float：所有关节共用同一个 bias；
    # - 一个 dict：按关节名正则分别指定；
    # - None：等价于 0。
    # 运行时也可以通过 `PaceDCMotor.update_encoder_bias(...)` 动态更新。
    encoder_bias: dict[str, float] | float | None = 0.0

    # 执行延迟缓冲区的最大容量，单位是仿真 step。
    # 例如仿真 dt=0.0025 时，max_delay=10 表示最多支持 25ms 延迟。
    # 实际每个环境使用多少步延迟，可以运行时通过 `update_time_lags(...)` 设置。
    max_delay: torch.int | None = 0

    # 原始 RoboTamer 的 effort PD 里还有三个直接作用在最终力矩上的项：
    # - torque_scale：每个环境/关节的最终力矩缩放，对应原始 `tau_gains` 随机化；
    # - joint_effort_offset：固定力矩前馈偏置，对应原始 `joint_tor_offset`；
    # - joint_velocity_friction：速度符号相关的库仑摩擦/补偿项，对应原始
    #   `-3.5 * sign(joint_vel) * joint_vel_sign`。
    torque_scale: dict[str, float] | float | None = 1.0
    joint_effort_offset: dict[str, float] | float | None = 0.0
    joint_velocity_friction: dict[str, float] | float | None = 0.0

    # 训练时可切换到更接近原始 RoboTamer/IsaacGym 的裸 effort PD：
    # tau = kp * (q_des - q_measured) - kd * qd + offset - friction * sign(qd)
    # 然后只按 effort_limit 裁剪，不使用 DCMotor 的速度相关饱和曲线。
    # PACE 的 encoder_bias / delay / torque_scale 仍然保留，因此辨识结果仍可参与训练。
    use_robo_tamer_effort_pd: bool = False
