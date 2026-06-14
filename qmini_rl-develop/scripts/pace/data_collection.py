# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""Collect Qmini chirp excitation data for PACE fitting.

输出 `time`、`dof_pos`、`des_dof_pos`，保存格式与实机采集数据一致，
后续由 `scripts/pace/fit.py` 读取进行参数辨识。
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# 命令行参数：选择任务并设置 chirp 频率/时长。
parser = argparse.ArgumentParser(description="Pace agent for Isaac Lab environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Pace-Qmini-v0", help="Name of the task.")
parser.add_argument("--min_frequency", type=float, default=0.1, help="Minimum frequency for the chirp signal in Hz.")
parser.add_argument("--max_frequency", type=float, default=10.0, help="Maximum frequency for the chirp signal in Hz.")
parser.add_argument("--duration", type=float, default=20.0, help="Duration of the chirp signal in seconds.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from torch import pi

import pace_sim2real.tasks  # noqa: F401
from pace_sim2real.utils import project_root


def main():
    # 1. 读取任务配置，默认是 Qmini。
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs
    )
    # 2. 创建 Isaac Lab 环境。
    env = gym.make(args_cli.task, cfg=env_cfg)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    # 3. 取出机器人对象，用于读写关节状态和物理参数。
    articulation = env.unwrapped.scene["robot"]

    # 4. 根据配置中的 joint_order 找到仿真内部 joint index。
    joint_order = env_cfg.sim2real.joint_order
    joint_ids = torch.tensor([articulation.joint_names.index(name) for name in joint_order], device=env.unwrapped.device)
    print(f"[INFO]: Articulation joint order: {articulation.joint_names}")
    print(f"[INFO]: Sim2real joint order: {joint_order}")
    print(f"[INFO]: Sim2real joint ids: {joint_ids.tolist()}")

    # 5. 仿真采集示例中，人为设置一组待辨识的动力学参数。
    # 实机采集时不需要这一步，只需记录真实响应。
    armature = torch.tensor([0.1] * len(joint_ids), device=env.unwrapped.device).unsqueeze(0)
    damping = torch.tensor([4.5] * len(joint_ids), device=env.unwrapped.device).unsqueeze(0)
    friction = torch.tensor([0.05] * len(joint_ids), device=env.unwrapped.device).unsqueeze(0)  # coulomb friction
    bias = torch.tensor([0.05] * len(joint_ids), device=env.unwrapped.device).unsqueeze(0)
    time_lag = torch.tensor([[5]], dtype=torch.int, device=env.unwrapped.device)
    env.reset()

    # 6. 写入 armature、粘性摩擦和库仑摩擦参数。
    articulation.write_joint_armature_to_sim(armature, joint_ids=joint_ids, env_ids=torch.arange(len(armature)))
    articulation.data.default_joint_armature[:, joint_ids] = armature
    articulation.write_joint_viscous_friction_coefficient_to_sim(damping, joint_ids=joint_ids, env_ids=torch.arange(len(damping)))
    articulation.data.default_joint_viscous_friction_coeff[:, joint_ids] = damping
    # note: modeling coulomb friction if joint_friction = joint_dynamic_friction
    articulation.write_joint_friction_coefficient_to_sim(friction, joint_ids=joint_ids, env_ids=torch.tensor([0]))
    articulation.data.default_joint_friction_coeff[:, joint_ids] = friction
    articulation.write_joint_dynamic_friction_coefficient_to_sim(friction, joint_ids=joint_ids, env_ids=torch.tensor([0]))
    articulation.data.default_joint_dynamic_friction_coeff[:, joint_ids] = friction
    # 7. 写入编码器偏置和执行延迟。
    drive_types = articulation.actuators.keys()
    for drive_type in drive_types:
        drive_indices = articulation.actuators[drive_type].joint_indices
        if isinstance(drive_indices, slice):
            all_idx = torch.arange(joint_ids.shape[0], device=joint_ids.device)
            drive_indices = all_idx[drive_indices]
        comparison_matrix = (joint_ids.unsqueeze(1) == drive_indices.unsqueeze(0))
        drive_joint_idx = torch.argmax(comparison_matrix.int(), dim=0)
        articulation.actuators[drive_type].update_time_lags(time_lag)
        articulation.actuators[drive_type].update_encoder_bias(bias[:, drive_joint_idx])
        articulation.actuators[drive_type].reset(torch.arange(env.unwrapped.num_envs))

    # 8. 数据保存目录：data/qmini/chirp_data.pt。
    data_dir = project_root() / "data" / env_cfg.sim2real.robot_name

    # 9. 生成线性 chirp 激励信号。

    duration = args_cli.duration  # seconds
    # 采样率由高层控制周期决定。Qmini 与 RoboTamer/SDK 部署保持一致：
    # physics dt=0.001, decimation=15, step_dt=0.015 -> 66.7 Hz target update.
    sample_dt = env.unwrapped.step_dt
    sample_rate = 1 / sample_dt  # Hz
    num_steps = int(duration * sample_rate)
    t = torch.arange(num_steps, device=env.unwrapped.device, dtype=torch.float32) * sample_dt
    f0 = args_cli.min_frequency  # Hz
    f1 = args_cli.max_frequency  # Hz

    # Linear chirp: phase = 2*pi*(f0*t + (f1-f0)/(2*duration)*t^2)
    phase = 2 * pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t ** 2)
    chirp_signal = torch.sin(phase)

    # 10. 扩展成 [时间步数, 关节数] 的目标关节轨迹。
    trajectory = torch.zeros((num_steps, len(joint_ids)), device=env.unwrapped.device)
    trajectory[:, :] = chirp_signal.unsqueeze(-1)
    # Qmini 默认：反相、0 偏置、0.2 rad 幅值。实机前应按安全范围调整。
    initial_joint_pos = torch.tensor(
        [
            0.37,   # hip_yaw_l
            0.26,   # hip_roll_l
            -1.15,  # hip_pitch_l
            1.3,    # knee_pitch_l
            -1.05,  # ankle_pitch_l


            -0.3,   # hip_yaw_r
            -0.31,  # hip_roll_r
            1.21,   # hip_pitch_r
            -1.25,  # knee_pitch_r
            1.15,   # ankle_pitch_r
        ],
        device=env.unwrapped.device,
    )
    trajectory_directions = torch.tensor(
        [
            1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0,
        ],
        device=env.unwrapped.device,
    )
    # trajectory_bias = torch.zeros(len(joint_ids), device=env.unwrapped.device)
    trajectory_scale = torch.full((len(joint_ids),), 0.2, device=env.unwrapped.device)
    # q_des(t, j) = (chirp(t) + bias[j]) * direction[j] * scale[j]
    trajectory[:, :] = (
        initial_joint_pos.unsqueeze(0)
        + trajectory * trajectory_directions.unsqueeze(0) * trajectory_scale.unsqueeze(0)
    )
    # trajectory[:, joint_ids] = (trajectory[:, joint_ids] + initial_joint_pos.unsqueeze(0)) * trajectory_directions.unsqueeze(0) * trajectory_scale.unsqueeze(0)
    # 11. 初始化关节位置和速度。
    articulation.write_joint_position_to_sim(
        trajectory[0, :].unsqueeze(0) + bias[0], joint_ids=joint_ids
    )
    articulation.write_joint_velocity_to_sim(
        torch.zeros((1, len(joint_ids)), device=env.unwrapped.device), joint_ids=joint_ids
    )

    counter = 0
    # 12. 预分配采集 buffer。
    dof_pos_buffer = torch.zeros(num_steps, len(joint_ids), device=env.unwrapped.device)
    dof_target_pos_buffer = torch.zeros(num_steps, len(joint_ids), device=env.unwrapped.device)
    time_data = t

    # 13. 主循环：发送目标位置，推进仿真，记录实际/目标关节位置。
    while simulation_app.is_running():
        # 采集不需要梯度。
        with torch.inference_mode():
            # 记录实际关节位置，减去人为设置的 encoder bias。
            dof_pos_buffer[counter, :] = (
                env.unwrapped.scene.articulations["robot"].data.joint_pos[0, joint_ids]
                - bias[0]
            )

            # action 是绝对关节位置目标，单位 rad。
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            actions[:, joint_ids] = trajectory[counter % num_steps, :].unsqueeze(0).repeat(env.unwrapped.num_envs, 1)

            # 推进仿真。
            obs, _, _, _, _ = env.step(actions)

            # 记录仿真内部使用的目标关节位置。
            dof_target_pos_buffer[counter, :] = env.unwrapped.scene.articulations["robot"]._data.joint_pos_target[0, joint_ids]
            counter += 1
            if counter % 100 == 0:
                print(f"[INFO]: Step {counter * sample_dt:.1f} seconds")
            if counter >= num_steps:
                break

    # 14. 轨迹执行完毕，关闭环境。
    env.close()

    from time import sleep
    sleep(1)  # wait a bit for everything to settle

    # 15. 保存为 fit.py 期望的标准格式。
    (data_dir).mkdir(parents=True, exist_ok=True)
    torch.save({
        "time": time_data.cpu(),
        "dof_pos": dof_pos_buffer.cpu(),
        "des_dof_pos": dof_target_pos_buffer.cpu(),
    }, data_dir / "chirp_data.pt")

    # 16. 逐关节画图检查轨迹；headless 下可能不弹窗。
    import matplotlib.pyplot as plt

    for i in range(len(joint_ids)):
        plt.figure()
        plt.plot(t.cpu().numpy(), dof_pos_buffer[:, i].cpu().numpy(), label=f"{joint_order[i]} pos")
        plt.plot(t.cpu().numpy(), dof_target_pos_buffer[:, i].cpu().numpy(), label=f"{joint_order[i]} target", linestyle='dashed')
        plt.title(f"Joint {joint_order[i]} Trajectory")
        plt.xlabel("Time [s]")
        plt.ylabel("Joint position [rad]")
        plt.grid()
        plt.legend()
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
