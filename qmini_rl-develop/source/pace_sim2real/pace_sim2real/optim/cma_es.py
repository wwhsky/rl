# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

"""CMA-ES optimizer used by the PACE identification pipeline.

PACE 的目标是让仿真关节轨迹尽量贴近真实/采集轨迹。这里不训练神经网络，而是用
CMA-ES 在一组物理/执行器参数上做黑盒优化：armature、viscous friction、friction、
encoder bias 和 delay。`scripts/pace/fit.py` 会在每次迭代中把 population 的参数写入
并行仿真环境，跑同一段 chirp 轨迹，然后调用 `tell()` 累积误差。
"""

from __future__ import annotations

import cmaes
import torch
from torch.utils.tensorboard import SummaryWriter as TensorboardSummaryWriter
from datetime import datetime
import os


class CMAESOptimizer:
    def __init__(self, bounds, population_size, log_dir, joint_order, max_iteration, data, device, epsilon=None, sigma=0.5, save_interval=10, save_optimization_process=False):
        """初始化 CMA-ES 优化器。

        Args:
            bounds: 真实物理参数上下界，shape=[num_params, 2]。
            population_size: 每轮并行评估的候选参数数量，通常等于 env 数量。
            log_dir: TensorBoard/checkpoint 保存根目录。
            joint_order: 参数列和数据列使用的关节顺序。
            data: 真实/采集数据，包含 dof_pos、des_dof_pos、time。
        """

        self.joint_order = joint_order
        self.max_iteration = max_iteration
        self.epsilon = epsilon
        self.save_interval = save_interval
        self.device = device
        self.save_optimization_process = save_optimization_process
        self._timer_start = datetime.now()  # timer for logging purposes

        # create log_dir in YY_MM_DD_hh-mm-ss format
        folder_time = datetime.now().strftime("%y_%m_%d_%H-%M-%S")
        # create string with time and date
        log_dir = os.path.join(log_dir, folder_time)
        os.makedirs(log_dir, exist_ok=True)
        self.writer = TensorboardSummaryWriter(log_dir=log_dir)
        # config.pt 保存本次辨识使用的边界、关节顺序和真实数据，后续可以离线复查：
        # dof_pos 是真实/采集到的关节响应，des_dof_pos 是当时发送的目标轨迹，time 是采样时间戳。
        torch.save({"bounds": bounds,
                    "joint_order": joint_order,
                    "dof_pos": data["dof_pos"],
                    "des_dof_pos": data["des_dof_pos"],
                    "time": data["time"]
                    }, log_dir + "/config.pt")

        self.bounds = bounds

        # CMA-ES 在归一化空间 [-1, 1] 中搜索，之后再映射到真实 bounds。
        bounds_normalized = torch.ones_like(bounds)
        bounds_normalized[:, 0] *= -1
        mean_normalized = torch.zeros_like(bounds[:, 0])

        self.optimizer = cmaes.CMA(mean=mean_normalized.cpu().numpy(), sigma=sigma, bounds=bounds_normalized.cpu().numpy(), seed=0, population_size=population_size)

        self.scores_counter = 0
        self.iteration_counter = 0

        # scores 保存当前 population 的累计轨迹误差；sim_dof_pos_buffer 保存当前轮最优轨迹用于回看。
        self.scores = torch.zeros(population_size, device=device)
        self.scores_buffer = torch.zeros((max_iteration, population_size), device=device)
        # sim_dof_pos_buffer 的第 0 维是 population/env，第 1 维是时间步，第 2 维是关节。
        # save_checkpoint() 会用当前轮 score 最小的 env 保存 best_trajectory.pt。
        self.sim_dof_pos_buffer = torch.zeros((population_size, data["dof_pos"].shape[0], len(joint_order)), device=device)

        # params 是 CMA-ES 内部归一化参数，范围 [-1, 1]；sim_params 是映射到真实物理单位后的参数。
        self.params = torch.zeros((population_size, bounds.shape[0]), device=device)
        self.sim_params = torch.zeros_like(self.params)
        if save_optimization_process:
            self.sim_params_buffer = torch.zeros((max_iteration, population_size, bounds.shape[0]), device=device)

        num_joints = len(joint_order)
        # 参数向量布局：前 n 个是 armature，接着 n 个 damping，再 n 个 friction，再 n 个 bias，最后 1 个 delay。
        self.armature_idx = slice(0, num_joints)
        self.damping_idx = slice(num_joints, 2 * num_joints)
        self.friction_idx = slice(2 * num_joints, 3 * num_joints)
        self.bias_idx = slice(3 * num_joints, 4 * num_joints)
        self.delay_idx = 4 * num_joints

        self._reset_population()
        print("CMA-ES optimizer initialized.")
        print("Current iteration: ", self.iteration_counter)

    def ask(self):
        """从底层 cmaes 库取一个归一化参数样本。"""
        return self.optimizer.ask()

    def tell(self, sim_dof_pos, real_dof_pos):
        """累积一帧/一步仿真轨迹误差。

        fit.py 每个仿真 step 都会调用一次。误差是所有关节的平方误差，并减去当前候选参数中的
        encoder bias，使优化器能同时拟合角度零偏和动力学响应。
        """
        # sim_dof_pos/real_dof_pos shape=[population_size, num_joints]，关节顺序必须等于 joint_order。
        # bias shape=[population_size, num_joints]，每个 env 使用自己候选参数中的编码器偏置。
        self.scores += torch.sum(torch.square(sim_dof_pos - real_dof_pos - self.sim_params[:, self.bias_idx]), dim=1)
        # 保存这一帧的仿真响应，用于最后把当前轮最优候选轨迹写成 best_trajectory.pt。
        self.sim_dof_pos_buffer[:, self.scores_counter, :] = sim_dof_pos
        self.scores_counter += 1

    def evolve(self):
        """完成一轮 population 评估后，更新 CMA-ES 分布并重采样下一轮参数。"""
        # score 是整段轨迹平均误差，除以步数后不同长度数据也更容易比较。
        self.scores /= self.scores_counter
        self.scores_buffer[self.iteration_counter, :] = self.scores
        if self.save_optimization_process:
            self.sim_params_buffer[self.iteration_counter, :, :] = self.sim_params
        solutions = []
        for i in range(self.optimizer.population_size):
            # cmaes.CMA.tell() 需要 [(normalized_params, score), ...]，score 越小越好。
            solutions.append((self.params[i].cpu().numpy(), self.scores[i].item()))
        self.optimizer.tell(solutions)
        if self.save_interval > 0 and self.iteration_counter % self.save_interval == 0:
            self.save_checkpoint(self._params_to_sim_params(torch.tensor(self.optimizer._mean, device=self.device)), self.iteration_counter)
        self._print_iteration()

        self._reset_population()

        self.scores = torch.zeros_like(self.scores)
        self.scores_counter = 0
        self.iteration_counter += 1
        print("CMA-ES optimizer iteration: ", self.iteration_counter)

    def finished(self):
        """判断优化是否结束。

        满足最大迭代次数，或 population 分数差异低于 epsilon 时结束，并保存最终 mean 参数。
        """
        finished = self.max_iteration <= self.iteration_counter
        diff_score = (self.scores_buffer[self.iteration_counter - 1, :].max() - self.scores_buffer[self.iteration_counter - 1, :].min()) / self.scores_buffer[self.iteration_counter - 1, :].min()
        finished = finished or (self.epsilon is not None and diff_score < self.epsilon)
        if finished:
            print("CMA-ES optimization finished.")
            self.save_checkpoint(self._params_to_sim_params(torch.tensor(self.optimizer._mean, device=self.device)), self.iteration_counter - 1, finished=True)
        return finished

    def _reset_population(self):
        """从 CMA-ES 当前分布采样 population，并映射到仿真物理参数。"""
        for i in range(self.optimizer.population_size):
            self.params[i, :] = torch.tensor(self.optimizer.ask(), device=self.device)
        self.sim_params = self._params_to_sim_params(self.params)

    def update_simulator(self, articulation, joint_ids, initial_position):
        """把当前 population 的参数写入并行仿真环境。

        每个 env 对应 population 中的一组候选参数。写入内容包括 PhysX articulation 参数
        和自定义 PaceDCMotor 的 encoder bias / delay。然后把关节位置重置到初始轨迹位置。
        """
        env_ids = torch.arange(len(self.sim_params[:, self.armature_idx]))
        # armature/damping/friction 直接写入 PhysX 关节属性，同时同步 default_*，保证 reset 后仍使用候选参数。
        articulation.write_joint_armature_to_sim(self.sim_params[:, self.armature_idx], joint_ids=joint_ids, env_ids=env_ids)
        articulation.data.default_joint_armature[:, joint_ids] = self.sim_params[:, self.armature_idx]
        articulation.write_joint_viscous_friction_coefficient_to_sim(self.sim_params[:, self.damping_idx], joint_ids=joint_ids, env_ids=env_ids)
        articulation.data.default_joint_viscous_friction_coeff[:, joint_ids] = self.sim_params[:, self.damping_idx]
        # PhysX 要求 static friction 不小于 dynamic friction，因此先把 dynamic friction 清零，
        # 再写 static friction，最后同步 dynamic friction。
        articulation.write_joint_dynamic_friction_coefficient_to_sim(0.0, joint_ids=joint_ids, env_ids=env_ids)
        articulation.write_joint_friction_coefficient_to_sim(self.sim_params[:, self.friction_idx], joint_ids=joint_ids, env_ids=env_ids)
        articulation.data.default_joint_friction_coeff[:, joint_ids] = self.sim_params[:, self.friction_idx]
        articulation.write_joint_dynamic_friction_coefficient_to_sim(self.sim_params[:, self.friction_idx], joint_ids=joint_ids, env_ids=env_ids)
        articulation.data.default_joint_dynamic_friction_coeff[:, joint_ids] = self.sim_params[:, self.friction_idx]
        # 初始关节位置加 bias，是为了让仿真内部的编码器偏置和真实数据误差计算保持一致。
        articulation.write_joint_position_to_sim(initial_position + self.sim_params[:, self.bias_idx], joint_ids=joint_ids)
        articulation.write_joint_velocity_to_sim(torch.zeros_like(initial_position), joint_ids=joint_ids)
        for drive_type in articulation.actuators.keys():
            drive_indices = articulation.actuators[drive_type].joint_indices
            if isinstance(drive_indices, slice):
                all_idx = torch.arange(joint_ids.shape[0], device=joint_ids.device)
                drive_indices = all_idx[drive_indices]
            # articulation 的 joint_ids 是 PACE 标准顺序；actuator 内部 joint_indices 可能是自己的顺序。
            # 这里建立映射，把 bias/delay 按 actuator 内部顺序写进去，避免左右腿或关节错位。
            comparison_matrix = (joint_ids.unsqueeze(1) == drive_indices.unsqueeze(0))
            drive_joint_idx = torch.argmax(comparison_matrix.int(), dim=0)
            articulation.actuators[drive_type].update_encoder_bias(self.sim_params[:, self.bias_idx][:, drive_joint_idx])
            articulation.actuators[drive_type].update_time_lags(self.sim_params[:, self.delay_idx].to(torch.int))
            articulation.actuators[drive_type].reset(env_ids)

    def _print_iteration(self):
        """打印当前迭代的最优/最差 score 和最优参数，便于命令行观察辨识进展。"""
        min_score = torch.min(self.scores)
        max_score = torch.max(self.scores)
        min_index = torch.argmin(self.scores)
        print("Max score: ", max_score.item())
        print("Min score: ", min_score.item(), " at index: ", min_index.item())
        print("Armature: ", self.sim_params[min_index, self.armature_idx].tolist())
        print("Viscous Friction: ", self.sim_params[min_index, self.damping_idx].tolist())
        print("Static/Dynamic Friction: ", self.sim_params[min_index, self.friction_idx].tolist())
        print("Bias: ", self.sim_params[min_index, self.bias_idx].tolist())
        print("Delay: ", self.sim_params[min_index, self.delay_idx].tolist())
        print(f"Elapsed time: {(datetime.now() - self._timer_start).total_seconds():.1f} seconds")
        self._timer_start = datetime.now()
        self._log()

    def _params_to_sim_params(self, params):
        """把 CMA-ES 的 [-1, 1] 归一化参数映射到真实物理参数上下界。"""
        sim_params = (params + 1.0) / 2.0  # change range from 0 to 1
        sim_params = self.bounds[:, 0] + sim_params * (self.bounds[:, 1] - self.bounds[:, 0])  # range from lower to upper bound
        return sim_params

    def get_best_sim_params(self):
        """返回当前 CMA-ES 分布均值对应的真实物理参数。"""
        best_params = torch.tensor(self.optimizer._mean)
        return self._params_to_sim_params(best_params)

    def _log(self):
        """写 TensorBoard：每个关节的参数分布、当前 best 参数和 score。"""
        min_score, min_score_index = torch.min(self.scores, dim=0)
        max_score, _ = torch.max(self.scores, dim=0)
        for i in range(len(self.joint_order)):
            self.writer.add_histogram("4_Bias/distribution_" + self.joint_order[i], self.sim_params[:, self.bias_idx][:, i], self.iteration_counter)
            self.writer.add_histogram("3_Static_Dynamic_Friction/distribution_" + self.joint_order[i], self.sim_params[:, self.friction_idx][:, i], self.iteration_counter)
            self.writer.add_histogram("2_Viscous_Friction/distribution_" + self.joint_order[i], self.sim_params[:, self.damping_idx][:, i], self.iteration_counter)
            self.writer.add_histogram("1_Armature/distribution_" + self.joint_order[i], self.sim_params[:, self.armature_idx][:, i], self.iteration_counter)

            self.writer.add_scalar("4_Bias/best_" + self.joint_order[i], self.sim_params[min_score_index, self.bias_idx][i].item(), self.iteration_counter)
            self.writer.add_scalar("3_Static_Dynamic_Friction/best_" + self.joint_order[i], self.sim_params[min_score_index, self.friction_idx][i].item(), self.iteration_counter)
            self.writer.add_scalar("2_Viscous_Friction/best_" + self.joint_order[i], self.sim_params[min_score_index, self.damping_idx][i].item(), self.iteration_counter)
            self.writer.add_scalar("1_Armature/best_" + self.joint_order[i], self.sim_params[min_score_index, self.armature_idx][i].item(), self.iteration_counter)
        self.writer.add_histogram("0_Delay/distribution", self.sim_params[:, self.delay_idx], self.iteration_counter)
        self.writer.add_scalar("0_Delay/best", self.sim_params[min_score_index, self.delay_idx].item(), self.iteration_counter)

        self.writer.add_scalar("0_Episode/score", min_score.item(), self.iteration_counter)
        self.writer.add_scalar("0_Episode/max_score", max_score.item(), self.iteration_counter)
        self.writer.add_scalar("0_Episode/diff_score", (max_score - min_score) / min_score, self.iteration_counter)

    def save_checkpoint(self, mean, iteration, finished=False):
        """保存当前 mean 参数和当前轮最优仿真轨迹。"""
        min_index = torch.argmin(self.scores_buffer[iteration, :])
        best_traj = self.sim_dof_pos_buffer[min_index].detach().clone()
        best_traj = best_traj.cpu()
        # best_trajectory.pt 用于和 real dof_pos 画图对比；mean_XXX.pt 是后续 RL 训练加载的主要参数文件。
        torch.save(best_traj, os.path.join(self.writer.log_dir, "best_trajectory.pt"))
        torch.save(mean, os.path.join(self.writer.log_dir, "mean_" + f"{iteration:03}" + ".pt"))
        if finished and self.save_optimization_process:
            torch.save({"params_buffer": self.sim_params_buffer,
                        "scores_buffer": self.scores_buffer, },
                       os.path.join(self.writer.log_dir, "progress.pt"))

    def close(self):
        self.writer.close()
