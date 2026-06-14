# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##


# PACE 模板任务注册入口。IsaacLab/Hydra 会通过这里的 env_cfg_entry_point 找到
# PaceSim2realEnvCfg，通过 rsl_rl_cfg_entry_point 找到一个占位 PPO 配置。
# 实际 Qmini/ANYmal PACE 任务通常会在上层 tasks 注册文件中指向各自的 EnvCfg。
gym.register(
    id="Template-Pace-Sim2real-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pace_sim2real_env_cfg:PaceSim2realEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
