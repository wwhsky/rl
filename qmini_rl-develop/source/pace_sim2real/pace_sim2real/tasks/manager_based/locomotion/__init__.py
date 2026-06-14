"""Register QMINI IsaacLab manager-based locomotion tasks."""

import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-Qmini-RoboTamer-Manager-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_robo_tamer_env_cfg:QminiRoboTamerManagerEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QminiRoboTamerManagerPPORunnerCfg",
    },
)

# Short recommended alias. The explicit Manager id above is kept to avoid ambiguity with the older DirectRLEnv draft.
gym.register(
    id="Isaac-Qmini-RoboTamer-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.qmini_robo_tamer_env_cfg:QminiRoboTamerManagerEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:QminiRoboTamerManagerPPORunnerCfg",
    },
)
