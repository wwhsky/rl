# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL.

这是训练后验证/导出策略的入口。它会加载 logs/rsl_rl 下的 checkpoint，创建同一个任务环境，
运行 inference policy，并把 policy 导出为 JIT 和 ONNX。Qmini 任务里还接入了 SE2 gamepad，
可以在 play 时手动修改速度/yaw 指令。
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
from typing import Any, cast

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# play 参数和 train 类似，但额外支持 checkpoint 选择、预训练模型、real-time 播放。
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# 启动 Isaac Sim。play 也需要完整仿真 app，因为要创建环境和推进物理。
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
try:
    from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
except ImportError:
    # 兼容服务器上的 IsaacLab 版本：没有官方 pretrained_checkpoint 工具时返回 None。
    # 这只影响 --use_pretrained_checkpoint，不影响加载本地 checkpoint。
    def get_published_pretrained_checkpoint(*_args, **_kwargs):
        return None

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlDistillationRunnerCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)

from isaaclab.devices import Se2Gamepad, Se2GamepadCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import pace_sim2real.tasks  # noqa: F401
from pace_sim2real.utils.robo_tamer_actor_critic import register_robo_tamer_actor_critic

register_robo_tamer_actor_critic()


def _policy_obs(obs):
    """Return observations in the format expected by the current policy.

    Newer rsl_rl MLP policies resolve observation groups internally and therefore expect the
    full dict/tensordict. Older wrappers may still pass through a plain policy tensor.
    """
    return obs


def _make_se2_gamepad(device):
    """Create SE2 gamepad only when the current Isaac Sim app exposes a window."""
    try:
        import omni.appwindow  # noqa: F401

        gamepad = Se2Gamepad(cfg=Se2GamepadCfg(sim_device=device))
        print("[INFO] SE2 gamepad enabled for command override.")
        return gamepad
    except Exception as exc:
        print(f"[WARN] SE2 gamepad unavailable; running with sampled environment commands. Reason: {exc}")
        return None


def _debug_env_transforms(env, timestep: int):
    """Print per-env root pose summaries to distinguish rendering issues from bad physics state."""
    robot = env.scene["robot"]
    root_pos = robot.data.root_pos_w.detach().cpu()
    env_origins = env.scene.env_origins.detach().cpu()
    rel_height = root_pos[:, 2] - env_origins[:, 2]
    print(f"[DEBUG] step={timestep} env root poses:")
    for env_id in range(env.num_envs):
        print(
            f"  env {env_id}: pos=({root_pos[env_id, 0]:.3f}, {root_pos[env_id, 1]:.3f}, {root_pos[env_id, 2]:.3f}) "
            f"rel_z={rel_height[env_id]:.3f}"
        )


def _debug_env_origins(env):
    """Print environment origins once to verify multi-env placement."""
    env_origins = env.scene.env_origins.detach().cpu()
    print("[DEBUG] env origins:")
    for env_id in range(env.num_envs):
        print(
            f"  env {env_id}: origin=({env_origins[env_id, 0]:.3f}, {env_origins[env_id, 1]:.3f}, {env_origins[env_id, 2]:.3f})"
        )


def _configure_deterministic_play(env_cfg):
    """Disable train-time randomization while keeping the initial command sampler active."""
    events = getattr(env_cfg, "events", None)
    if events is not None:
        # Startup domain randomization.
        events.physics_material = None
        events.randomize_body_mass = None
        events.randomize_body_inertia = None

        # Keep PACE means, but remove randomization around them.
        if getattr(events, "pace_actuator_params", None) is not None:
            params = events.pace_actuator_params.params
            params["armature_scale_range"] = (1.0, 1.0)
            params["damping_scale_range"] = (1.0, 1.0)
            params["friction_scale_range"] = (1.0, 1.0)
            params["bias_noise_range"] = (0.0, 0.0)
            params["delay_noise_range"] = (0, 0)
            params["stiffness_scale_range"] = (1.0, 1.0)
            params["actuator_damping_scale_range"] = (1.0, 1.0)
            params["torque_scale_range"] = (1.0, 1.0)

        # Reset should start from nominal pose/velocity while preserving command sampling.
        if getattr(events, "reset_base", None) is not None:
            params = events.reset_base.params
            params["xy_position_range"] = (0.0, 0.0)
            params["rpy_range"] = (0.0, 0.0)
            params["lin_vel_xy_range"] = (0.0, 0.0)
            params["lin_vel_z_range"] = (0.0, 0.0)
            params["ang_vel_range"] = (0.0, 0.0)
        if getattr(events, "reset_joints", None) is not None:
            events.reset_joints.params["position_range"] = (0.0, 0.0)
            events.reset_joints.params["velocity_range"] = (0.0, 0.0)
        events.push_robot = None

    actions = getattr(env_cfg, "actions", None)
    if actions is not None and getattr(actions, "robo_tamer_action", None) is not None:
        actions.robo_tamer_action.randomize_phase_on_reset = False
        actions.robo_tamer_action.add_observation_noise = False
        actions.robo_tamer_action.randomize_observation_delay = False

    observations = getattr(env_cfg, "observations", None)
    if observations is not None and getattr(observations, "policy", None) is not None:
        observations.policy.enable_corruption = False

    print("[INFO] Play randomization disabled except initial gait command sampling.")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlOnPolicyRunnerCfg | RslRlDistillationRunnerCfg,
):
    """加载 checkpoint 并运行策略推理。"""
    # 去掉可能的 -Play 后缀，用于查找训练任务对应的 checkpoint。
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg = cast(RslRlOnPolicyRunnerCfg | RslRlDistillationRunnerCfg, cli_args.update_rsl_rl_cfg(agent_cfg, args_cli))
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if hasattr(env_cfg, "set_terrain_grid_from_num_envs"):
        env_cfg.set_terrain_grid_from_num_envs()
    _configure_deterministic_play(env_cfg)

    # Match the original RoboTamer play.py: if --seed is not provided, keep evaluation stochastic
    # enough for the initial command sampler; pass --seed only when a repeatable rollout is needed.
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # 根据 experiment_name 找到日志根目录，然后按下面优先级定位模型：
    # 1) --use_pretrained_checkpoint
    # 2) --checkpoint <absolute-or-relative-path>
    # 3) --load_run / --checkpoint(regex)
    # 4) 如果都不传，则自动匹配 experiment_name 下最新 run 的最新 model_*.pt
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # 创建与训练相同配置的环境。注意：如果代码/MDP 已经改动，旧 checkpoint 的表现可能会明显变化。
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        # Narrow the type for the MARL->single-agent conversion to satisfy type checker
        env = multi_agent_to_single_agent(cast(DirectMARLEnv, env.unwrapped))

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # 包装成 RSL-RL 推理接口。
    # RslRlVecEnvWrapper validates env.unwrapped at runtime; cast for type checker compatibility
    env = RslRlVecEnvWrapper(cast(Any, env), clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, cast(Any, agent_cfg).to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, cast(Any, agent_cfg).to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # 获取 inference policy。这个 policy 只使用 actor/policy observation，不使用 critic privileged observation。
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # rsl_rl 5.x exposes the deployable actor through get_policy()/get_inference_policy(),
    # while older releases used actor_critic/policy fields.
    policy_nn = None
    for candidate in (
        getattr(runner, "get_inference_policy", None),
        getattr(runner.alg, "get_policy", None),
    ):
        if callable(candidate):
            try:
                policy_nn = candidate(device=env.unwrapped.device) if candidate is runner.get_inference_policy else candidate()
                break
            except TypeError:
                policy_nn = candidate()
                break
    if policy_nn is None:
        for attr_name in ("policy", "actor_critic", "actor"):
            policy_nn = getattr(runner.alg, attr_name, None)
            if policy_nn is not None:
                break
    if policy_nn is None:
        raise AttributeError("Could not resolve a deployable policy module from the loaded RSL-RL runner.")

    # 导出部署常用格式：policy.pt 和 policy.onnx。
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    try:
        runner.export_policy_to_jit(export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(export_model_dir, filename="policy.onnx")
    except AttributeError:
        # Fallback for older wrappers that do not expose runner-level export helpers.
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset 环境并进入循环推理。
    obs = env.get_observations()
    timestep = 0
    _debug_env_origins(env.unwrapped)
    gamepad = _make_se2_gamepad(env.unwrapped.device)
    robot_ref = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            policy_obs = _policy_obs(obs)
            if gamepad is not None:
                # gamepad.advance() 返回 [vx, vy, wz]；当前 Qmini 任务只使用 [vx, yaw_rate]。
                gamepad_command = gamepad.advance().to(env.unwrapped.device)
                command = torch.stack([gamepad_command[0], -gamepad_command[2]])
                command_term = env.unwrapped.command_manager.get_term("gait_command")
                command_term.command_buffer[robot_ref, 0:2] = command
                # policy observation 是 3 帧堆叠，每帧前 2 维都是 [vx, yaw_rate]。
                policy_tensor = policy_obs["policy"]
                frame_size = policy_tensor.shape[1] // 3
                for frame_start in range(0, policy_tensor.shape[1], frame_size):
                    policy_tensor[robot_ref, frame_start : frame_start + 2] = command
            actions = policy(policy_obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
            timestep += 1
            term_man = env.unwrapped.termination_manager
            reset_ids = env.unwrapped.reset_buf.nonzero(as_tuple=False).squeeze(-1)
            if reset_ids.numel() > 0:
                print(f"[DEBUG] reset envs: {reset_ids.tolist()}")
                for env_id in reset_ids.tolist():
                    fired = []
                    for name, values in term_man.get_active_iterable_terms(env_id):
                        if values[0] > 0.5:
                            fired.append(name)
                    print(f"[DEBUG] env {env_id} terminated by: {fired}")
            if env.unwrapped.num_envs <= 16 and (timestep < 20 or timestep % 100 == 0):
                _debug_env_transforms(env.unwrapped, timestep)
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()  # type: ignore[call-arg]
    # close sim app
    simulation_app.close()
