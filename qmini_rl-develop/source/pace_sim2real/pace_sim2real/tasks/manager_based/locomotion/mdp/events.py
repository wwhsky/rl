"""Event/randomization terms for QMINI manager-based locomotion.

IsaacLab 的 EventManager 会在 startup/reset/interval 等时机调用这里的函数。当前训练中，
这些事件主要负责三件事：

1. 把 PACE 辨识得到的动力学参数写入仿真。
2. 在辨识参数附近做域随机化，增强 sim2real 鲁棒性。
3. reset root/joint 状态，并周期性 push 机器人。
"""

from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

from pace_sim2real.utils import project_root

from . import state as robo_state


def debug_collision_prims(
    env,
    env_ids: torch.Tensor | None,
    terrain_prim_path: str = "/World/ground",
    robot_prim_path: str = "/World/envs/env_0/Robot",
    max_print: int = 20,
):
    """Print a one-shot summary of terrain/robot collision prims for migration debugging."""
    if getattr(env, "_qmini_robo_tamer_printed_collision_debug", False):
        return
    env._qmini_robo_tamer_printed_collision_debug = True
    try:
        import omni.usd
        from pxr import Usd, UsdPhysics
    except Exception as exc:
        print(f"[QMINI DEBUG] Cannot import USD collision debug modules: {exc}")
        return

    stage = omni.usd.get_context().get_stage()

    def _collision_paths(root_path: str) -> list[str]:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return []
        paths = []
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                paths.append(str(prim.GetPath()))
        return paths

    try:
        terrain_collisions = _collision_paths(terrain_prim_path)
        robot_collisions = _collision_paths(robot_prim_path)
    except Exception as exc:
        print(f"[QMINI DEBUG] Failed while scanning collision prims: {exc}")
        return

    terrain = getattr(env.scene, "terrain", None)
    terrain_origins = getattr(terrain, "terrain_origins", None)
    print("[QMINI DEBUG] Terrain object:", type(terrain).__name__ if terrain is not None else None)
    print("[QMINI DEBUG] Terrain prim path:", terrain_prim_path)
    print("[QMINI DEBUG] Terrain collision prim count:", len(terrain_collisions))
    for path in terrain_collisions[:max_print]:
        print("[QMINI DEBUG]   terrain collision:", path)
    print("[QMINI DEBUG] Robot prim path:", robot_prim_path)
    print("[QMINI DEBUG] Robot collision prim count:", len(robot_collisions))
    for path in robot_collisions[:max_print]:
        print("[QMINI DEBUG]   robot collision:", path)
    if terrain_origins is not None:
        try:
            print("[QMINI DEBUG] terrain_origins z min/max:", float(terrain_origins[..., 2].min()), float(terrain_origins[..., 2].max()))
        except Exception:
            pass
    try:
        print("[QMINI DEBUG] scene env_origins z min/max:", float(env.scene.env_origins[:, 2].min()), float(env.scene.env_origins[:, 2].max()))
    except Exception:
        pass


def apply_pace_actuator_params(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    action_name: str,
    params_path: str,
    armature_scale_range: tuple[float, float] = (1.0, 1.0),
    damping_scale_range: tuple[float, float] = (1.0, 1.0),
    friction_scale_range: tuple[float, float] = (1.0, 1.0),
    bias_noise_range: tuple[float, float] = (0.0, 0.0),
    delay_noise_range: tuple[int, int] = (0, 0),
    stiffness_scale_range: tuple[float, float] = (1.0, 1.0),
    actuator_damping_scale_range: tuple[float, float] = (1.0, 1.0),
    torque_scale_range: tuple[float, float] = (1.0, 1.0),
):
    """加载 PACE 辨识参数，并按 env 维度随机化后写入机器人。

    `params_path` 指向 `logs/pace/qmini/latest/mean.pt` 这类文件。参数布局为：
    armature、viscous damping、static/dynamic friction、encoder bias、delay。训练时每个
    env 都会围绕该均值采样一点扰动，既利用辨识结果，又保留域随机化。
    """
    robot = env.scene[asset_cfg.name]
    action = env.action_manager.get_term(action_name)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    path = project_root() / params_path
    if path.exists():
        params = torch.load(path, map_location=env.device)
    else:
        # 没有辨识文件时给一个可运行的默认值，方便先验证 RL 任务注册和训练流程。
        params = torch.zeros(4 * len(action.joint_ids) + 1, device=env.device)
        params[: len(action.joint_ids)] = 1e-3
    n = len(action.joint_ids)
    num = len(env_ids)
    armature = params[:n].unsqueeze(0).repeat(num, 1) * torch.empty(num, n, device=env.device).uniform_(*armature_scale_range)
    damping = params[n : 2 * n].unsqueeze(0).repeat(num, 1) * torch.empty(num, n, device=env.device).uniform_(*damping_scale_range)
    friction = params[2 * n : 3 * n].unsqueeze(0).repeat(num, 1) * torch.empty(num, n, device=env.device).uniform_(*friction_scale_range)
    bias = params[3 * n : 4 * n].unsqueeze(0).repeat(num, 1) + torch.empty(num, n, device=env.device).uniform_(*bias_noise_range)
    delay = params[-1].round().to(torch.int) + torch.randint(delay_noise_range[0], delay_noise_range[1] + 1, (num,), device=env.device)
    delay = torch.clamp(delay, min=0)
    # 下面三类参数直接写入 PhysX articulation 属性。
    robot.write_joint_armature_to_sim(armature, joint_ids=action.joint_ids, env_ids=env_ids)
    robot.write_joint_viscous_friction_coefficient_to_sim(damping, joint_ids=action.joint_ids, env_ids=env_ids)
    # PhysX requires static friction effort >= dynamic friction effort at every write.  If an
    # env previously had a larger dynamic value, writing the new static value first can trip that
    # check, so use the same safe order as PACE fitting: clear dynamic, write static, then sync it.
    robot.write_joint_dynamic_friction_coefficient_to_sim(0.0, joint_ids=action.joint_ids, env_ids=env_ids)
    robot.write_joint_friction_coefficient_to_sim(friction, joint_ids=action.joint_ids, env_ids=env_ids)
    robot.write_joint_dynamic_friction_coefficient_to_sim(friction, joint_ids=action.joint_ids, env_ids=env_ids)
    for actuator in robot.actuators.values():
        # 下面几类参数写入自定义 PaceDCMotor actuator。stiffness/damping/torque_scale 用于训练时
        # 模拟执行器增益和输出能力差异；encoder_bias/time_lag 来自 PACE 辨识并可继续随机化。
        if hasattr(actuator, "stiffness"):
            if not hasattr(actuator, "_pace_nominal_stiffness"):
                actuator._pace_nominal_stiffness = actuator.stiffness.clone()
            actuator.stiffness[env_ids] = actuator._pace_nominal_stiffness[env_ids] * torch.empty(
                num, actuator.stiffness.shape[1], device=env.device
            ).uniform_(*stiffness_scale_range)
        if hasattr(actuator, "damping"):
            if not hasattr(actuator, "_pace_nominal_damping"):
                actuator._pace_nominal_damping = actuator.damping.clone()
            actuator.damping[env_ids] = actuator._pace_nominal_damping[env_ids] * torch.empty(
                num, actuator.damping.shape[1], device=env.device
            ).uniform_(*actuator_damping_scale_range)
        if hasattr(actuator, "update_torque_scale"):
            torque_scale = torch.empty(num, actuator.torque_scale.shape[1], device=env.device).uniform_(*torque_scale_range)
            actuator.update_torque_scale(torque_scale, env_ids)
        actuator.update_encoder_bias(bias, env_ids)
        actuator.update_time_lags(delay, env_ids)


def randomize_pd_gains(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    stiffness_scale_range: tuple[float, float] = (1.0, 1.0),
    damping_scale_range: tuple[float, float] = (1.0, 1.0),
):
    """Randomize explicit actuator PD gains around their configured values.

    这个函数目前不是主配置里最核心的事件，保留它是为了之后需要单独随机化 PD 增益时使用。
    它模仿原始 RoboTamer 的 gain randomization，但仍使用 IsaacLab/PaceDCMotor 执行器模型。
    """
    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    num = len(env_ids)
    for actuator in robot.actuators.values():
        if hasattr(actuator, "stiffness"):
            if not hasattr(actuator, "_pace_nominal_stiffness"):
                actuator._pace_nominal_stiffness = actuator.stiffness.clone()
            base_stiffness = actuator._pace_nominal_stiffness[env_ids]
            scale = torch.empty(num, base_stiffness.shape[1], device=env.device).uniform_(*stiffness_scale_range)
            actuator.stiffness[env_ids] = base_stiffness * scale
        if hasattr(actuator, "damping"):
            if not hasattr(actuator, "_pace_nominal_damping"):
                actuator._pace_nominal_damping = actuator.damping.clone()
            base_damping = actuator._pace_nominal_damping[env_ids]
            scale = torch.empty(num, base_damping.shape[1], device=env.device).uniform_(*damping_scale_range)
            actuator.damping[env_ids] = base_damping * scale


def randomize_body_inertia(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    inertia_scale_range: tuple[float, float] = (1.0, 1.0),
):
    """Scale rigid-body inertia independently from mass, matching the original domain randomization."""
    robot = env.scene[asset_cfg.name]

    def _warn_skip(reason: str):
        if not getattr(robot, "_robo_tamer_warned_no_inertia_randomization", False):
            print(
                "[WARN] Independent body inertia randomization is not supported by this IsaacLab version; "
                f"skipping randomize_body_inertia. Reason: {reason}"
            )
            robot._robo_tamer_warned_no_inertia_randomization = True

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    body_ids = asset_cfg.body_ids
    if body_ids is None:
        body_ids = slice(None)

    if hasattr(robot.data, "default_inertia") and hasattr(robot, "write_body_inertia_to_sim"):
        try:
            if not hasattr(robot, "_robo_tamer_nominal_inertia"):
                robot._robo_tamer_nominal_inertia = robot.data.default_inertia.clone()
            inertia = robot._robo_tamer_nominal_inertia[env_ids][:, body_ids].clone()
            scale_shape = inertia.shape[:-1] + (1,)
            scale = torch.empty(scale_shape, device=env.device).uniform_(*inertia_scale_range)
            inertia = inertia * scale
            robot.write_body_inertia_to_sim(inertia, body_ids=body_ids, env_ids=env_ids)
            if isinstance(body_ids, slice):
                robot.data.default_inertia[env_ids] = inertia
            else:
                robot.data.default_inertia[env_ids[:, None], body_ids] = inertia
            return
        except Exception as exc:
            _warn_skip(f"Articulation inertia API failed: {exc}")
            return

    # Older IsaacLab versions expose inertias only through the PhysX view.
    view = getattr(robot, "root_physx_view", None)
    if view is not None and hasattr(view, "get_inertias") and hasattr(view, "set_inertias"):
        try:
            if not hasattr(robot, "_robo_tamer_nominal_physx_inertia"):
                robot._robo_tamer_nominal_physx_inertia = view.get_inertias().clone()
            inertias = robot._robo_tamer_nominal_physx_inertia.clone()
            selected = inertias[env_ids][:, body_ids].clone()
            scale_shape = selected.shape[:-1] + (1,)
            scale = torch.empty(scale_shape, device=env.device).uniform_(*inertia_scale_range)
            selected = selected * scale
            if isinstance(body_ids, slice):
                inertias[env_ids] = selected
            else:
                inertias[env_ids[:, None], body_ids] = selected
            try:
                view.set_inertias(inertias, env_ids)
            except TypeError:
                view.set_inertias(inertias)
            return
        except Exception as exc:
            _warn_skip(f"PhysX view inertia API failed: {exc}")
            return

    _warn_skip("no default_inertia/write_body_inertia_to_sim or root_physx_view get_inertias/set_inertias API")


def reset_root_state_robo_tamer(
    env,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    xy_position_range: tuple[float, float] = (-1.0, 1.0),
    rpy_range: tuple[float, float] = (-0.2, 0.2),
    lin_vel_xy_range: tuple[float, float] = (-0.5, 0.5),
    lin_vel_z_range: tuple[float, float] = (-0.2, 0.2),
    ang_vel_range: tuple[float, float] = (-0.5, 0.5),
    align_height_to_terrain: bool = True,
):
    """按原始 RoboTamer 风格 reset base pose/velocity。

    reset 时给 base 位置、姿态、线速度和角速度加随机扰动，让策略不要只适应完全静止、
    完全正立的初始状态。
    """
    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    num = len(env_ids)

    root_state = robot.data.default_root_state[env_ids].clone()
    root_state[:, :3] += env.scene.env_origins[env_ids]
    root_state[:, :2] += torch.empty(num, 2, device=env.device).uniform_(*xy_position_range)
    if align_height_to_terrain:
        terrain_height = robo_state.terrain_height_at_points(env, root_state[:, :3])
        origin_height = env.scene.env_origins[env_ids, 2]
        # Add a small clearance above the terrain-aligned root height to reduce
        # spawn-time foot penetration on rough tiles.
        root_state[:, 2] = torch.maximum(terrain_height, origin_height) + robot.data.default_root_state[env_ids, 2] + 0.03

    rpy = torch.empty(num, 3, device=env.device).uniform_(*rpy_range)
    root_state[:, 3:7] = math_utils.quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2])

    root_state[:, 7:9] = torch.empty(num, 2, device=env.device).uniform_(*lin_vel_xy_range)
    root_state[:, 9:10] = torch.empty(num, 1, device=env.device).uniform_(*lin_vel_z_range)
    root_state[:, 10:13] = torch.empty(num, 3, device=env.device).uniform_(*ang_vel_range)

    robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids=env_ids)
