"""RSL-RL PPO config for the manager-based QMINI RoboTamer task.

这个文件只配置算法和网络结构，不定义环境物理/奖励。训练入口 `scripts/rsl_rl/train.py`
会通过 gym task id 找到这里的 `QminiRoboTamerManagerPPORunnerCfg`，再创建 RSL-RL
的 OnPolicyRunner。
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RoboTamerTanhGaussianDistributionCfg(RslRlMLPModelCfg.DistributionCfg):
    """Distribution config for the RoboTamer tanh-bounded Gaussian actor."""

    class_name: str = "pace_sim2real.utils.robo_tamer_actor_critic:TanhGaussianDistribution"
    init_std: float = 0.8
    std_type: str = "scalar"


@configclass
class QminiRoboTamerManagerPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Qmini manager-based locomotion 的 PPO runner 配置。"""

    # 每个 env 一次 rollout 收集 24 个 policy step，然后进行一次 PPO 更新。
    num_steps_per_env = 24
    # 最大训练迭代数。服务器训练时可用 --max_iterations 覆盖。
    max_iterations = 5000
    save_interval = 200
    # 日志和 checkpoint 默认保存在 logs/rsl_rl/qmini_robo_tamer_manager/。
    experiment_name = "qmini_robo_tamer_manager"
    empirical_normalization = False
    # actor/critic 均为两层 MLP。actor 输入 policy obs，critic 输入 privileged obs。
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        class_name="pace_sim2real.utils.robo_tamer_actor_critic:RoboTamerMLPModel",
        hidden_dims=[512, 256],
        activation="relu",
        obs_normalization=False,
        distribution_cfg=RoboTamerTanhGaussianDistributionCfg(),
    )
    critic = RslRlMLPModelCfg(
        class_name="pace_sim2real.utils.robo_tamer_actor_critic:RoboTamerMLPModel",
        hidden_dims=[512, 256],
        activation="relu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        # PPO 超参数：clip、entropy、GAE、KL adaptive schedule 等。
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0005,
        num_learning_epochs=3,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
