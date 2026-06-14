"""RoboTamer-compatible helpers for modern RSL-RL versions."""

from __future__ import annotations

import torch

from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import GaussianDistribution


def register_robo_tamer_actor_critic() -> None:
    """Backward-compatibility shim kept for older scripts.

    Older Qmini code registered a custom ``ActorCritic`` class into ``rsl_rl.modules``.
    Modern ``rsl-rl`` (5.x) no longer uses that API, so RoboTamer compatibility now lives in
    :class:`TanhGaussianDistribution` and this function intentionally becomes a no-op.
    """

    return None


class TanhGaussianDistribution(GaussianDistribution):
    """Gaussian policy with ``tanh``-bounded mean for RoboTamer compatibility."""

    def update(self, mlp_output: torch.Tensor) -> None:
        super().update(torch.tanh(mlp_output))

    def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.tanh(mlp_output)

    def as_deterministic_output_module(self) -> torch.nn.Module:
        return _TanhDeterministicOutput()


class _TanhDeterministicOutput(torch.nn.Module):
    """Export-friendly deterministic head used by TorchScript/ONNX exports."""

    def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
        return torch.tanh(mlp_output)


class RoboTamerMLPModel(MLPModel):
    """Compatibility wrapper around ``MLPModel`` for IsaacLab's deprecated PPO config path.

    IsaacLab 0.54 still materializes some deprecated rsl-rl config fields such as
    ``stochastic`` and ``init_noise_std`` when converting old-style PPO configs. The modern
    ``rsl_rl.models.MLPModel`` constructor does not accept those kwargs anymore, so we absorb
    them here and keep the rest of the model path unchanged.
    """

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        *args,
        stochastic=None,
        init_noise_std=None,
        noise_std_type=None,
        state_dependent_std=None,
        **kwargs,
    ) -> None:
        super().__init__(obs, obs_groups, obs_set, output_dim, *args, **kwargs)
