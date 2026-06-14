# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Export a Qmini RoboTamer RSL-RL checkpoint to deployment ONNX.

This stays close to the original RoboTamer export flow, but it builds the policy
using the modern ``rsl-rl`` 5.x actor/distribution API so it matches the training
stack used by Isaac Lab 5.1.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


QMINI_OBS_DIM = 129
QMINI_ACTION_DIM = 12
ACTOR_HIDDEN_DIMS = [512, 256]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Qmini RoboTamer policy checkpoint to ONNX.")
    parser.add_argument("--checkpoint", required=True, help="Path to RSL-RL model_*.pt checkpoint.")
    parser.add_argument(
        "--output", default=None, help="Output ONNX path. Defaults to <checkpoint_dir>/exported/policy.onnx."
    )
    parser.add_argument("--obs_dim", type=int, default=QMINI_OBS_DIM, help="Policy observation dimension.")
    parser.add_argument("--action_dim", type=int, default=QMINI_ACTION_DIM, help="Action dimension.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version. Original RoboTamer uses 12.")
    parser.add_argument("--check_samples", type=int, default=3, help="Number of random samples for export checks.")
    return parser.parse_args()


class DeployPolicy(torch.nn.Module):
    """Deployment wrapper: ``obs -> tanh-bounded actor mean``."""

    def __init__(self, actor: torch.nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


def build_actor(obs_dim: int, action_dim: int) -> torch.nn.Module:
    from pace_sim2real.utils.robo_tamer_actor_critic import TanhGaussianDistribution
    from rsl_rl.models import MLPModel

    obs = {"policy": torch.zeros(1, obs_dim)}
    obs_groups = {"actor": ["policy"]}
    return MLPModel(
        obs=obs,
        obs_groups=obs_groups,
        obs_set="actor",
        output_dim=action_dim,
        hidden_dims=ACTOR_HIDDEN_DIMS,
        activation="relu",
        obs_normalization=False,
        distribution_cfg={
            "class_name": TanhGaussianDistribution,
            "init_std": 0.8,
            "std_type": "scalar",
        },
    )


def _extract_state_dict(checkpoint: dict) -> dict:
    for key in ("actor_state_dict", "model_state_dict", "actor_critic_state_dict", "policy_state_dict"):
        if key in checkpoint:
            return checkpoint[key]
    if all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint
    raise KeyError(f"Cannot find actor weights in checkpoint. Available keys: {list(checkpoint.keys())}")


def _load_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint)!r}")
    state_dict = _extract_state_dict(checkpoint)
    result = model.load_state_dict(state_dict, strict=False)
    if isinstance(result, bool):
        if not result:
            raise RuntimeError("Checkpoint loading returned False.")
        return
    missing, unexpected = result
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    ignored_missing = {"std", "distribution.std_param", "distribution.log_std_param"}
    real_missing = [key for key in missing if key not in ignored_missing]
    if real_missing:
        raise RuntimeError(f"Missing checkpoint keys: {real_missing}")


def _check_onnx(path: str, model: torch.nn.Module, obs_dim: int, action_dim: int, samples: int) -> None:
    try:
        import onnx
    except ImportError:
        print("[WARN] onnx is not installed; skipping graph checks.")
        return

    graph = onnx.load(path).graph
    input_names = [node.name for node in graph.input]
    output_names = [node.name for node in graph.output]
    op_types = [node.op_type for node in graph.node]
    print(f"[CHECK] ONNX inputs : {input_names}")
    print(f"[CHECK] ONNX outputs: {output_names}")
    print(f"[CHECK] Has Tanh    : {'Tanh' in op_types}")
    if input_names != ["input"] or output_names != ["output"]:
        raise RuntimeError("Qmini SDK expects ONNX names exactly: input -> output.")
    if "Tanh" not in op_types:
        raise RuntimeError("Exported ONNX has no Tanh; it does not match RoboTamer deployment inference.")

    try:
        import onnxruntime as ort
    except ImportError:
        print("[WARN] onnxruntime is not installed; skipping runtime equivalence checks.")
        return

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    max_gap = 0.0
    model.eval()
    for i in range(samples):
        dummy = torch.rand(1, obs_dim, dtype=torch.float32)
        with torch.inference_mode():
            pt_out = model(dummy).detach().cpu().numpy()
        ort_out = session.run(None, {"input": dummy.numpy()})[0]
        max_gap = max(max_gap, float(abs(pt_out - ort_out).max()))
        if pt_out.shape != (1, action_dim) or ort_out.shape != (1, action_dim):
            raise RuntimeError(f"Unexpected output shape: PyTorch={pt_out.shape}, ONNX={ort_out.shape}")
        if abs(pt_out).max() > 1.0001 or abs(ort_out).max() > 1.0001:
            raise RuntimeError(f"Output exceeded [-1, 1] on sample {i}.")
    print(f"[CHECK] Max PyTorch/ONNX gap over {samples} sample(s): {max_gap:.8g}")


def main() -> None:
    args = parse_args()
    checkpoint_path = os.path.abspath(args.checkpoint)
    output_path = args.output or os.path.join(os.path.dirname(checkpoint_path), "exported", "policy.onnx")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Building actor   : obs={args.obs_dim}, action={args.action_dim}", flush=True)
    actor = build_actor(args.obs_dim, args.action_dim).to("cpu").eval()
    print(f"[INFO] Loading checkpoint: {checkpoint_path}", flush=True)
    _load_checkpoint(actor, checkpoint_path)
    policy = DeployPolicy(actor).eval()

    dummy = torch.rand(1, args.obs_dim, dtype=torch.float32)
    with torch.inference_mode():
        sample_output = policy(dummy)
    print(
        f"[CHECK] PyTorch sample output shape={tuple(sample_output.shape)}, "
        f"max_abs={sample_output.abs().max().item():.6f}",
        flush=True,
    )
    if sample_output.shape != (1, args.action_dim):
        raise RuntimeError(f"Unexpected PyTorch output shape: {tuple(sample_output.shape)}")
    if sample_output.abs().max().item() > 1.0001:
        raise RuntimeError("PyTorch deployment output exceeded [-1, 1]; tanh inference is not active.")
    print(f"[INFO] Exporting ONNX    : {output_path}", flush=True)
    torch.onnx.export(
        policy,
        dummy,
        output_path,
        verbose=False,
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
    )
    _check_onnx(output_path, policy, args.obs_dim, args.action_dim, args.check_samples)
    print("[INFO] Deployment ONNX export completed successfully.")


if __name__ == "__main__":
    main()
