# SPDX-License-Identifier: MIT
"""Flat PPO diagnostics and projection of Gaussian scale parameters."""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules.distribution import GaussianDistribution


def value_fit(values, returns, distributed=False):
    target = returns.double().flatten()
    error = target - values.double().flatten()
    moments = torch.stack(
        (target.new_tensor(target.numel()), target.sum(), target.square().sum(), error.sum(), error.square().sum())
    )
    if distributed:
        torch.distributed.all_reduce(moments)
    n, total, squares, residual, residual_squares = moments
    variance = (squares / n - (total / n).square()).clamp_min(0)
    residual_variance = (residual_squares / n - (residual / n).square()).clamp_min(0)
    valid = variance > 1e-12
    return {
        "explained_variance": torch.where(valid, 1 - residual_variance / variance.clamp_min(1e-12), 0).item(),
        "variance_valid": valid.float().item(),
        "mse": (residual_squares / n).item(),
        "return_std": variance.sqrt().item(),
    }


class DiagnosticPPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._std_projection_hook = self.optimizer.register_step_post_hook(self._project_std)

    def _std_parameter(self):
        distribution = self.get_policy().distribution
        if not isinstance(distribution, GaussianDistribution):
            return None, None
        if distribution.std_type == "scalar":
            return getattr(distribution, "std_param", None), distribution.std_range
        return getattr(distribution, "log_std_param", None), distribution.log_std_range

    @torch.no_grad()
    def _project_std(self, *_):
        parameter, bounds = self._std_parameter()
        if parameter is not None:
            # Clamp the parameter itself after every minibatch. Clamping only
            # its forward value leaves a zero gradient outside the interval.
            parameter.clamp_(*bounds)

    @torch.no_grad()
    def compute_returns(self, obs):
        super().compute_returns(obs)
        self.rollout_fit = value_fit(self.storage.values, self.storage.returns, self.is_multi_gpu)

    def update(self):
        # Recover scales loaded from older checkpoints at the first training
        # update. Loading and inference keep every checkpoint tensor unchanged.
        self._project_std()
        losses = super().update()
        # Upstream clear() resets the storage cursor and retains its tensors.
        # Measure fit against these fixed GAE targets; this is not held-out quality.
        with torch.no_grad():
            observations = self.storage.observations.flatten(0, 1)
            predictions = torch.cat([self.critic(chunk) for chunk in observations.split(4096)])
            fitted = value_fit(predictions, self.storage.returns, self.is_multi_gpu)
        losses.update({f"critic_rollout_{key}": value for key, value in self.rollout_fit.items()})
        losses.update({f"critic_fit_{key}": value for key, value in fitted.items()})
        parameter, _ = self._std_parameter()
        if parameter is not None:
            std = parameter if self.get_policy().distribution.std_type == "scalar" else parameter.exp()
            losses["actor_std_min"] = std.detach().min().item()
            losses["actor_std_max"] = std.detach().max().item()
            losses["actor_std_gradient_norm"] = (
                parameter.grad.detach().norm().item() if parameter.grad is not None else 0.0
            )
        return losses
