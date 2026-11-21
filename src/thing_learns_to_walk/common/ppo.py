# SPDX-License-Identifier: MIT
"""Value-fit diagnostics around the unchanged upstream PPO update."""

import torch
from rsl_rl.algorithms import PPO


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
    @torch.no_grad()
    def compute_returns(self, obs):
        super().compute_returns(obs)
        self.rollout_fit = value_fit(self.storage.values, self.storage.returns, self.is_multi_gpu)

    def update(self):
        losses = super().update()
        # Upstream clear() resets the storage cursor and retains its tensors.
        # Measure fit against these fixed GAE targets; this is not held-out quality.
        with torch.no_grad():
            observations = self.storage.observations.flatten(0, 1)
            predictions = torch.cat([self.critic(chunk) for chunk in observations.split(4096)])
            fitted = value_fit(predictions, self.storage.returns, self.is_multi_gpu)
        losses.update({f"critic_rollout_{key}": value for key, value in self.rollout_fit.items()})
        losses.update({f"critic_fit_{key}": value for key, value in fitted.items()})
        return losses
