"""Gaussian scale adaptation survives excursions to configured bounds."""

import math

import pytest
import torch
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

from thing_learns_to_walk.common.ppo import DiagnosticPPO


def make_algorithm(std_type):
    observations = TensorDict({"actor": torch.zeros(4, 3), "critic": torch.zeros(4, 5)}, batch_size=[4])
    groups = {"actor": ["actor"], "critic": ["critic"]}
    actor = MLPModel(
        observations,
        groups,
        "actor",
        2,
        hidden_dims=(8,),
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
            "std_range": (0.03, 0.5),
            "std_type": std_type,
        },
    )
    critic = MLPModel(observations, groups, "critic", 1, hidden_dims=(8,))
    storage = RolloutStorage("rl", 4, 4, observations, [2], "cpu")
    return DiagnosticPPO(actor, critic, storage, learning_rate=0.001, entropy_coef=0.005)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_optimizer_projection_restores_scale_gradient_and_allows_scale_to_decrease(std_type):
    algorithm = make_algorithm(std_type)
    distribution = algorithm.get_policy().distribution
    parameter = distribution.std_param if std_type == "scalar" else distribution.log_std_param
    upper = 0.5 if std_type == "scalar" else math.log(0.5)
    with torch.no_grad():
        parameter.fill_(upper + 0.01)

    def loss():
        distribution.update(torch.zeros(4, 2))
        return -distribution.log_prob(torch.zeros(4, 2)).mean() - 0.005 * distribution.entropy.mean()

    loss().backward()
    assert not parameter.grad.any()  # Reproduce the upstream forward-clamp dead zone.
    algorithm.optimizer.step()
    torch.testing.assert_close(parameter, torch.full_like(parameter, upper), rtol=0, atol=0)

    algorithm.optimizer.zero_grad()
    loss().backward()
    assert (parameter.grad > 0).all()
    algorithm.optimizer.step()
    distribution.update(torch.zeros(4, 2))
    assert (distribution.std < 0.5).all() and (distribution.std >= 0.03).all()


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_loading_preserves_scale_tensors_and_projection_hook_survives_optimizer_restore(std_type):
    source = make_algorithm(std_type)
    distribution = source.get_policy().distribution
    parameter = distribution.std_param if std_type == "scalar" else distribution.log_std_param
    lower = 0.03 if std_type == "scalar" else math.log(0.03)
    with torch.no_grad():
        parameter.fill_(lower - 0.1)
    saved = source.save()
    target = make_algorithm(std_type)
    target.load(saved, load_cfg=None, strict=True)
    target_parameter, _ = target._std_parameter()
    torch.testing.assert_close(target_parameter, parameter, rtol=0, atol=0)
    # The hook must remain installed after native optimizer.load_state_dict().
    target_parameter.grad = torch.zeros_like(target_parameter)
    target.optimizer.step()
    torch.testing.assert_close(target_parameter, torch.full_like(target_parameter, lower), rtol=0, atol=0)
