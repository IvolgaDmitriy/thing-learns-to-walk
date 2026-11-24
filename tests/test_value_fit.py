"""Value fit is distinct from a locomotion score or held-out generalization."""

import pytest
import torch

from thing_learns_to_walk.common.ppo import value_fit


def test_value_fit_distinguishes_perfect_constant_and_wrong_predictions():
    target = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert value_fit(target, target)["explained_variance"] == pytest.approx(1)
    assert value_fit(torch.zeros_like(target), target)["explained_variance"] == pytest.approx(0)
    assert value_fit(-target, target)["explained_variance"] == pytest.approx(-3)
    fit = value_fit(target + 2, target)
    assert fit["explained_variance"] == pytest.approx(1) and fit["mse"] == pytest.approx(4)
    fit = value_fit(torch.zeros(4), torch.ones(4))
    assert fit["variance_valid"] == 0 and fit["explained_variance"] == 0
