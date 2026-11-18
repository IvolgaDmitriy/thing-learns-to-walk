# SPDX-License-Identifier: MIT
from types import SimpleNamespace

import torch


def test_command_sampler():
    from thing_learns_to_walk.tasks.baseline.mdp import HandVelocityCommandCfg

    env = SimpleNamespace(num_envs=256, device="cpu", step_dt=0.01)
    cfg = HandVelocityCommandCfg(resampling_time_range=(3.0, 6.0), stand_fraction=0.0)
    command = cfg.build(env)
    ids = torch.arange(256)
    command._resample_command(ids)
    assert (command.command.abs() <= torch.tensor(cfg.limits)).all()
    assert (command.command[:, :2].norm(dim=-1) <= cfg.max_linear_speed + 1e-6).all()
    assert (command.command > 0).any(0).all()
    assert (command.command < 0).any(0).all()
    cfg.stand_fraction = 1.0
    command._resample_command(ids[:128])
    assert not command.command[:128].any()
    assert command.command[128:].abs().sum() > 0


def test_fixed_command_survives_resample():
    from thing_learns_to_walk.tasks.baseline.mdp import HandVelocityCommandCfg

    env = SimpleNamespace(num_envs=3, device="cpu", step_dt=0.01)
    cfg = HandVelocityCommandCfg(resampling_time_range=(3.0, 6.0), fixed_command=(0.012, -0.006, 0.12))
    command = cfg.build(env)
    command.reset(torch.arange(3))
    expected = torch.tensor(cfg.fixed_command).repeat(3, 1)
    assert torch.equal(command.command, expected)
    command._resample_command(torch.tensor([1]))
    assert torch.equal(command.command, expected)


def test_manual_command_bounds_and_persistence():
    import pytest

    from thing_learns_to_walk.tasks.baseline.mdp import HandVelocityCommandCfg

    env = SimpleNamespace(num_envs=3, device="cpu", step_dt=0.01)
    command = HandVelocityCommandCfg(resampling_time_range=(4.0, 8.0), fixed_command=(0.0, 0.0, 0.0)).build(env)
    command.set_joystick(1.0, 1.0, 1.0, env_ids=1)
    expected = command.command.clone()
    assert torch.isclose(expected[1, :2].norm(), torch.tensor(0.025))
    assert expected[1, 0] > 0 and expected[1, 1] < 0
    assert expected[1, 2] == -0.25
    assert not expected[[0, 2]].any()
    command.reset(torch.tensor([1]))
    assert torch.equal(command.command, expected)
    command.reset(torch.tensor([0, 2]))
    assert torch.equal(command.command, expected)
    command.set_command(0.0, env_ids=1)
    command.reset(torch.arange(3))
    assert not command.command.any()
    with pytest.raises(ValueError, match="finite"):
        command.set_joystick(float("nan"), 0)
