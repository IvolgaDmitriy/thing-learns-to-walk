"""Bounded means retain native sampling, export and explicit checkpoint semantics."""

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from thing_learns_to_walk.policy import policy_interface, validate_interface
from thing_learns_to_walk.tasks.flat.actor import (
    BOUNDED_MEAN_ACTOR,
    BoundedMeanActor,
    configure_checkpoint_actor,
)


def make_actor(cls=BoundedMeanActor, distribution="GaussianDistribution"):
    observations = TensorDict({"actor": torch.randn(4, 3)}, batch_size=[4])
    config = {"class_name": distribution, "init_std": 0.5, "std_range": (0.03, 0.5)} if distribution else None
    model = cls(
        observations,
        {"actor": ["actor"]},
        "actor",
        2,
        hidden_dims=(8,),
        obs_normalization=True,
        distribution_cfg=config,
    )
    return model, observations


def test_bounded_mean_keeps_opposite_action_probability_and_native_jit_matches_inference():
    plain, observations = make_actor(MLPModel)
    last = [layer for layer in plain.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.copy_(torch.tensor([-3.0, 3.0]))
    bounded, _ = make_actor()
    bounded.load_state_dict(plain.state_dict())
    plain(observations, stochastic_output=True)
    bounded(observations, stochastic_output=True)
    assert (plain.output_mean.abs() > 1).all()
    assert (bounded.output_mean.abs() <= 1).all()
    for model, lower in ((plain, False), (bounded, True)):
        mean, std = model.output_distribution_params
        p_zero = torch.distributions.Normal(mean, std).cdf(torch.zeros_like(mean))
        p_opposite = torch.where(model.output_mean > 0, p_zero, 1 - p_zero)
        if lower:
            assert (p_opposite >= 0.0227).all()
        else:
            assert (p_opposite < 1e-5).all()
    # Export must preserve the transform with input-dependent predictions too.
    last = [layer for layer in bounded.mlp.modules() if isinstance(layer, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.fill_(0.1)
        last.bias.zero_()
    jit = torch.jit.script(bounded.as_jit())
    torch.testing.assert_close(jit(observations["actor"]), bounded(observations), rtol=0, atol=0)


@pytest.mark.parametrize("distribution", [None, "HeteroscedasticGaussianDistribution"])
def test_bounded_mean_rejects_a_scale_head_or_deterministic_critic(distribution):
    with pytest.raises(ValueError, match="state-independent Gaussian"):
        make_actor(distribution=distribution)


@pytest.mark.parametrize("bounded", [False, True])
def test_checkpoint_selects_matching_mean_transform_and_rejects_silent_reinterpretation(tmp_path, bounded):
    cfg = load_env_cfg("WujiHand2-Flat")
    model, _ = make_actor() if bounded else make_actor(MLPModel)
    interface = policy_interface(cfg, model)
    plain = policy_interface(cfg)
    if bounded:
        assert interface["actor_mean_activation"] == "tanh"
        with pytest.raises(ValueError, match="actor_mean_activation"):
            validate_interface(plain, interface)
    else:
        assert interface == plain
    checkpoint = tmp_path / "model.pt"
    torch.save({"infos": {"policy_interface": interface}}, checkpoint)
    agent = load_rl_cfg("WujiHand2-Flat")
    agent.actor.class_name = BOUNDED_MEAN_ACTOR if not bounded else "MLPModel"
    configure_checkpoint_actor(cfg, agent, checkpoint)
    assert agent.actor.class_name == (BOUNDED_MEAN_ACTOR if bounded else "MLPModel")


def test_unknown_mean_transform_is_rejected_and_baseline_never_reads_flat_metadata(tmp_path):
    checkpoint = tmp_path / "model.pt"
    torch.save({"infos": {"policy_interface": {"actor_mean_activation": "unknown"}}}, checkpoint)
    with pytest.raises(ValueError, match="Unsupported Flat"):
        configure_checkpoint_actor(load_env_cfg("WujiHand2-Flat"), load_rl_cfg("WujiHand2-Flat"), checkpoint)
    cfg, agent = load_env_cfg("WujiHand2-Baseline"), load_rl_cfg("WujiHand2-Baseline")
    before = agent.actor.class_name
    configure_checkpoint_actor(cfg, agent, tmp_path / "missing.pt")
    assert agent.actor.class_name == before
