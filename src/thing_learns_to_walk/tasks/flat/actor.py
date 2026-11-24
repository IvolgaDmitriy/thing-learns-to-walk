# SPDX-License-Identifier: MIT
"""Optional bounded Gaussian mean, using the native RSL-RL model and loss."""

from pathlib import Path

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import GaussianDistribution

from thing_learns_to_walk.policy import checkpoint_interface

BOUNDED_MEAN_ACTOR = "thing_learns_to_walk.tasks.flat.actor:BoundedMeanActor"


class BoundedMeanActor(MLPModel):
    actor_mean_activation = "tanh"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # A state-dependent scale head must not receive this mean activation.
        if type(self.distribution) is not GaussianDistribution:
            raise ValueError("BoundedMeanActor requires the state-independent Gaussian distribution")
        self.mlp.add_module("mean_bound", torch.nn.Tanh())


def configure_checkpoint_actor(env_cfg, agent_cfg, checkpoint):
    """Select Flat's known mean transform before constructing an inference model."""
    if env_cfg.policy_variant != "flat":
        return
    path = Path(checkpoint)
    state = torch.load(path, map_location="cpu", weights_only=False)
    activation = checkpoint_interface(path, state).get("actor_mean_activation", "identity")
    classes = {"identity": "MLPModel", "tanh": BOUNDED_MEAN_ACTOR}
    if activation not in classes:
        raise ValueError(f"Unsupported Flat actor mean activation: {activation}")
    agent_cfg.actor.class_name = classes[activation]
