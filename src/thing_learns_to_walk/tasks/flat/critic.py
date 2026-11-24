# SPDX-License-Identifier: MIT
"""Extended dynamics and contact memory for Flat's critic only."""

import torch

from thing_learns_to_walk.common.privileged import PRIVILEGED_DIM, PrivilegedHandState
from thing_learns_to_walk.common.schedule import randomization_state

from .rewards import task_state

FLAT_PRIVILEGED_DIM = PRIVILEGED_DIM + 30


class FlatCriticState:
    privileged_schema = 2

    def __init__(self, cfg, env):
        self.env = env
        self.dynamics = PrivilegedHandState(cfg, env)
        task_state(env)

    def reset(self, env_ids=None):
        task_state(self.env).reset(env_ids)

    def __call__(self, env):
        if not env.cfg.privileged_critic:
            return torch.zeros(env.num_envs, FLAT_PRIVILEGED_DIM, device=env.device)
        sensor = env.scene["pad_contact"]
        return torch.cat(
            (
                self.dynamics(env),
                randomization_state(env).gravity_bias_quat,
                sensor.qualified.float(),
                sensor.contact_time.clamp(max=5) / 5,
                sensor.unloaded_time / 10,
                sensor.valid_force.clamp(max=20) / 10,
                sensor.invalid_force.clamp(max=20) / 10,
                task_state(env).stop_elapsed[:, None] / 10,
            ),
            dim=-1,
        )
