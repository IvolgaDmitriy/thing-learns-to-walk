# SPDX-License-Identifier: MIT
"""Privileged dynamics and contact observations for tabletop recovery."""

import torch

from thing_learns_to_walk.common.privileged import PRIVILEGED_DIM, PrivilegedHandState
from thing_learns_to_walk.common.schedule import randomization_state


class GetUpCriticState:
    privileged_schema = 2

    def __init__(self, cfg, env):
        self.env = env
        self.dynamics = PrivilegedHandState(cfg, env)
        self.reset_step = torch.full((env.num_envs,), env.common_step_counter, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        self.reset_step[slice(None) if env_ids is None else env_ids] = self.env.common_step_counter

    def __call__(self, env):
        if not env.cfg.privileged_critic:
            return torch.zeros(env.num_envs, PRIVILEGED_DIM + 30, device=env.device)
        pad = env.scene["pad_contact"]
        # Recovery always commands zero twist, so stop duration starts at the physical reset.
        stopped_s = (env.common_step_counter - self.reset_step) * env.step_dt
        return torch.cat(
            (
                self.dynamics(env),
                randomization_state(env).gravity_bias_quat,
                pad.qualified.float(),
                pad.contact_time.clamp(max=5) / 5,
                pad.unloaded_time / 10,
                pad.valid_force.clamp(max=20) / 10,
                pad.invalid_force.clamp(max=20) / 10,
                stopped_s[:, None].clamp(max=10) / 10,
            ),
            dim=-1,
        )
