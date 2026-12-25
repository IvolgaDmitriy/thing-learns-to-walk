# SPDX-License-Identifier: MIT
"""Reset-time dynamics sampled from the current world's practice stage."""

import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import requires_model_fields

from thing_learns_to_walk.common.randomization import randomize_effort, randomize_gains
from thing_learns_to_walk.common.schedule import randomization_state

from ..ok.randomization import randomize_hand_mass_com, randomize_mat_contacts
from .curriculum import practice, training


def _profile(env, env_ids):
    term = practice(env)
    return term.table[term.stage[env_ids], 3]


def sample(env, env_ids):
    state = randomization_state(env)
    state.sample(env_ids)
    if training(env):
        state.levels[env_ids] *= _profile(env, env_ids)


@requires_model_fields(*randomize_hand_mass_com.model_fields, recompute=randomize_hand_mass_com.recompute)
def inertia(env, env_ids, asset_cfg):
    palm = None
    if training(env):
        profile = _profile(env, env_ids)
        # A 25 mm full range gives 3 mm and 10 mm on the two lighter profiles.
        ratio = torch.where(profile == 0.1, 1.2, torch.where(profile == 0.25, 1.6, 1.0))
        palm = randomization_state(env).levels[env_ids] * ratio
    randomize_hand_mass_com(env, env_ids, asset_cfg, palm)


@requires_model_fields(*randomize_mat_contacts.model_fields)
def contacts(env, env_ids, asset_cfg):
    bounds = None
    if training(env):
        state = randomization_state(env)
        level = _profile(env, env_ids)[:, None]
        low, high = state.cfg.finger_friction_range
        bounds = (
            torch.where(level == 0.1, 0.8, torch.where(level == 0.25, 0.5, low)),
            torch.where(level == 0.1, 1.2, torch.where(level == 0.25, 1.5, high)),
        )
    randomize_mat_contacts(env, env_ids, asset_cfg, bounds)


@requires_model_fields(*dr.pd_gains.model_fields, *dr.effort_limits.model_fields)
def motors(env, env_ids, kp_range, kd_range, effort_limit_range):
    if not training(env):
        randomize_gains(env, env_ids, kp_range, kd_range)
        randomize_effort(env, env_ids, effort_limit_range)
        return
    state = randomization_state(env)
    profiles = torch.where(state.levels[env_ids] > 0, _profile(env, env_ids), 0.0)

    def scale(bounds, level):
        return tuple(1 + (value - 1) * level * state.level * state.cfg.motor_scale for value in bounds)

    for level, gain in ((0.0, 0.0), (0.1, 3 / 22), (0.25, 10 / 22), (1.0, 1.0)):
        ids = env_ids[profiles == level]
        if len(ids):
            dr.pd_gains(env, ids, kp_range=scale(kp_range, gain), kd_range=scale(kd_range, gain))
            dr.effort_limits(env, ids, effort_limit_range=scale(effort_limit_range, level))
