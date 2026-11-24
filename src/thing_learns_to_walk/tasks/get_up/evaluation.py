"""Report recovery and retention separately for each sampled starting orientation."""

import math

import torch

from .contact import touching_pair_counts
from .env_cfg import HOLD_SECONDS, alignment, stance_errors, standing


@torch.inference_mode()
def evaluate_recovery(env, wrapper, policy, seconds):
    env.reset(seed=env.cfg.seed)
    obs = wrapper.get_observations()
    initial_tilt = alignment(env).acos().rad2deg()
    ticks = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    first = torch.zeros_like(ticks)
    required = math.ceil(HOLD_SECONDS / env.step_dt)
    contact_substeps = torch.zeros_like(ticks)
    steps = math.ceil(seconds / env.step_dt)
    for step in range(1, steps + 1):
        obs, _, _, _ = wrapper.step(policy(obs))
        contact_substeps += (touching_pair_counts(env) > 0).sum(dim=-1)
        ticks = torch.where(standing(env), ticks + 1, 0)
        first = torch.where((first == 0) & (ticks >= required), step, first)
    held = ticks >= required
    dz, dq = stance_errors(env)
    return {
        "inter_finger_contact_fraction_by_env": (contact_substeps / (steps * env.cfg.decimation)).tolist(),
        "success_fraction": (first > 0).float().mean().item(),
        "standing_at_end_fraction": held.float().mean().item(),
        "initial_tilt_deg": initial_tilt.tolist(),
        "final_tilt_deg": alignment(env).acos().rad2deg().tolist(),
        "final_height_error_m": dz.tolist(),
        "final_max_joint_error_rad": dq.abs().amax(-1).tolist(),
        "first_held_stand_s": [step * env.step_dt if step else None for step in first.tolist()],
        "standing_at_end": held.tolist(),
    }
