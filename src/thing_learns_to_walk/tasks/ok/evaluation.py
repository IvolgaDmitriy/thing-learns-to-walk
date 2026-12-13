# SPDX-License-Identifier: MIT
"""Full-sequence evaluation from lying, excluding samples after the first reset."""

import torch

from thing_learns_to_walk.tasks.dance import mdp as tracking

from . import mdp
from .randomization import randomization_snapshot


def tracking_quality(arrays):
    """Report tracking separately from terminal success, using first episodes."""
    import numpy as np

    phase = arrays["phase"]
    result = {}
    for name, window in (
        ("rise", phase < 1 / 3),
        ("gesture", (phase >= 1 / 3) & (phase < 0.7)),
        ("hold", phase >= 0.7),
    ):
        active = window & arrays["active"]
        count = int(active.sum())
        value = {"samples": count}
        if count:
            value.update(
                joint_rmse_rad_by_finger=np.sqrt((arrays["finger_joint_rmse_rad"][active] ** 2).mean(0)).tolist(),
                local_tip_rmse_m_by_finger=np.sqrt((arrays["finger_tip_error_m"][active] ** 2).mean(0)).tolist(),
                max_side_tilt_deg=float(np.rad2deg(arrays["side_tilt_rad"][active].max())),
            )
        result[name] = value
    return result


def evaluate_ok(env, wrapper, policy, seconds, *, randomized=False):
    command = tracking.motion(env)
    if command.cfg.sampling_mode != "start":
        raise ValueError("OK evaluation must start every trial from lying")
    obs, _ = wrapper.reset()
    domain = {"randomization": randomization_snapshot(env)} if randomized else {}
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    ticks = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    first_hold = torch.full((env.num_envs,), float("nan"), device=env.device)
    failure = torch.full((env.num_envs,), seconds, device=env.device)
    trace = {
        key: []
        for key in (
            "active",
            "phase",
            "standing",
            "flange_load_n",
            "joint_rmse_rad",
            "qpos",
            "finger_joint_rmse_rad",
            "finger_tip_error_m",
            "side_tilt_rad",
        )
    }
    with torch.no_grad():
        for step in range(round(seconds / env.step_dt)):
            actions = policy(obs)
            if not torch.isfinite(actions).all():
                raise RuntimeError("OK policy produced non-finite actions")
            stand = mdp.standing(env) & alive
            ticks[:] = torch.where(stand, ticks + 1, 0)
            held = ticks * env.step_dt >= 0.5
            first = held & first_hold.isnan()
            first_hold[first] = (step + 1) * env.step_dt
            values = (
                alive.clone(),
                command.phase.clone(),
                stand,
                mdp.contact_loads(env)[:, -1],
                (command.robot_joint_pos - command.joint_pos).square().mean(-1).sqrt(),
                env.sim.data.qpos.clone(),
                *mdp.motion_errors(env),
            )
            for name, value in zip(trace, values, strict=True):
                trace[name].append(value.detach().cpu().clone())
            obs, rewards, done, _ = wrapper.step(actions)
            if not torch.isfinite(rewards).all() or not torch.isfinite(env.sim.data.qpos).all():
                raise RuntimeError("OK evaluation produced non-finite physics")
            failed = done.bool() & alive
            failure[failed] = (step + 1) * env.step_dt
            alive &= ~done.bool()
    arrays = {key: torch.stack(value).numpy() for key, value in trace.items()}
    return {
        "protocol": "flange_from_lying_first_episode_v1",
        "seconds": seconds,
        "scope": (
            "randomized simulation; all trials start at frame zero; no hardware claim"
            if randomized
            else "nominal simulation; all trials start at frame zero; no hardware claim"
        ),
        **domain,
        "success_fraction": (~first_hold.isnan()).float().mean().item(),
        "first_held_gesture_s": [None if not torch.isfinite(v) else v.item() for v in first_hold],
        "standing_at_end_fraction": (mdp.standing(env) & alive).float().mean().item(),
        "survival_fraction": alive.float().mean().item(),
        "episode_duration_s": failure.cpu().tolist(),
        "tracking": tracking_quality(arrays),
        "finger_order": ["thumb", "index", "middle", "ring", "little"],
    }, arrays
