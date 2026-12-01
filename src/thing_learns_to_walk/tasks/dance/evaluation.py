# SPDX-License-Identifier: MIT
"""Deterministic tracking evaluation, counting only each world's first episode."""

import torch
from mjlab.utils.lab_api.math import quat_error_magnitude

from . import mdp
from .quality import movement_quality


def evaluate_tracking(env, wrapper, policy, seconds):
    """Start at evenly spaced reference phases; exclude all post-failure samples.

    Nominal worlds represent different initial phases, not independent stochastic
    replicates. Trace frames from dead worlds have an explicit inactive mask.
    """
    command = mdp.motion(env)
    ids = torch.arange(env.num_envs, device=env.device)
    start_frames = ids * command.motion.time_step_total // env.num_envs
    wrapper.reset()
    command.reset_to_frame(ids, start_frames)
    env.scene.write_data_to_sim()
    env.sim.forward()
    command.update_relative_body_poses()
    env.sim.sense()
    env.observation_manager.reset(ids)
    obs = env.observation_manager.compute(update_history=True)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    first_failure_s = torch.full((env.num_envs,), float(seconds), device=env.device)
    resets = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    names = (
        "active",
        "qpos",
        "joint_pos",
        "reference_joint_pos",
        "joint_rmse_rad",
        "gesture_rmse_rad",
        "tip_rmse_m",
        "anchor_error_m",
        "anchor_error_rad",
        "tripod_loaded",
        "com_margin_m",
        "phase",
        "reference_anchor_pos_w",
        "reference_anchor_quat_w",
        "raw_actions",
        "action_target",
        "filtered_target",
        "actuator_force",
        "contact_pos_w",
        "contact_loaded",
        "support_slip_cost",
        "local_tip_rmse_m",
        "palm_tilt_error_rad",
    )
    trace = {name: [] for name in names}
    # Keep lazily allocated simulator/drive buffers reusable after evaluation.
    # inference_mode() would make those buffers unmodifiable by later resets.
    with torch.no_grad():
        for step in range(round(seconds / env.step_dt)):
            actions = policy(obs)
            if not torch.isfinite(actions).all():
                raise RuntimeError("Dance policy produced non-finite actions")
            error = command.robot_joint_pos - command.joint_pos
            values = {
                "active": alive.clone(),
                "qpos": env.sim.data.qpos.clone(),
                "joint_pos": command.robot_joint_pos.clone(),
                "reference_joint_pos": command.joint_pos.clone(),
                "joint_rmse_rad": error.square().mean(-1).sqrt(),
                "gesture_rmse_rad": error.reshape(env.num_envs, 5, 4)[:, (1, 3)].square().mean((-1, -2)).sqrt(),
                "tip_rmse_m": mdp.tracking_metric(env, "tip_rmse_m"),
                "anchor_error_m": (command.robot_anchor_pos_w - command.anchor_pos_w).norm(dim=-1),
                "anchor_error_rad": quat_error_magnitude(command.robot_anchor_quat_w, command.anchor_quat_w),
                "tripod_loaded": mdp.contact_state(env)[0][:, (0, 2, 4)].all(-1),
                "com_margin_m": mdp.com_margin(env),
                "phase": command.phase,
                "reference_anchor_pos_w": command.anchor_pos_w.clone(),
                "reference_anchor_quat_w": command.anchor_quat_w.clone(),
                "raw_actions": actions.clone(),
                "action_target": env.action_manager.get_term("joint_pos").target.clone(),
                "filtered_target": env.scene["robot"].actuators[0].filtered.clone(),
                "actuator_force": env.scene["robot"].data.actuator_force.clone(),
                "contact_pos_w": mdp.contact_state(env)[2].clone(),
                "contact_loaded": mdp.contact_state(env)[0].clone(),
                "support_slip_cost": mdp.support_slip(env),
                "local_tip_rmse_m": mdp.local_tip_error(env)
                .reshape(env.num_envs, 5, 3)
                .square()
                .sum(-1)
                .mean(-1)
                .sqrt(),
                "palm_tilt_error_rad": 2
                * torch.asin(
                    ((command.robot.data.projected_gravity_b - mdp.reference_gravity(env)).norm(dim=-1) / 2).clamp(0, 1)
                ),
            }
            for name, value in values.items():
                trace[name].append(value.detach().cpu())
            obs, rewards, done, _ = wrapper.step(actions)
            if not torch.isfinite(rewards).all() or not torch.isfinite(env.sim.data.qpos).all():
                raise RuntimeError("Dance evaluation produced non-finite physics")
            failed = done.bool() & alive
            first_failure_s[failed] = (step + 1) * env.step_dt
            resets += done.long()
            alive &= ~failed
    arrays = {name: torch.stack(values).numpy() for name, values in trace.items()}
    active = torch.as_tensor(arrays["active"])
    counts = active.sum(0).clamp_min(1)
    results = {
        "protocol": "dance_phase_grid_first_episode_v1",
        "scope": "nominal simulation; evenly spaced initial phases; deterministic actions; no hardware claim",
        "seconds": seconds,
        "policy_hz": 1 / env.step_dt,
        "start_frames": start_frames.cpu().tolist(),
        "survival_fraction": alive.float().mean().item(),
        "survived_by_env": alive.cpu().tolist(),
        "episode_duration_s": first_failure_s.cpu().tolist(),
        "resets_by_env": resets.cpu().tolist(),
    }
    for name in (*names[4:11], "local_tip_rmse_m", "palm_tilt_error_rad"):
        values = torch.as_tensor(arrays[name])
        results[name] = (values * active).sum().item() / active.sum().item()
        results[name + "_by_env"] = ((values * active).sum(0) / counts).tolist()
    for name in ("joint_pos", "reference_joint_pos"):
        value = torch.as_tensor(arrays[name])
        minimum = value.masked_fill(~active[..., None], float("inf")).amin(0)
        maximum = value.masked_fill(~active[..., None], float("-inf")).amax(0)
        results[name + "_range_rad_by_env"] = (maximum - minimum).tolist()
    results["quality"] = movement_quality(arrays, env.step_dt, command.motion.time_step_total * env.step_dt)
    return results, arrays
