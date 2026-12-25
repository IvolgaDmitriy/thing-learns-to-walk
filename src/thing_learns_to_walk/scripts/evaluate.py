# SPDX-License-Identifier: MIT
"""Evaluate locomotion, tabletop recovery, or first-episode motion tracking."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul

from thing_learns_to_walk.policy import file_sha256
from thing_learns_to_walk.runner import HandOnPolicyRunner
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.baseline import mdp
from thing_learns_to_walk.tasks.flat.actor import configure_checkpoint_actor

COMMANDS = (
    (0.0, 0.0, 0.0),
    (0.02, 0.0, 0.0),
    (-0.02, 0.0, 0.0),
    (0.0, 0.02, 0.0),
    (0.0, -0.02, 0.0),
    (0.0, 0.0, 0.2),
    (0.0, 0.0, -0.2),
)


def sampled_rows(values, counts):
    """Missing post-settling episodes have no measured posture, rather than zero."""
    return [row if count > 0 else None for row, count in zip(values.tolist(), counts.tolist(), strict=True)]


def command_gain(command, motion, counts, dt):
    """Signed realized displacement along a held command / requested displacement."""
    vx, vy, yaw = command
    if vx or vy:
        projected = (vx * motion[:, 0] + vy * motion[:, 1]) / (vx**2 + vy**2)
    elif yaw:
        projected = motion[:, 2] / yaw
    else:
        return [None] * len(counts)
    return sampled_rows(projected / (counts.clamp_min(1) * dt), counts)


def write_evaluation_config(args):
    (args.output / "evaluation-config.json").write_text(
        json.dumps(
            {**vars(args), "output": str(args.output), "checkpoint_sha256": file_sha256(Path(args.checkpoint))},
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs-per-command", "--num-trials", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--yaw-rate", type=float)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--heading-hold", action="store_true")
    parser.add_argument("--motion-file", type=Path, help="Override the checkpoint's motion reference")
    parser.add_argument(
        "--randomization-level",
        type=float,
        default=0.0,
        help="Fixed DR strength in [0, 1]; zero selects nominal playback",
    )
    parser.add_argument(
        "--gait-trace",
        action="store_true",
        help="Save finger amplitude, rhythm and loaded-site motion",
    )
    args = parser.parse_args()
    if not 1 < args.seconds < float("inf") or args.num_envs_per_command < 1:
        parser.error("Use more than one second and at least one world per command")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    n = args.num_envs_per_command
    if not 0 <= args.randomization_level <= 1:
        parser.error("--randomization-level must be in [0, 1]")
    cfg = load_env_cfg(args.task, play=args.randomization_level == 0)
    motion_cfg = cfg.commands.get("motion")
    if motion_cfg is not None:
        if args.randomization_level and cfg.policy_variant != "ok":
            parser.error("Dance evaluation uses nominal tracking and does not support randomization")
        archived = Path(args.checkpoint).parent / "motion/reference.npz"
        if args.motion_file is not None:
            motion_cfg.motion_file = str(args.motion_file)
        elif archived.is_file():
            motion_cfg.motion_file = str(archived)
        motion_cfg.debug_vis = False
        if args.randomization_level:
            motion_cfg.sampling_mode = motion_cfg.reset_mode = "start"
            for group in cfg.observations.values():
                group.enable_corruption = False
    elif args.motion_file is not None:
        parser.error("--motion-file applies only to motion-tracking tasks")
    agent = load_rl_cfg(args.task)
    configure_checkpoint_actor(cfg, agent, args.checkpoint)
    cfg.scene.num_envs = n
    cfg.seed = args.seed
    twist_cfg = cfg.commands.get("twist")
    if twist_cfg is None:
        if args.heading_hold or args.gait_trace or args.speed is not None or args.yaw_rate is not None:
            parser.error("Velocity and gait options apply only to walking tasks")
        if motion_cfg is None:
            cfg.events["reset"].params["near_stance_fraction"] = 0.0
    else:
        args.speed = 0.10 if args.speed is None else args.speed
        args.yaw_rate = 0.2 if args.yaw_rate is None else args.yaw_rate
        command_values = tuple(
            (x * args.speed / 0.02, y * args.speed / 0.02, yaw * args.yaw_rate / 0.2)
            for x, y, yaw in COMMANDS
            if not (twist_cfg.forward_only and x < 0)
        )
        cfg.scene.num_envs = len(command_values) * n
        if not (0 < args.speed <= min(twist_cfg.max_linear_speed, *twist_cfg.limits[:2])):
            parser.error("--speed must be positive and within the task's linear command range")
        if not (0 < args.yaw_rate <= twist_cfg.limits[2]):
            parser.error("--yaw-rate must be positive and within the task's yaw command range")
        twist_cfg.heading_hold = args.heading_hold
        twist_cfg.debug_vis = False
    cfg.terminations.pop("time_out", None)
    # Randomized evaluation uses the training configuration, always without guidance.
    cfg.events.pop("lateral_spring", None)
    if cfg.policy_variant in ("balance_v4", "balance_v5"):
        cfg.events.pop("stabilize", None)
        cfg.events.pop("push", None)
        cfg.curriculum.clear()
    cfg.randomization.mode = "fixed" if args.randomization_level else "off"
    cfg.randomization.final_level = args.randomization_level
    cfg.randomization.nominal_fraction = 0
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
        agent.upload_model = False
        runner = HandOnPolicyRunner(wrapper, asdict(agent), device=env.device)
        runner.load(args.checkpoint, load_cfg={"actor": True})
        policy = runner.get_inference_policy(device=env.device)
        args.output.mkdir(parents=True, exist_ok=True)
        if motion_cfg is not None:
            import numpy as np

            if cfg.policy_variant == "ok":
                from thing_learns_to_walk.tasks.ok.evaluation import evaluate_ok

                results, arrays = evaluate_ok(
                    env, wrapper, policy, args.seconds, randomized=args.randomization_level > 0
                )
            else:
                from thing_learns_to_walk.tasks.dance.evaluation import evaluate_tracking

                results, arrays = evaluate_tracking(env, wrapper, policy, args.seconds)
            np.savez_compressed(args.output / "tracking-trace.npz", **arrays)
            (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")
            args.motion_file = str(motion_cfg.motion_file)
            write_evaluation_config(args)
            print(json.dumps(results), flush=True)
            return
        if twist_cfg is None:
            from thing_learns_to_walk.tasks.get_up.evaluation import evaluate_recovery

            results = evaluate_recovery(env, wrapper, policy, args.seconds)
            (args.output / "evaluation.json").write_text(json.dumps(results, indent=2))
            write_evaluation_config(args)
            print(json.dumps(results))
            return
        commands = torch.tensor(command_values, device=env.device).repeat_interleave(n, dim=0)
        term = env.command_manager.get_term("twist")
        for i, command in enumerate(command_values):
            term.set_command(*command, env_ids=torch.arange(i * n, (i + 1) * n, device=env.device))
        obs, _ = wrapper.reset()
        from thing_learns_to_walk.common.privileged import randomization_snapshot

        initial_randomization = randomization_snapshot(env)
        balance = None
        if cfg.policy_variant in ("balance_v2", "balance_v3", "balance_v4", "balance_v5"):
            from thing_learns_to_walk.tasks.ok.randomization import randomization_snapshot as hand_snapshot

            initial_randomization.update(hand_snapshot(env))
        if cfg.policy_variant in ("balance", "balance_v2", "balance_v3", "balance_v4", "balance_v5"):
            from thing_learns_to_walk.tasks.balance.evaluation import BalanceMetrics, ball_parameters

            if cfg.policy_variant in ("balance_v3", "balance_v4", "balance_v5"):
                from thing_learns_to_walk.tasks.balance_v3.evaluation import SteppingMetrics

                balance = SteppingMetrics(env)
            else:
                balance = BalanceMetrics(env)
            initial_randomization.update(ball_parameters(env))
        initial_position = env.scene["robot"].data.root_link_pos_w.clone()
        initial_heading = mdp.walking_heading(env).clone()
        cumulative_yaw = torch.zeros_like(initial_heading)
        maximum_yaw = torch.zeros_like(initial_heading)
        cross_track = torch.zeros_like(initial_heading)
        norm_xy = commands[:, :2].norm(dim=-1).clamp_min(1e-9)
        left_x, left_y = -commands[:, 1] / norm_xy, commands[:, 0] / norm_xy
        c, s = initial_heading.cos(), initial_heading.sin()
        world_left = torch.stack((c * left_x - s * left_y, s * left_x + c * left_y), dim=-1)
        paths = []
        path_times = []
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        duration = torch.full((env.num_envs,), args.seconds, device=env.device)
        motion = torch.zeros(env.num_envs, 3, device=env.device)
        velocity_sum = torch.zeros_like(motion)
        error = torch.zeros_like(motion)
        count = torch.zeros(env.num_envs, device=env.device)
        steps = torch.zeros(env.num_envs, 5, device=env.device)
        cycle_sensor = env.scene["finger_contact"]
        pad = env.scene["pad_contact"] if any(s.name == "pad_contact" for s in cfg.scene.sensors) else None
        invalid_support_time = torch.zeros(env.num_envs, 5, device=env.device)
        max_unloaded = torch.zeros_like(invalid_support_time)
        physics_steps = torch.zeros_like(steps) if hasattr(cycle_sensor, "cycles") else None
        clipped_action_fraction_sum = torch.zeros_like(count)
        delta2 = torch.zeros_like(count)
        palm = torch.zeros_like(count)
        contact_time = torch.zeros(env.num_envs, 5, device=env.device)
        minimum_alignment = torch.ones_like(count)
        maximum_displacement = torch.zeros_like(count)
        posture_sum = torch.zeros(env.num_envs, 3, device=env.device)
        posture_min = torch.full_like(posture_sum, float("inf"))
        posture_max = torch.full_like(posture_sum, float("-inf"))
        force_sum = torch.zeros(env.num_envs, 5, device=env.device)
        native_forward = torch.zeros(env.num_envs, 3, device=env.device)
        native_forward[:, 2] = -1
        gait_positions, gait_touchdowns, gait_loaded, gait_speed, gait_times = (
            [],
            [],
            [],
            [],
            [],
        )
        if args.gait_trace:
            from thing_learns_to_walk.diagnostics.diagnostics import ControlTrace

            speed_xy = commands[:, :2].norm(dim=-1)
            command_angle = torch.atan2(commands[:, 1], commands[:, 0])
            world_positions, command_bearings = [], []
            tip_heights, distal_airborne = [], []
            control_trace = ControlTrace(env, duration_s=args.seconds, command_groups=len(command_values))
            site_ids, _ = env.scene["robot"].find_sites("right_finger[1-5]_tip")
            reference = cfg.events["reset"].params.get("reference", {})
            offset = torch.tensor(reference.get("frame_offset", (0.5, 0.5, 0.5, -0.5)), device=env.device).expand(
                env.num_envs, -1
            )
        with torch.inference_mode():
            for step in range(round(args.seconds / env.step_dt)):
                old_qualified = pad.qualified.clone() if pad is not None else None
                old_cycles = cycle_sensor.cycles.count.clone() if physics_steps is not None else None
                old_pos = env.scene["robot"].data.root_link_pos_w.clone()
                old_yaw = mdp.walking_heading(env)
                old_target = env.action_manager.get_term("joint_pos").target.clone()
                policy_commands = term.command.clone()
                action = policy(obs)
                clipped = (action.abs() > wrapper.clip_actions).float().mean(-1)
                obs, _, done, _ = wrapper.step(action)
                policy.reset(done)
                duration[active & done.bool()] = (step + 1) * env.step_dt
                active &= ~done.bool()
                if balance is not None:
                    balance.update(env, active, commands)
                dyaw = mdp.walking_heading(env) - old_yaw
                yaw_step = torch.atan2(dyaw.sin(), dyaw.cos())
                cumulative_yaw[active] += yaw_step[active]
                maximum_yaw = torch.maximum(maximum_yaw, cumulative_yaw.abs())
                travel_xy = env.scene["robot"].data.root_link_pos_w[:, :2] - initial_position[:, :2]
                lateral_error = (travel_xy * world_left).sum(-1).abs()
                cross_track[active] = torch.maximum(cross_track[active], lateral_error[active])
                if args.gait_trace:
                    control_trace.record((step + 1) * env.step_dt, active, old_target, commands, policy_commands)
                if step >= round(1 / env.step_dt):
                    clipped_action_fraction_sum[active] += clipped[active]
                    velocity = mdp.walking_velocity(env)
                    velocity_sum[active] += velocity[active]
                    error[active] += (velocity - commands)[active].abs()
                    difference = env.scene["robot"].data.root_link_pos_w - old_pos
                    c, s = old_yaw.cos(), old_yaw.sin()
                    delta = torch.stack(
                        (
                            c * difference[:, 0] + s * difference[:, 1],
                            -s * difference[:, 0] + c * difference[:, 1],
                            yaw_step,
                        ),
                        dim=-1,
                    )
                    motion[active] += delta[active]
                    contact = env.scene["finger_contact"]
                    touchdown = contact.compute_first_contact(env.step_dt) & (contact.data.last_air_time >= 0.06)
                    if pad is not None:
                        touchdown = pad.qualified & ~old_qualified
                        invalid_support_time[active] += (pad.invalid_force[active] >= pad.cfg.force_on_n).float()
                        max_unloaded[active] = torch.maximum(max_unloaded[active], pad.unloaded_time[active])
                    steps[active] += touchdown[active].float()
                    if physics_steps is not None:
                        physics_steps[active] += (cycle_sensor.cycles.count - old_cycles)[active].clamp_min(0)
                    target = env.action_manager.get_term("joint_pos").target
                    delta2[active] += (target - old_target)[active].square().mean(dim=-1)
                    palm[active] += mdp.palm_contact(env)[active]
                    contact_time[active] += (
                        pad.qualified[active].float() if pad is not None else (contact.data.found[active] > 0).float()
                    )
                    minimum_alignment[active] = torch.minimum(
                        minimum_alignment[active], mdp.palm_alignment(env)[active]
                    )
                    root_displacement = (env.scene["robot"].data.root_link_pos_w[:, :2] - initial_position[:, :2]).norm(
                        dim=-1
                    )
                    maximum_displacement[active] = torch.maximum(
                        maximum_displacement[active], root_displacement[active]
                    )
                    count[active] += 1
                    robot = env.scene["robot"].data
                    forward = quat_apply(robot.root_link_quat_w, native_forward)
                    pitch = torch.rad2deg(torch.atan2(-forward[:, 2], forward[:, :2].norm(dim=-1)))
                    posture = torch.stack(
                        (
                            mdp.height(env),
                            robot.root_com_pos_w[:, 2] - env.scene.env_origins[:, 2],
                            pitch,
                        ),
                        dim=-1,
                    )
                    posture_sum[active] += posture[active]
                    posture_min[active] = torch.minimum(posture_min[active], posture[active])
                    posture_max[active] = torch.maximum(posture_max[active], posture[active])
                    force_sum[active] += contact.data.force[active].norm(dim=-1)
                    if args.gait_trace:
                        frame = quat_mul(robot.root_link_quat_w, offset)
                        relative = robot.site_pos_w[:, site_ids] - robot.root_link_pos_w[:, None]
                        position = quat_apply_inverse(frame[:, None].expand(-1, 5, -1), relative)
                        position[~active] = float("nan")
                        xy = torch.cat((robot.root_link_pos_w[:, None, :2], robot.site_pos_w[:, site_ids, :2]), dim=1)
                        xy[~active] = float("nan")
                        world_positions.append(xy)
                        tip_heights.append(robot.site_pos_w[:, site_ids, 2].clone())
                        distal_airborne.append((contact.data.found == 0) & active[:, None])
                        command_bearings.append(mdp.walking_heading(env) + command_angle)
                        gait_positions.append(position)
                        gait_touchdowns.append(touchdown & active[:, None])
                        loaded = pad.qualified if pad is not None else contact.data.force.norm(dim=-1) >= 0.15
                        gait_loaded.append(loaded & active[:, None])
                        gait_speed.append(robot.site_lin_vel_w[:, site_ids, :2].norm(dim=-1))
                        gait_times.append((step + 1) * env.step_dt)
                if step % 250 == 0:
                    assert all(torch.isfinite(value).all() for value in obs.values())
                if step % 5 == 0:
                    delta = env.scene["robot"].data.root_link_pos_w - initial_position
                    c, s = initial_heading.cos(), initial_heading.sin()
                    yaw = mdp.walking_heading(env) - initial_heading
                    pose = torch.stack(
                        (
                            c * delta[:, 0] + s * delta[:, 1],
                            -s * delta[:, 0] + c * delta[:, 1],
                            torch.atan2(yaw.sin(), yaw.cos()),
                        ),
                        dim=-1,
                    )
                    pose[~active] = float("nan")
                    paths.append(pose)
                    path_times.append((step + 1) * env.step_dt)
                if not active.any():
                    break
        import numpy as np

        gait_summary = {}
        if args.gait_trace:
            from thing_learns_to_walk.diagnostics.gait_metrics import summarize_gait, sustained_translation, swing_steps

            def trace_array(values, shape, dtype=np.float32):
                return torch.stack(values).cpu().numpy() if values else np.empty(shape, dtype=dtype)

            gait_arrays = {
                "times": np.array(gait_times),
                "positions": trace_array(gait_positions, (0, env.num_envs, 5, 3)),
                "touchdowns": trace_array(gait_touchdowns, (0, env.num_envs, 5), bool),
                "loaded": trace_array(gait_loaded, (0, env.num_envs, 5), bool),
                "world_speed_xy": trace_array(gait_speed, (0, env.num_envs, 5)),
            }
            gait_summary = summarize_gait(**gait_arrays, reference=reference["footprint"])
            coordinates = trace_array(world_positions, (0, env.num_envs, 6, 2))
            bearings = trace_array(command_bearings, (0, env.num_envs))
            gait_arrays["palm_and_tip_world_xy_m"] = coordinates
            gait_arrays["command_world_bearing_rad"] = bearings
            heights = trace_array(tip_heights, (0, env.num_envs, 5))
            airborne = trace_array(distal_airborne, (0, env.num_envs, 5), bool)
            gait_arrays.update(tip_world_z_m=heights, distal_airborne=airborne)
            gait_summary.update(
                swing_steps(gait_arrays["times"], coordinates[:, :, 1:], heights, airborne, gait_arrays["loaded"])
            )
            gait_summary["sustained_translation_by_env"] = [
                sustained_translation(
                    gait_arrays["times"],
                    coordinates[:, world],
                    bearings[:, world],
                    gait_arrays["touchdowns"][:, world],
                    speed,
                    args.seconds,
                    survived,
                )
                for world, (speed, survived) in enumerate(zip(speed_xy.tolist(), active.tolist(), strict=True))
            ]
            gait_summary["control_diagnostics_by_env"] = control_trace.save(args.output)
            args.output.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output / "gait_trace.npz", **gait_arrays)
        results = []
        for i, command in enumerate(command_values):
            ids = slice(i * n, (i + 1) * n)
            samples = count[ids].sum()
            distance = motion[ids]
            passed = active[ids].clone()
            if command[0] or command[1]:
                direction = torch.tensor(command[:2], device=env.device)
                direction /= direction.norm()
                forward = distance[:, :2] @ direction
                lateral = distance[:, 0] * direction[1] - distance[:, 1] * direction[0]
                passed &= (forward > 0.04) & (
                    lateral.abs() < torch.maximum(forward * 0.6, torch.full_like(forward, 0.03))
                )
                passed &= distance[:, 2].abs() < 0.5
            elif command[2]:
                passed &= distance[:, 2] * (1 if command[2] > 0 else -1) > 0.5
                # Rotation about an offset COM gives nonzero integral of body-frame
                # velocity even with no drift. Measure the actual world-space radius.
                passed &= maximum_displacement[ids] < 0.08
            else:
                passed &= (maximum_displacement[ids] < 0.02) & (distance[:, 2].abs() < 0.15)
            if balance is not None:
                # A rolling support can move without five distinct aerial steps.
                passed &= balance.tracking_passed(ids, command)
            elif any(command):
                passed &= (steps[ids] >= 5).sum(dim=-1) >= 2
            result = {
                **{key: value[ids] for key, value in gait_summary.items()},
                "command": command,
                "max_abs_heading_change_deg_by_env": torch.rad2deg(maximum_yaw[ids]).tolist(),
                "max_cross_track_m_by_env": cross_track[ids].tolist() if command[0] or command[1] else None,
                "requested_duration_s": args.seconds,
                "policy_hz": 1 / env.step_dt,
                "heading_hold": args.heading_hold,
                "control_diagnostics_note": "50 Hz finite differences; first episode; summary excludes initial 1 s; traces retain it"
                if args.gait_trace
                else None,
                "evaluation_scope": "first_episode_only",
                "velocity_frame": "stance-calibrated V",
                "displacement_frame": "world XY projected onto instantaneous V heading",
                "randomization_level": args.randomization_level,
                "stochastic_actions": False,
                "mean_velocity": (velocity_sum[ids].sum(0) / samples).tolist() if samples else None,
                "mean_displacement_velocity": (motion[ids].sum(0) / (samples * env.step_dt)).tolist()
                if samples
                else None,
                "mae_xy_yaw": (error[ids].sum(0) / samples).tolist() if samples else None,
                "motion_by_env_xy_yaw": distance.tolist(),
                "max_root_displacement_m_by_env": maximum_displacement[ids].tolist(),
                "rotation_drift_measure": "maximum_world_xy_displacement_from_start",
                "posture_columns": ["root_height_m", "palm_com_height_m", "pitch_deg"],
                "mean_posture_by_env": sampled_rows(posture_sum[ids] / count[ids, None].clamp_min(1), count[ids]),
                "min_posture_by_env": sampled_rows(posture_min[ids], count[ids]),
                "max_posture_by_env": sampled_rows(posture_max[ids], count[ids]),
                "mean_contact_force_norm_n_by_env": sampled_rows(
                    force_sum[ids] / count[ids, None].clamp_min(1), count[ids]
                ),
                "episode_duration_s": duration[ids].tolist(),
                "touchdowns_per_finger": steps[ids].tolist(),
                "physics_touchdowns_per_finger": physics_steps[ids].tolist() if physics_steps is not None else None,
                "physics_touchdown_definition": "200 Hz: prior load >=0.15 N, continuous air >=60 ms, then load >=0.15 N; preserves events between policy ticks"
                if physics_steps is not None
                else None,
                "contact_fraction_per_finger": (contact_time[ids] / count[ids, None].clamp_min(1)).tolist(),
                "five_finger_participation_fraction": (
                    ((steps[ids] >= 3) & (contact_time[ids] >= count[ids, None] * 0.05)).all(-1) & active[ids]
                )
                .float()
                .mean()
                .item(),
                "max_palm_tilt_deg_by_env": torch.rad2deg(minimum_alignment[ids].clamp(-1, 1).acos()).tolist(),
                "evaluated_samples": samples.item(),
                "survival_fraction": active[ids].float().mean().item(),
                "failures": (~active[ids]).sum().item(),
                "actor_clipped_fraction_by_env": sampled_rows(
                    clipped_action_fraction_sum[ids] / count[ids].clamp_min(1), count[ids]
                ),
                "command_gain_by_env": command_gain(command, distance, count[ids], env.step_dt),
                "target_change_rms_rad": (delta2[ids].sum() / samples).sqrt().item() if samples else None,
                "palm_contact_fraction": (palm[ids].sum() / samples).item() if samples else None,
                "motion_check_fraction": passed.float().mean().item(),
            }
            if pad is not None:
                result.update(
                    contact_definition=(
                        f"pad/tip region; normal load hysteresis {pad.cfg.force_on_n}/{pad.cfg.force_off_n} N; "
                        f"continuous load >={1000 * pad.cfg.minimum_contact_s:g} ms"
                    ),
                    invalid_distal_support_fraction_by_env=sampled_rows(
                        invalid_support_time[ids] / count[ids, None].clamp_min(1), count[ids]
                    ),
                    max_unloaded_s_per_finger_by_env=sampled_rows(max_unloaded[ids], count[ids]),
                )
            if balance is not None:
                result.update(balance.summary(ids))
            results.append(result)
            print(json.dumps(result), flush=True)
        np.savez_compressed(
            args.output / "trajectories.npz",
            poses=torch.stack(paths).cpu().numpy(),
            times=path_times,
            commands=commands.cpu().numpy(),
        )
        (args.output / "evaluation.json").write_text(json.dumps(results, indent=2))
        (args.output / "randomization-samples.json").write_text(json.dumps(initial_randomization, indent=2))
        write_evaluation_config(args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
