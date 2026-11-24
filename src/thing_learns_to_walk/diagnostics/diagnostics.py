# SPDX-License-Identifier: MIT
"""Control and motion traces at policy rate, without changing simulation inputs."""

import numpy as np
import torch

from thing_learns_to_walk.tasks.baseline import mdp


def derivative(values, times):
    """Backward differences; NaN masks prevent differentiation across episode ends."""
    result = np.full_like(values, np.nan, dtype=np.float64)
    if len(times) > 1:
        dt = np.diff(times).reshape((-1,) + (1,) * (values.ndim - 1))
        result[1:] = np.diff(values, axis=0) / dt
    return result


def control_summary(data, after_s=1.0):
    """Steady-window statistics; full traces retain initial transients for plotting."""
    t = data["times"]
    end_time = float(data.get("requested_duration_s", t[-1]))
    acceleration = derivative(data["joint_vel"], t)
    jerk = derivative(acceleration, t)
    body_acceleration = derivative(data["base_velocity_world"], t)
    body_jerk = derivative(body_acceleration, t)
    cap = np.maximum(np.abs(data["actuator_force_limits"]).max(axis=-1), 1e-9)
    effort = np.abs(data["actuator_force"]) / cap
    results = []
    for env in range(data["joint_pos"].shape[1]):
        valid = (t >= after_s) & np.isfinite(data["joint_pos"][:, env]).all(axis=-1)
        if not valid.any():
            results.append(None)
            continue

        def rms(values, valid=valid, env=env):
            return np.sqrt(np.nanmean(values[valid, env] ** 2, axis=0)).tolist()

        def quantile(values, p=0.99, valid=valid, env=env):
            return np.nanquantile(np.abs(values[valid, env]), p, axis=0).tolist()

        target = data["target"][valid, env]
        lower, upper = data["joint_limits"].T
        at_limit = (target <= lower + 1e-6) | (target >= upper - 1e-6)

        velocity_error = data["base_velocity"] - data["commands"]
        tail_start = max(after_s, end_time - 10)
        tail_valid = valid & (t > end_time - 10)
        tail_duration = float(tail_valid.sum() * np.median(np.diff(t)))
        utilisation = effort[valid, env]
        limited = data["actuator_force_limited"].astype(bool)
        results.append(
            {
                "window_start_s": after_s,
                "sample_count": int(valid.sum()),
                "tail_window_start_s": tail_start,
                "tail_valid_duration_s": tail_duration,
                "tail_mean_velocity_xy_yaw": np.mean(data["base_velocity"][tail_valid, env], axis=0).tolist()
                if tail_valid.any()
                else None,
                "velocity_rmse_xy_yaw": rms(velocity_error),
                "velocity_abs_error_p99_xy_yaw": quantile(velocity_error),
                "policy_target_at_limit_fraction": at_limit.mean(axis=0).tolist(),
                "motor_tracking_rmse_rad": rms(data["motor_target"] - data["joint_pos"]),
                "motor_tracking_abs_error_max_rad": quantile(data["motor_target"] - data["joint_pos"], 1),
                "policy_target_tracking_rmse_rad": rms(data["target"] - data["joint_pos"]),
                "policy_target_step_abs_p99_rad": quantile(data["target_delta"]),
                "policy_target_step_abs_max_rad": quantile(data["target_delta"], 1),
                "joint_speed_abs_p99_rad_s": quantile(data["joint_vel"]),
                "joint_speed_rms_rad_s": rms(data["joint_vel"]),
                "joint_acceleration_abs_p99_rad_s2": quantile(acceleration),
                "joint_jerk_abs_p99_rad_s3": quantile(jerk),
                "joint_jerk_abs_max_rad_s3": quantile(jerk, 1),
                "joint_torque_abs_p99_nm": quantile(data["joint_torque"]),
                "joint_torque_abs_max_nm": quantile(data["joint_torque"], 1),
                "actuator_effort_fraction_max": [
                    float(v) if use else None for v, use in zip(utilisation.max(axis=0), limited, strict=True)
                ],
                "actuator_near_limit_fraction": [
                    float(v) if use else None
                    for v, use in zip((utilisation >= 0.95).mean(axis=0), limited, strict=True)
                ],
                "base_acceleration_norm_p99_m_s2": float(
                    np.nanquantile(np.linalg.norm(body_acceleration[valid, env], axis=-1), 0.99)
                ),
                "base_jerk_norm_p99_m_s3": float(np.nanquantile(np.linalg.norm(body_jerk[valid, env], axis=-1), 0.99)),
            }
        )
    return results


class ControlTrace:
    def __init__(self, env, duration_s=None, command_groups=1):
        self.env = env
        self.times = []
        self.records = {
            key: []
            for key in (
                "joint_pos",
                "joint_vel",
                "target",
                "target_delta",
                "motor_target",
                "joint_torque",
                "actuator_force",
                "base_velocity",
                "base_velocity_world",
                "commands",
                "policy_commands",
            )
        }
        robot = env.scene["robot"]
        ids = robot.data.indexing.ctrl_ids.cpu().numpy()
        model = env.sim.mj_model
        self.metadata = {
            "joint_names": np.array(robot.joint_names),
            "actuator_force_limits": model.actuator_forcerange[ids].copy(),
            "actuator_force_limited": model.actuator_forcelimited[ids].copy(),
            "actuator_gear": model.actuator_gear[ids, 0].copy(),
            "joint_limits": robot.data.joint_pos_limits[0].cpu().numpy().copy(),
            "sample_dt_s": np.array(env.step_dt),
            "command_groups": np.array(command_groups),
        }
        if duration_s is not None:
            self.metadata["requested_duration_s"] = np.array(duration_s)

    def record(self, time_s, active, old_target, commands, policy_commands=None):
        robot = self.env.scene["robot"].data
        target = self.env.action_manager.get_term("joint_pos").target
        values = {
            "joint_pos": robot.joint_pos,
            "joint_vel": robot.joint_vel,
            "target": target,
            "target_delta": target - old_target,
            # Actual ctrl after the transport delay and actuator low-pass filter.
            "motor_target": robot.data.ctrl[:, robot.indexing.ctrl_ids],
            "joint_torque": robot.qfrc_actuator,
            "actuator_force": robot.actuator_force,
            "base_velocity": mdp.walking_velocity(self.env),
            "base_velocity_world": robot.root_link_lin_vel_w,
            "commands": commands,
            "policy_commands": commands if policy_commands is None else policy_commands,
        }
        self.times.append(time_s)
        for key, value in values.items():
            sample = value.clone()
            sample[~active] = float("nan")
            self.records[key].append(sample)

    def save(self, output):
        arrays = {key: torch.stack(value).cpu().numpy() for key, value in self.records.items()}
        arrays.update(self.metadata, times=np.array(self.times))
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "control_trace.npz", **arrays)
        return control_summary(arrays)
