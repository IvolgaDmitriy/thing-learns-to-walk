# SPDX-License-Identifier: MIT
"""Motion fidelity measures, distinct from episode survival and PPO reward."""

import numpy as np
from scipy.spatial.transform import Rotation


def fit_motion(actual, target, valid, dt, minimum_std=0.02):
    """Fit gain and delay per signal. A positive delay means the robot is late.

    Signals have shape (time, world, dimension). Fit only valid paired samples;
    constant target channels have no meaningful motion gain or phase delay.
    """
    fits = []
    for channel in range(actual.shape[-1]):
        best = None
        for lag in range(-round(0.1 / dt), round(0.1 / dt) + 1):
            if lag > 0:
                x, y = target[:-lag, :, channel], actual[lag:, :, channel]
                mask = valid[:-lag] & valid[lag:]
            elif lag < 0:
                x, y = target[-lag:, :, channel], actual[:lag, :, channel]
                mask = valid[-lag:] & valid[:lag]
            else:
                x, y, mask = target[:, :, channel], actual[:, :, channel], valid
            if mask.sum() < 4:
                continue
            x, y = x[mask], y[mask]
            x, y = x - x.mean(), y - y.mean()
            variance = np.mean(x**2)
            if variance < minimum_std**2:
                continue
            covariance = np.mean(x * y)
            correlation = covariance / max(1e-12, np.sqrt(variance * np.mean(y**2)))
            if best is None or correlation > best["correlation"]:
                best = {
                    "gain": float(covariance / variance),
                    "delay_ms": float(lag * dt * 1000),
                    "correlation": float(correlation),
                }
        fits.append(best)
    return fits


def movement_quality(trace, dt, period_s):
    """Assess tracking, expression and unintended motion over first episodes.

    Quality excludes the first 0.3 s of reset settling; survival still includes
    it. Thresholds below are explicit engineering targets, not an aesthetic or
    hardware-performance grade. Finite differences are measured at policy rate.
    """
    active = trace["active"].astype(bool)
    valid = active.copy()
    valid[: round(0.3 / dt)] = False
    valid[0] = valid[-1] = False
    valid[1:-1] &= active[:-2] & active[2:]
    if valid.sum() < 4:
        return {"samples": int(valid.sum()), "checks": {}}
    actual = trace["joint_pos"].reshape(*active.shape, 5, 4)
    target = trace["reference_joint_pos"].reshape(*active.shape, 5, 4)
    gestures = actual[:, :, (1, 3)].reshape(*active.shape, 8)
    gesture_target = target[:, :, (1, 3)].reshape(*active.shape, 8)
    qpos = trace["qpos"]
    reference_pos = trace["reference_anchor_pos_w"]
    reference_quat = trace["reference_anchor_quat_w"]
    neutral = Rotation.from_quat(reference_quat[0, 0], scalar_first=True).inv()
    shape = (*active.shape, 3)
    angles = (
        (Rotation.from_quat(qpos[:, :, 3:7].reshape(-1, 4), scalar_first=True) * neutral).as_rotvec().reshape(shape)
    )
    reference_angles = (
        (Rotation.from_quat(reference_quat.reshape(-1, 4), scalar_first=True) * neutral).as_rotvec().reshape(shape)
    )

    def rms(values, mask=valid):
        return float(np.sqrt(np.mean(values[mask] ** 2))) if mask.any() else None

    actual_speed = np.gradient(gestures, dt, axis=0)
    desired_speed = np.gradient(gesture_target, dt, axis=0)
    bases = (0, 1, 4, 5)
    held = np.abs(desired_speed[:, :, bases]) < 0.05
    # Avoid scoring anticipatory motion at the edge of an authored hold.
    held &= np.roll(held, 2, axis=0) & np.roll(held, -2, axis=0)
    quiet_base_mask = held & valid[..., None]
    quiet_base_speed = (
        float(np.sqrt(np.mean(actual_speed[:, :, bases][quiet_base_mask] ** 2))) if quiet_base_mask.any() else None
    )
    desired_linear_speed = np.gradient(reference_pos, dt, axis=0)
    desired_angular_speed = np.gradient(reference_angles, dt, axis=0)
    quiet_body = (
        valid
        & (np.linalg.norm(desired_linear_speed, axis=-1) < 0.001)
        & (np.linalg.norm(desired_angular_speed, axis=-1) < 0.02)
    )
    quiet_body &= np.roll(quiet_body, 2, axis=0) & np.roll(quiet_body, -2, axis=0)
    actual_angular_speed = np.gradient(angles, dt, axis=0)
    quiet_body_speed = rms(np.linalg.norm(actual_angular_speed, axis=-1), quiet_body)
    gesture_fit = fit_motion(gestures, gesture_target, valid, dt)
    body_fit = fit_motion(angles, reference_angles, valid, dt)
    report = {
        "protocol": "dance_movement_quality_v1",
        "samples": int(valid.sum()),
        "settling_excluded_s": 0.3,
        "gesture_rmse_rad": rms(gestures - gesture_target),
        "tip_rmse_m": rms(trace["tip_rmse_m"]),
        "palm_orientation_rmse_rad": rms(trace["anchor_error_rad"]),
        "palm_position_rmse_m": rms(trace["anchor_error_m"]),
        "held_base_speed_rms_rad_s": quiet_base_speed,
        "held_palm_angular_speed_rms_rad_s": quiet_body_speed,
        "gesture_motion_fit": gesture_fit,
        "palm_rotation_fit": body_fit,
        "phrases": [],
        "cycles": [],
    }
    # These diagnose sensor-feasible tracking separately; global targets and
    # their thresholds remain in force, including unobserved position/yaw drift.
    local_metrics = ("local_tip_rmse_m", "palm_tilt_error_rad")
    for name in local_metrics:
        if name in trace:
            report[name] = rms(trace[name])
    if "raw_actions" in trace:
        actions = trace["raw_actions"][valid]
        report["action_clipped_fraction"] = float(np.mean(np.abs(actions) > 1))
        report["action_clipped_fraction_by_joint"] = np.mean(np.abs(actions) > 1, axis=0).tolist()
        report["action_near_bound_fraction_by_joint"] = np.mean(np.abs(actions) >= 0.95, axis=0).tolist()
    for phrase in range(8):
        mask = valid & (np.floor(trace["phase"] * 8).astype(int) == phrase)
        report["phrases"].append(
            {
                "phrase": phrase,
                "samples": int(mask.sum()),
                "gesture_rmse_rad": rms(gestures - gesture_target, mask),
                "tip_rmse_m": rms(trace["tip_rmse_m"], mask),
                "palm_orientation_rmse_rad": rms(trace["anchor_error_rad"], mask),
            }
        )
        for name in local_metrics:
            if name in trace:
                report["phrases"][-1][name] = rms(trace[name], mask)
    for start in range(0, len(active), round(period_s / dt)):
        mask = valid.copy()
        mask[:start] = False
        mask[start + round(period_s / dt) :] = False
        report["cycles"].append(
            {
                "elapsed_start_s": start * dt,
                "gesture_rmse_rad": rms(gestures - gesture_target, mask),
                "tip_rmse_m": rms(trace["tip_rmse_m"], mask),
                "tip_rmse_m_by_env": [
                    float(np.sqrt(np.mean(trace["tip_rmse_m"][mask[:, world], world] ** 2)))
                    if mask[:, world].any()
                    else None
                    for world in range(active.shape[1])
                ],
            }
        )
        for name in local_metrics:
            if name in trace:
                report["cycles"][-1][name] = rms(trace[name], mask)
    fits = [fit for fit in gesture_fit + body_fit if fit is not None]
    report["thresholds"] = {
        "gesture_rmse_rad": 0.015,
        "tip_rmse_m": 0.0015,
        "palm_orientation_rmse_rad": 0.02,
        "held_base_speed_rms_rad_s": 0.1,
        "held_palm_angular_speed_rms_rad_s": 0.06,
        "motion_gain_range": [0.9, 1.1],
        "absolute_delay_ms": 40,
    }
    report["checks"] = {
        key: report[key] is not None and report[key] <= limit
        for key, limit in report["thresholds"].items()
        if key not in ("motion_gain_range", "absolute_delay_ms")
    }
    report["checks"]["motion_gain"] = bool(fits) and all(0.9 <= fit["gain"] <= 1.1 for fit in fits)
    report["checks"]["delay"] = bool(fits) and all(abs(fit["delay_ms"]) <= 40 for fit in fits)
    cycle_steps = round(period_s / dt)
    if len(active) >= 3 * cycle_steps and len(active) % cycle_steps == 0:
        by_env = []
        for world in range(active.shape[1]):
            errors = [cycle["tip_rmse_m_by_env"][world] for cycle in report["cycles"]]
            by_env.append(max(errors) - errors[0] if all(value is not None for value in errors) else None)
        growth = max(by_env) if all(value is not None for value in by_env) else None
        report["cycle_tip_error_increase_by_env_m"] = by_env
        report["max_cycle_tip_error_increase_m"] = growth
        report["thresholds"]["max_cycle_tip_error_increase_m"] = 0.0005
        report["checks"]["cycle_drift"] = growth is not None and growth <= 0.0005
    return report
