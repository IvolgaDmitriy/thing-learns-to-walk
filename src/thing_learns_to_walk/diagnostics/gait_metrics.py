# SPDX-License-Identifier: MIT
"""First-episode finger-motion diagnostics, separate from the training rewards."""

import numpy as np


def summarize_gait(times, positions, touchdowns, loaded, world_speed_xy, reference=None):
    """Positions are stance-frame relative positions; invalid episodes contain NaN.

    Loaded tip-site speed is a slip proxy and includes rolling of the distal link.
    It is not the tangential velocity of the actual mesh contact point.
    """
    times = np.asarray(times)
    excursions, interval_mean, interval_cv, speeds, counts = [], [], [], [], []
    offsets, spans = [], []
    for env in range(positions.shape[1]):
        valid = np.isfinite(positions[:, env]).all(axis=(1, 2))
        counts.append(int(valid.sum()))
        if not valid.any():
            offsets.append(None)
            spans.append(None)
            excursions.append(None)
            interval_mean.append([None] * 5)
            interval_cv.append([None] * 5)
            speeds.append([None] * 5)
            continue
        if reference is not None:
            xy = positions[valid, env, :, :2]
            delta = xy - np.asarray(reference)[None, :, :2]
            offsets.append(np.median(np.linalg.norm(delta, axis=-1), axis=0).tolist())
            spans.append(np.median(np.ptp(xy, axis=1), axis=0).tolist())
        bounds = np.quantile(positions[valid, env], [0.05, 0.95], axis=0)
        excursions.append((bounds[1] - bounds[0]).tolist())
        means, cvs, loaded_speeds = [], [], []
        for finger in range(5):
            events = times[valid & touchdowns[:, env, finger]]
            intervals = np.diff(events)
            means.append(float(intervals.mean()) if len(intervals) else None)
            cvs.append(float(intervals.std() / intervals.mean()) if len(intervals) >= 2 else None)
            mask = valid & loaded[:, env, finger]
            loaded_speeds.append(float(world_speed_xy[mask, env, finger].mean()) if mask.any() else None)
        interval_mean.append(means)
        interval_cv.append(cvs)
        speeds.append(loaded_speeds)
    result = {
        "tip_excursion_p90_xyz_m_by_env": excursions,
        "step_interval_mean_s_by_env": interval_mean,
        "step_interval_cv_by_env": interval_cv,
        "mean_loaded_tip_site_speed_xy_m_s_by_env": speeds,
        "gait_samples_by_env": counts,
    }
    if reference is not None:
        result.update(median_tip_offset_xy_m_by_env=offsets, median_stance_span_xy_m_by_env=spans)
    return result


def sustained_translation(times, coordinates, bearings, touchdowns, speed, duration, survived):
    """Test repeated advance of the palm and replanted tips in successive windows of world displacement."""
    window = 5.0
    windows = int((duration - 1.0) // window)
    if speed <= 0 or windows < 2:
        return None
    gains, replanted = [], []
    for start in duration - window * np.arange(windows, 0, -1):
        indices = np.flatnonzero((times >= start - 1e-8) & (times <= start + window + 1e-8))
        if len(indices) < 2 or times[indices[-1]] < start + window - 0.03:
            break
        angle = bearings[indices[0]]
        positions = coordinates[indices] @ np.array([np.cos(angle), np.sin(angle)])
        if not np.isfinite(positions).all():
            break
        requested = speed * (times[indices[-1]] - times[indices[0]])
        gains.append(float((positions[-1, 0] - positions[0, 0]) / requested))
        advances = []
        for finger, mask in enumerate(touchdowns[indices].T):
            landings = positions[mask, finger + 1]
            advances.append(float(landings[-1] - landings[0]) if len(landings) >= 2 else None)
        replanted.append(advances)
    return {
        "projection_frame": "command bearing at each window start, fixed in world XY within the window",
        "window_start_s": duration - windows * window,
        "window_duration_s": window,
        "palm_gain": gains,
        "replant_advance_m_by_finger": replanted,
        "passed": bool(
            survived
            and len(gains) == windows
            and min(gains) >= 0.3
            and all(sum(x is not None and x >= 0.2 * speed * window for x in advances) >= 2 for advances in replanted)
        ),
    }


def swing_steps(times, world_xy, world_z, airborne, loaded):
    """Count loaded-to-loaded distal flights with measurable lift and horizontal travel."""
    counts, flights = [], []
    dt = float(np.median(np.diff(times))) if len(times) >= 2 else 0.02
    qualify_ticks = max(1, round(0.12 / dt))
    for env in range(world_z.shape[1]):
        steps = np.zeros(5, dtype=int)
        complete = np.zeros_like(steps)
        for finger in range(5):
            air = airborne[:, env, finger]
            edges = np.diff(np.r_[False, air, False].astype(int))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                if start == 0 or end == len(air) or (end - start) * dt < 0.06 - 1e-8:
                    continue
                if not loaded[max(0, start - qualify_ticks) : start, env, finger].any():
                    continue
                if not loaded[end : end + qualify_ticks, env, finger].any():
                    continue
                z = world_z[:, env, finger]
                lift = np.max(z[start:end]) - max(z[start - 1], z[end])
                advance = np.linalg.norm(world_xy[end, env, finger] - world_xy[start - 1, env, finger])
                complete[finger] += 1
                steps[finger] += lift >= 0.003 and advance >= 0.005
        counts.append(steps.tolist())
        flights.append(complete.tolist())
    return {"loaded_flights_per_finger_by_env": flights, "clear_swing_steps_per_finger_by_env": counts}
