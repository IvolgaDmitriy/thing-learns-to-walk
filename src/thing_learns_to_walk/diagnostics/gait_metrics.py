# SPDX-License-Identifier: MIT
"""First-episode finger-motion diagnostics, separate from the training rewards."""

import numpy as np


def summarize_gait(times, positions, touchdowns, loaded, world_speed_xy):
    """Positions are stance-frame relative positions; invalid episodes contain NaN.

    Loaded tip-site speed is a slip proxy and includes rolling of the distal link.
    It is not the tangential velocity of the actual mesh contact point.
    """
    times = np.asarray(times)
    excursions, interval_mean, interval_cv, speeds, counts = [], [], [], [], []
    for env in range(positions.shape[1]):
        valid = np.isfinite(positions[:, env]).all(axis=(1, 2))
        counts.append(int(valid.sum()))
        if not valid.any():
            excursions.append(None)
            interval_mean.append([None] * 5)
            interval_cv.append([None] * 5)
            speeds.append([None] * 5)
            continue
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
    return {
        "tip_excursion_p90_xyz_m_by_env": excursions,
        "step_interval_mean_s_by_env": interval_mean,
        "step_interval_cv_by_env": interval_cv,
        "mean_loaded_tip_site_speed_xy_m_s_by_env": speeds,
        "gait_samples_by_env": counts,
    }
