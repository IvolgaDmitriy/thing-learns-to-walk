"""Check delay direction, inactive samples, and authored-hold regularization."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from thing_learns_to_walk.tasks.dance import mdp
from thing_learns_to_walk.tasks.dance.quality import fit_motion, movement_quality


def test_motion_fit_separates_gain_offset_and_positive_tracking_delay():
    time = np.arange(400) / 50
    target = (np.sin(2 * np.pi * 0.73 * time) + 0.2 * np.sin(2 * np.pi * 1.71 * time))[:, None, None]
    actual = 0.8 * np.roll(target, 3, axis=0) + 0.4
    valid = np.ones((400, 1), dtype=bool)
    valid[:10] = valid[-10:] = False
    fit = fit_motion(actual, target, valid, 0.02)[0]
    assert fit["delay_ms"] == pytest.approx(60)
    assert fit["gain"] == pytest.approx(0.8)
    assert fit["correlation"] == pytest.approx(1)


def test_movement_quality_ignores_motion_after_first_episode_failure():
    count = 400
    joints = np.zeros((count, 1, 20))
    joints[:, 0, 6] = 0.2 * np.sin(np.arange(count) * 2 * np.pi / 50)
    actual = joints.copy()
    actual[200:] = 100
    active = np.arange(count)[:, None] < 200
    root = np.tile([0, 0, 0.085, 0.5, -0.5, -0.5, 0.5], (count, 1, 1))
    trace = {
        "active": active,
        "joint_pos": actual,
        "reference_joint_pos": joints,
        "qpos": np.concatenate((root, actual), axis=-1),
        "reference_anchor_pos_w": root[:, :, :3],
        "reference_anchor_quat_w": root[:, :, 3:7],
        "tip_rmse_m": np.where(active, 0.0, 100),
        "anchor_error_m": np.where(active, 0.0, 100),
        "anchor_error_rad": np.where(active, 0.0, 100),
        "phase": np.arange(count)[:, None] / 1200,
    }
    report = movement_quality(trace, 0.02, 24)
    assert report["gesture_rmse_rad"] == 0
    assert report["tip_rmse_m"] == 0
    assert report["held_base_speed_rms_rad_s"] == 0
    assert all(report["checks"].values())


def test_quiet_base_cost_excludes_an_upcoming_lift(monkeypatch):
    velocity = torch.zeros(2, 20)
    velocity[:, (4, 5, 12, 13)] = 0.2
    reference = torch.zeros(20, 20)
    command = SimpleNamespace(
        robot_joint_vel=velocity,
        motion=SimpleNamespace(joint_vel=reference, time_step_total=20),
        time_steps=torch.tensor([5, 5]),
    )
    monkeypatch.setattr(mdp, "motion", lambda env: command)
    env = SimpleNamespace(num_envs=2, device="cpu")
    torch.testing.assert_close(mdp.quiet_gesture_bases(env), torch.ones(2))
    reference[7, (4, 5, 12, 13)] = 1
    torch.testing.assert_close(mdp.quiet_gesture_bases(env), torch.zeros(2))


def test_long_quality_detects_drift_even_when_average_tip_error_passes():
    count = 6000
    joints = np.zeros((count, 1, 20))
    joints[:, 0, 6] = 0.2 * np.sin(np.arange(count) * 2 * np.pi / 50)
    reference_root = np.tile([0, 0, 0.085, 0.5, -0.5, -0.5, 0.5], (count, 1, 1))
    qpos = np.concatenate((reference_root, joints), axis=-1)
    drift = np.linspace(0.001, 0.0018, count)[:, None]
    qpos[:, :, 0] += drift
    trace = {
        "active": np.ones((count, 1), dtype=bool),
        "joint_pos": joints,
        "reference_joint_pos": joints,
        "qpos": qpos,
        "reference_anchor_pos_w": reference_root[:, :, :3],
        "reference_anchor_quat_w": reference_root[:, :, 3:7],
        "tip_rmse_m": drift,
        "local_tip_rmse_m": np.full((count, 1), 0.0002),
        "palm_tilt_error_rad": np.full((count, 1), 0.01),
        "anchor_error_m": drift,
        "anchor_error_rad": np.zeros((count, 1)),
        "phase": (np.arange(count)[:, None] % 1200) / 1200,
    }
    report = movement_quality(trace, 0.02, 24)
    assert report["checks"]["tip_rmse_m"]
    assert not report["checks"]["cycle_drift"]
    assert report["local_tip_rmse_m"] == pytest.approx(0.0002)
    assert report["palm_tilt_error_rad"] == pytest.approx(0.01)
    assert report["cycles"][-1]["local_tip_rmse_m"] == pytest.approx(0.0002)
