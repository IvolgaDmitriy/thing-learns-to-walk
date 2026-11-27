"""Gravity EKF physics, causal replay, tuning separation and read-only viewing."""

import copy
import json
import math
import sys
import threading
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml
from test_imu_calibration import rotation, write_bag

from thing_deploy.imu_calibration import AXES, G, Recording, model_rotation, protocol_template, windows
from thing_deploy.imu_ekf import CalibratedEkf, EkfConfig, GravityEkf, replay, rotation_and_jacobian, skew
from thing_deploy.imu_ekf_tune import fit_ekf_transforms, segment_metrics, tune, tuning_score
from thing_deploy.imu_view import bag_messages, estimate_messages, sdk_messages


def config(**kwargs):
    return EkfConfig((np.eye(3) * 0.001**2).tolist(), (np.eye(3) * 0.01**2).tolist(), **kwargs)


def identity_bundle():
    return {
        "schema_version": 1,
        "hand": "left",
        "frame": "native_left_palm",
        "sensor_frame_id": "imu",
        "sample_rate_hz": 100.0,
        "calibration": {
            "accel_matrix": np.eye(3).tolist(),
            "accel_bias_raw": [0, 0, 0],
            "gyro_rotation": np.eye(3).tolist(),
            "gyro_bias_raw": [0, 0, 0],
        },
        "ekf": asdict(config()),
    }


def test_rotation_bias_jacobian_against_finite_differences():
    gravity = np.array([0.3, -0.4, -math.sqrt(0.75)])
    rate, dt = np.array([0.6, -0.3, 0.8]), 0.02
    rotate, jacobian = rotation_and_jacobian(-rate * dt)
    derivative = -rotate @ skew(gravity) @ jacobian * dt
    epsilon = 1e-6
    numeric = np.column_stack(
        [
            (
                rotation_and_jacobian(-(rate - axis * epsilon) * dt)[0] @ gravity
                - rotation_and_jacobian(-(rate + axis * epsilon) * dt)[0] @ gravity
            )
            / (2 * epsilon)
            for axis in np.eye(3)
        ]
    )
    np.testing.assert_allclose(derivative, numeric, atol=1e-9)


def test_stationary_initialization_and_horizontal_acceleration_rejection():
    estimator = GravityEkf(config())
    for i in range(301):
        a = [1 if 150 < i < 250 else 0, 0, G]
        result = estimator.update(i * 0.01, a, [0, 0, 0])
        if 150 < i < 250:
            assert not estimator.accepted
    np.testing.assert_allclose(result, [0, 0, -1], atol=1e-12)
    assert estimator.accepted
    assert np.linalg.eigvalsh(estimator.P).min() >= -1e-14


def test_rotation_under_acceleration_and_covariance_remain_valid():
    estimator = GravityEkf(config())
    for i in range(201):
        estimator.update(i * 0.01, [0, 0, G], [0, 0, 0])
    for i in range(1, 201):
        phase = i * math.pi / 200
        true_gravity = rotation("x", -phase) @ np.array([0, 0, -1])
        estimator.update(2 + i * 0.01, -G * true_gravity + [4, 0, 0], [math.pi / 2, 0, 0])
        np.testing.assert_allclose(estimator.gravity, true_gravity, atol=1e-9)
        assert np.linalg.eigvalsh(estimator.P).min() >= -1e-14


def test_bias_initialization_and_temporal_validation():
    estimator = GravityEkf(config())
    assert estimator.update(0, [0, 0, G], [0.01, -0.01, 0.02]) is None
    for i in range(1, 151):
        estimator.update(i * 0.01, [0, 0, G], [0.01, -0.01, 0.02])
    np.testing.assert_allclose(estimator.bias, [0.01, -0.01, 0.02], atol=1e-12)
    np.testing.assert_allclose(estimator.gravity, [0, 0, -1], atol=1e-12)
    with pytest.raises(ValueError, match="Discontinuous"):
        estimator.update(1.5, [0, 0, G], [0, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        GravityEkf(config()).update(0, [np.nan, 0, 0], [0, 0, 0])
    moving = GravityEkf(config())
    for i in range(200):
        assert moving.update(i * 0.01, [0, 0, G], [1, 0, 0]) is None


def test_invalid_config_and_left_reflection_not_used_as_mount():
    with pytest.raises(ValueError, match="positive definite"):
        EkfConfig(np.zeros((3, 3)).tolist(), np.eye(3).tolist())
    bundle = identity_bundle()
    bundle["calibration"]["gyro_rotation"] = np.diag([-1, 1, 1]).tolist()
    with pytest.raises(ValueError, match="proper rotation"):
        CalibratedEkf(bundle)


def test_replay_and_live_estimator_are_causal_and_identical():
    time = np.arange(401) * 0.01
    recording = Recording(
        time,
        np.tile([0, 0, G], (len(time), 1)),
        np.zeros((len(time), 3)),
        {
            "clock": "header",
            "frame_id": "imu",
            "nonincreasing_timestamps": 0,
            "max_gap_s": 0.01,
            "median_rate_hz": 100.0,
        },
    )
    bundle = identity_bundle()
    values = replay(recording, bundle)
    streamed = list(estimate_messages(bag_messages(recording), bundle, threading.Event()))
    valid = np.isfinite(values[:, 1])
    np.testing.assert_allclose([row["gravity"] for row in streamed], values[valid, 1:4])
    np.testing.assert_allclose(values[valid, 4:7], values[valid, 1:4] * [1, -1, 1])
    recording.accel[300:] += [4, 0, 0]
    changed = replay(recording, bundle)
    np.testing.assert_array_equal(changed[:300], values[:300])


@pytest.fixture(scope="module")
def trials():
    protocol = protocol_template(ekf=True)
    time, accel, gyro = [], [], []
    previous = AXES["+y"]
    dt = 0.02
    for segment in protocol["segments"]:
        up = AXES[segment.get("up_axis", "+y")]
        if segment["kind"] == "rotation" and segment["angle_deg"] < 0:
            up = rotation(segment["axis"], -math.pi / 2) @ AXES["+y"]
        axis = np.cross(up, previous)
        phase = math.acos(np.clip(previous @ up, -1, 1))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(previous, [1, 0, 0] if abs(previous[0]) < 0.9 else [0, 1, 0])
        axis /= np.linalg.norm(axis)
        for i in range(150):
            time.append(len(time) * dt)
            accel.append(G * rotation(axis, -phase * min(i / 100, 1)) @ previous)
            gyro.append(axis * phase / 2 if i < 100 else np.zeros(3))
        duration = 36 if segment["name"] == "table_start" else 12 if segment["name"] == "table_end" else 6
        local = np.arange(round(duration / dt)) * dt
        a = np.tile(G * up, (len(local), 1))
        w = np.zeros_like(a)
        if segment["kind"] == "rotation":
            speed = math.radians(segment["angle_deg"])
            rates = np.where((local >= 2) & (local < 3), speed, 0)
            cumulative = np.r_[0, np.cumsum((rates[1:] + rates[:-1]) * dt / 2)]
            a = np.array([G * rotation(segment["axis"], -phase) @ up for phase in cumulative])
            w = rates[:, None] * AXES[f"+{segment['axis']}"]
        elif segment["kind"] == "translation":
            distance = np.array(segment["displacement_m"])
            phase = np.clip(local - 2, 0, 1)
            signal = np.where((local > 2) & (local < 3), 2 * math.pi * np.sin(2 * math.pi * phase), 0)
            a += signal[:, None] * distance
        offset = len(time) * dt
        segment["start_s"] = offset + (0 if segment["name"] == "table_start" else 0.1)
        segment["end_s"] = offset + duration - 0.1
        time.extend(offset + local)
        accel.extend(a)
        gyro.extend(w)
        previous = a[-1] / np.linalg.norm(a[-1])
    rng = np.random.default_rng(19)
    mount = model_rotation()
    accel = np.array(accel) @ mount + [0.1, -0.05, 0.03] + rng.normal(0, 0.003, (len(time), 3))
    gyro = np.array(gyro) @ mount + [0.01, -0.02, 0.005] + rng.normal(0, 0.0001, (len(time), 3))
    recording = Recording(
        np.array(time),
        accel,
        gyro,
        {
            "clock": "header",
            "frame_id": "imu",
            "nonincreasing_timestamps": 0,
            "max_gap_s": dt,
            "median_rate_hz": 50.0,
            "files": [],
        },
    )
    return recording, protocol


@pytest.fixture(scope="module")
def tuned(trials):
    return tune(*trials)


def test_initial_tuning_uses_fit_data_and_checks_gravity(tuned):
    bundle, report, values = tuned
    assert bundle["frame"] == "native_left_palm"
    assert bundle["hand"] == "left"
    np.testing.assert_array_equal(bundle["calibration"]["gyro_rotation"], model_rotation())
    mounting = bundle["provenance"]["calibration_diagnostics"]["mounting"]
    assert mounting["site"] == "l_wrist_imu_frame"
    assert mounting["body"] == "l_wrist"
    assert report["status"] == "manual_checks_passed"
    assert len(report["candidates"]) == 4
    assert report["failed_check_names"] == []
    valid = np.isfinite(values[:, 1])
    np.testing.assert_allclose(np.linalg.norm(values[valid, 1:4], axis=1), 1.0, atol=1e-12)
    for key in ("gyro_noise_cov", "accel_noise_cov"):
        assert np.linalg.eigvalsh(bundle["ekf"][key]).min() > 0


def test_changed_held_out_values_cannot_change_selected_parameters(trials, tuned):
    recording, protocol = copy.deepcopy(trials)
    first_check = min(s["start_s"] for s in protocol["segments"] if s["use"] == "check")
    recording.gyro[recording.time >= first_check] += [0.5, 0, 0]
    bundle, report, _ = tune(recording, protocol)
    assert bundle["ekf"] == tuned[0]["ekf"]
    assert bundle["calibration"] == tuned[0]["calibration"]
    assert report["status"] == "inconclusive"
    assert report["failed_check_names"]


def test_interleaved_fit_and_check_is_rejected(trials):
    recording, protocol = copy.deepcopy(trials)
    protocol["segments"][1]["use"] = "check"
    with pytest.raises(ValueError, match="precede"):
        tune(recording, protocol)


def test_approximate_poses_cannot_deform_ekf_sensor_axes(trials):
    recording, protocol = copy.deepcopy(trials)
    segments = windows(recording, protocol)
    for n, (segment, indices) in enumerate(segments):
        if segment["kind"] == "static" and segment["use"] == "fit":
            # Rotate the actual pose without changing sensor bias or gravity norm.
            bias = np.array([0.1, -0.05, 0.03])
            turn = rotation("xyz"[n % 3], math.radians((-1) ** n * 8))
            recording.accel[indices] = (recording.accel[indices] - bias) @ turn.T + bias
    am, ab, gr, _, _, diagnostics = fit_ekf_transforms(recording, segments)
    # A nonorthogonal affine fit would corrupt gyro/accel consistency here.
    scale = diagnostics["accel_scale"]
    np.testing.assert_allclose(am, gr * scale, atol=1e-12)
    np.testing.assert_allclose(gr.T @ gr, np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(gr, model_rotation())
    np.testing.assert_allclose(ab, [0.1, -0.05, 0.03], atol=0.001)
    assert diagnostics["accel_sphere_residual_rms_m_s2"] < 0.001
    assert max(diagnostics["fit_pose_direction_errors_deg"]) > 3


def test_short_stationary_margins_exclude_rotation_samples():
    time = np.arange(401) * 0.01
    phase = np.clip((time - 0.3) / 3.4, 0, 1) * math.pi / 2
    gravity = np.array([rotation("x", -angle) @ [0, -1, 0] for angle in phase])
    recording = Recording(time, -G * gravity, np.zeros_like(gravity), {})
    values = np.zeros((len(time), 12))
    values[:, 1:4] = gravity
    segment = {
        "name": "short_pause",
        "kind": "rotation",
        "use": "check",
        "start_s": 0,
        "end_s": 4,
        "axis": "x",
        "angle_deg": 90,
    }
    indices = np.arange(len(time))
    default = segment_metrics(recording, values, [(segment, indices)], identity_bundle())[0]
    short = segment_metrics(recording, values, [({**segment, "reference_margin_s": 0.2}, indices)], identity_bundle())[
        0
    ]
    assert default["end_gravity_error_deg"] > 1
    assert short["end_gravity_error_deg"] < 1e-6


def test_filter_selection_does_not_compensate_manual_turn_angle_error():
    time = np.arange(401) * 0.01
    phase = np.clip((time - 1) / 2, 0, 1)
    truth = np.array([rotation("z", math.radians(-110) * part) @ [0, -1, 0] for part in phase])
    biased = np.array([rotation("z", math.radians(-90) * part) @ [0, -1, 0] for part in phase])
    recording = Recording(time, -G * truth, np.zeros_like(truth), {})
    segment = {
        "name": "approximate_turn",
        "kind": "rotation",
        "use": "fit",
        "start_s": 0,
        "end_s": 4,
        "axis": "z",
        "angle_deg": 90,
    }
    rows = []
    for gravity in (truth, biased):
        values = np.zeros((len(time), 12))
        values[:, 1:4] = gravity
        rows.append(segment_metrics(recording, values, [(segment, np.arange(len(time)))], identity_bundle())[0])
    assert rows[0]["end_gravity_error_deg"] > 19
    assert rows[1]["end_gravity_error_deg"] < 1e-6
    fixed = [
        {
            "kind": "translation",
            "fixed_orientation": True,
            "reference_consistent": True,
            "available": True,
            "gravity_error_p95_deg": 0,
        }
    ] * 2
    assert tuning_score([*fixed, rows[0]], {}) < tuning_score([*fixed, rows[1]], {})


@pytest.mark.parametrize("margin", [0, -1, 10, float("nan")])
def test_invalid_reference_margins_are_rejected(trials, margin):
    recording, protocol = copy.deepcopy(trials)
    next(s for s in protocol["segments"] if s["kind"] == "rotation")["reference_margin_s"] = margin
    with pytest.raises(ValueError, match="reference margin"):
        windows(recording, protocol)


@pytest.mark.parametrize("failure", ["none", "timeout", "side", "callback"])
def test_sdk_only_subscribes_and_always_cleans_up(monkeypatch, failure):
    class Device(Mock):
        pass

    device, manager, subscription = Device(), Mock(), Mock()
    device.serial_number = "left-test"
    device.handedness.return_value.get.return_value = "right" if failure == "side" else "left"
    manager.connect.return_value = device
    sample = SimpleNamespace(
        header=SimpleNamespace(timestamp_us=10_000),
        linear_acceleration=SimpleNamespace(x=0, y=0, z=G),
        angular_velocity=SimpleNamespace(x=0, y=0, z=0),
    )

    def subscribe(callback, on_error):
        if failure == "callback":
            on_error("IMU disconnected")
        elif failure != "timeout":
            callback(sample)
        return subscription

    device.imu.return_value.subscribe_with_callback.side_effect = subscribe
    monkeypatch.setitem(
        sys.modules, "wuji_sdk", SimpleNamespace(SdkManager=SimpleNamespace(instance=lambda: manager), WujiHand2=Device)
    )
    if failure == "none":
        with sdk_messages("left-test", 0.05, threading.Event()) as messages:
            message = next(messages)
            assert message["timestamp_ns"] == 10_000_000
            assert message["accel"] == [0, 0, G]
    else:
        error = {"timeout": TimeoutError, "side": ValueError, "callback": ConnectionError}[failure]
        with pytest.raises(error), sdk_messages("left-test", 0.05, threading.Event()) as messages:
            next(messages)
    assert not device.enable.called and not device.disable.called
    assert not device.joint_command.called
    manager.disconnect_all.assert_called_once()
    if failure != "side":
        subscription.close.assert_called_once()


def test_public_mcap_tune_replay_and_headless_view(tmp_path, trials):
    pytest.importorskip("matplotlib")
    from thing_deploy.imu_ekf import main as filter_main
    from thing_deploy.imu_ekf_tune import main as tune_main
    from thing_deploy.imu_view import main as view_main

    recording, protocol = trials
    bag, manifest = tmp_path / "hand.mcap", tmp_path / "protocol.yaml"
    write_bag(bag, recording)
    manifest.write_text(yaml.safe_dump(protocol))
    output = tmp_path / "tuned"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            sys,
            "argv",
            ["walk-imu-tune", str(bag), "--topic", "/hand/imu", "--protocol", str(manifest), "--output", str(output)],
        )
        tune_main()
        report = json.loads((output / "tuning.json").read_text())
        assert report["status"] == "manual_checks_passed"
        config = output / "config.yaml"
        csv = tmp_path / "filtered.csv"
        patch.setattr(
            sys, "argv", ["walk-imu-ekf", str(config), str(bag), "--topic", "/hand/imu", "--output", str(csv)]
        )
        filter_main()
        replayed = np.loadtxt(csv, delimiter=",", skiprows=1)
        assert replayed.shape == (len(recording.time), 13)
        image = tmp_path / "gravity.png"
        patch.setattr(
            sys,
            "argv",
            [
                "walk-imu-view",
                str(config),
                "--bag",
                str(bag),
                "--topic",
                "/hand/imu",
                "--headless",
                "--output",
                str(image),
            ],
        )
        view_main()
        assert image.stat().st_size > 10000
        with pytest.raises(SystemExit) as error:
            view_main()
        assert error.value.code == 2
