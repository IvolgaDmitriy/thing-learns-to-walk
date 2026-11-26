"""Offline observation checks using known motion and real ROS 2 MCAP encoding."""

import copy
import json
import math
import sys

import numpy as np
import pytest
import yaml

from thing_deploy.imu_calibration import (
    AXES,
    G,
    Recording,
    analyze,
    gravity_trace,
    main,
    model_rotation,
    protocol_template,
    read_bag,
)


def rotation(axis, angle):
    vector = AXES[f"+{axis}"] if isinstance(axis, str) else axis
    x, y, z = vector
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


@pytest.fixture
def motion():
    protocol = protocol_template()
    time, accel, gyro = [], [], []
    for segment in protocol["segments"]:
        local = np.arange(600) * 0.01
        up = AXES[segment.get("up_axis", "+y")]
        a = np.tile(up * G, (len(local), 1))
        w = np.zeros_like(a)
        if segment["kind"] == "rotation":
            angle = math.radians(segment["angle_deg"])
            # Each negative turn returns from the positive endpoint.
            initial = np.eye(3) if angle > 0 else rotation(segment["axis"], math.pi / 2)
            rate = np.where((local >= 1) & (local < 4), angle / 3, 0)
            cumulative = np.concatenate(([0], np.cumsum((rate[1:] + rate[:-1]) * 0.005)))
            for i, phase in enumerate(cumulative):
                a[i] = G * (initial @ rotation(segment["axis"], phase)).T @ AXES["+y"]
            w = rate[:, None] * AXES[f"+{segment['axis']}"]
        elif segment["kind"] == "translation":
            # Smooth rest-to-rest translation with known direction and distance.
            distance = np.array(segment["displacement_m"])
            phase = np.clip((local - 1) / 3, 0, 1)
            acceleration = np.where((local > 1) & (local < 4), 2 * math.pi * np.sin(2 * math.pi * phase) / 9, 0)
            a += acceleration[:, None] * distance
        if accel:
            # Physically rotate between poses outside the annotated windows.
            previous = np.array(accel[-1]) / np.linalg.norm(accel[-1])
            following = a[0] / np.linalg.norm(a[0])
            phase = math.acos(np.clip(previous @ following, -1, 1))
            axis = np.cross(following, previous)
            if np.linalg.norm(axis) < 1e-8:
                axis = np.cross(previous, [1, 0, 0] if abs(previous[0]) < 0.9 else [0, 1, 0])
            axis /= np.linalg.norm(axis)
            for i in range(300):
                time.append(len(time) * 0.01)
                accel.append(G * rotation(axis, -phase * min(i / 200, 1)) @ previous)
                gyro.append(axis * phase / 2 if i < 200 else np.zeros(3))
        offset = len(time) * 0.01
        segment["start_s"] = offset + (3 if segment["kind"] == "static" else 0.1)
        segment["end_s"] = offset + 5.8
        time.extend(offset + local)
        accel.extend(a)
        gyro.extend(w)
    mount = rotation("z", 0.4) @ rotation("x", -0.25)
    accel_bias = np.array([0.12, -0.07, 0.03])
    gyro_bias = np.array([0.02, -0.01, 0.03])
    metadata = {
        "clock": "header",
        "nonincreasing_timestamps": 0,
        "max_gap_s": 0.01,
        "gaps_over_1_5_periods": 0,
        "median_rate_hz": 100.0,
    }
    recording = Recording(
        np.array(time), np.array(accel) @ mount + accel_bias, np.array(gyro) @ mount + gyro_bias, metadata
    )
    return recording, protocol, mount, accel_bias, gyro_bias


def test_sensor_correction_and_left_actor_boundary(motion):
    recording, protocol, mount, accel_bias, gyro_bias = motion
    report, values = analyze(recording, protocol, rotation=np.eye(3))
    assert report["verdict"] == "sensor_adapter_required"
    candidate = report["candidate_parameters"]
    np.testing.assert_allclose(candidate["accel_to_native_palm_matrix"], mount, atol=1e-12)
    np.testing.assert_allclose(candidate["accel_bias_raw"], accel_bias, atol=1e-12)
    np.testing.assert_allclose(candidate["gyro_to_native_palm_rotation"], mount, atol=1e-12)
    np.testing.assert_allclose(candidate["gyro_bias_raw"], gyro_bias, atol=1e-12)
    assert report["candidate"]["summary"]["max_static_gyro_p99_rad_s"] < 1e-10
    assert report["candidate"]["summary"]["max_turn_angle_error_deg"] < 0.01
    np.testing.assert_allclose(np.diff(values[:, 0]), 0.02, atol=1e-12)
    np.testing.assert_allclose(values[:, 13:], values[:, 1:13] * ([1, -1, 1, -1, 1, -1] * 2))
    # The CSV is raw native gravity/omega, mirrored exactly once before normalization.
    np.testing.assert_allclose(values[0, 7:10], [0, -1, 0], atol=1e-12)
    np.testing.assert_allclose(values[0, 19:22], [0, 1, 0], atol=1e-12)


def test_good_current_path_has_no_imu_reason_to_retrain(motion):
    recording, protocol, mount, accel_bias, gyro_bias = motion
    recording.accel -= accel_bias
    recording.gyro -= gyro_bias
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "usable_in_tested_conditions"
    assert any("sub-degree" in warning for warning in report["warnings"])
    assert any("checkpoint" in warning for warning in report["warnings"])


def test_degrees_per_second_is_a_units_problem_not_retraining(motion):
    recording, protocol, mount, _, gyro_bias = motion
    recording.gyro = (recording.gyro - gyro_bias) * (180 / math.pi)
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "check_recording_and_units"
    assert report["candidate_parameters"]["gyro_scale_applied"] == 1
    assert report["candidate"]["summary"]["max_turn_angle_error_deg"] > 1000


def test_acceleration_in_g_is_correctable_without_retraining(motion):
    recording, protocol, mount, _, _ = motion
    recording.accel /= G
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "sensor_adapter_required"
    assert report["current"]["summary"]["status"] == "gravity_estimator_unavailable"
    assert report["current"]["segments"][0]["gravity_error_p95_deg"] is None
    # Unavailable gravity must remain distinct from a measured 180-degree error.
    json.dumps(report, allow_nan=False)


def test_approximate_turns_do_not_change_gyro_gain(motion):
    recording, protocol, mount, _, bias = motion
    recording.gyro = (recording.gyro - bias) * 1.1 + bias
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "sensor_adapter_required"
    assert report["candidate_parameters"]["gyro_scale_applied"] == 1.0
    np.testing.assert_allclose(report["candidate_parameters"]["gyro_apparent_scale_per_fit_turn"], 1 / 1.1)


def test_persistent_noise_is_reported_after_sensor_correction(motion):
    recording, protocol, mount, _, _ = motion
    generator = np.random.default_rng(42)
    recording.gyro += generator.uniform(-0.05, 0.05, recording.gyro.shape)
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "improve_estimator_or_training"
    assert "consider" in report["next_action"]


def test_missing_held_out_coverage_never_approves(motion):
    recording, protocol, mount, _, _ = motion
    protocol["segments"] = [s for s in protocol["segments"] if s["name"] != "check_+x"]
    report, _ = analyze(recording, protocol, rotation=mount)
    assert report["verdict"] == "inconclusive"


@pytest.mark.parametrize("failure", ["overlap", "null_window", "duplicate_time", "gap", "missing_pose", "low_rate"])
def test_invalid_inputs_and_rate_are_not_policy_failures(motion, failure):
    recording, protocol, mount, _, _ = motion
    if failure == "low_rate":
        recording.metadata["median_rate_hz"] = 25.0
        assert analyze(recording, protocol, rotation=mount)[0]["verdict"] == "check_recording_and_units"
        return
    if failure == "overlap":
        protocol["segments"][1]["start_s"] = 4.0
    elif failure == "null_window":
        protocol["segments"][0]["start_s"] = None
    elif failure == "duplicate_time":
        recording.metadata["nonincreasing_timestamps"] = 1
    elif failure == "gap":
        recording.metadata["max_gap_s"] = 0.2
    else:
        protocol["segments"] = [s for s in protocol["segments"] if s["name"] != "pose_+x"]
    with pytest.raises(ValueError):
        analyze(recording, protocol, rotation=mount)


def test_complementary_filter_rotates_gravity_with_correct_sign():
    time = np.arange(101) * 0.01
    omega = np.tile([math.pi / 2, 0, 0], (len(time), 1))
    accel = np.array([rotation("x", t * math.pi / 2).T @ np.array([0, 0, G]) for t in time])
    gravity = gravity_trace(time, accel, omega)
    np.testing.assert_allclose(np.linalg.norm(gravity, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(gravity[-1], [0, -1, 0], atol=0.006)


# Embedded ROS 2 message definitions exercise decoding without ROS installation.
IMU_SCHEMA = """std_msgs/Header header
geometry_msgs/Quaternion orientation
float64[9] orientation_covariance
geometry_msgs/Vector3 angular_velocity
float64[9] angular_velocity_covariance
geometry_msgs/Vector3 linear_acceleration
float64[9] linear_acceleration_covariance
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: geometry_msgs/Quaternion
float64 x
float64 y
float64 z
float64 w
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
"""


def write_bag(path, recording, start=0, end=None, overrides=None):
    writer_module = pytest.importorskip("mcap_ros2.writer")
    with path.open("wb") as stream:
        writer = writer_module.Writer(stream)
        schema = writer.register_msgdef("sensor_msgs/msg/Imu", IMU_SCHEMA)
        for i in range(start, len(recording.time) if end is None else end):
            stamp = 1_800_000_000_000_000_000 + round(recording.time[i] * 1e9)
            message = {
                "header": {
                    "stamp": {"sec": stamp // 1_000_000_000, "nanosec": stamp % 1_000_000_000},
                    "frame_id": "imu",
                },
                "orientation": dict.fromkeys(("x", "y", "z", "w"), 0.0),
                "orientation_covariance": [-1.0] + [0.0] * 8,
                "angular_velocity": dict(zip("xyz", recording.gyro[i], strict=True)),
                "linear_acceleration": dict(zip("xyz", recording.accel[i], strict=True)),
                "angular_velocity_covariance": [0.0] * 9,
                "linear_acceleration_covariance": [0.0] * 9,
            }
            if overrides:
                overrides(message, i)
            writer.write_message("/hand/imu", schema, message, log_time=stamp + 100_000, publish_time=stamp)
        writer.finish()


def test_compressed_split_mcap_and_cli(tmp_path, motion, monkeypatch, capsys):
    recording, protocol, _, _, _ = motion
    bag = tmp_path / "bag"
    bag.mkdir()
    split = len(recording.time) // 2
    write_bag(bag / "session_0.mcap", recording, end=split)
    write_bag(bag / "session_1.mcap", recording, start=split)
    loaded = read_bag(bag, "/hand/imu")
    np.testing.assert_allclose(loaded.time, recording.time, atol=1e-12)
    np.testing.assert_array_equal(loaded.accel, recording.accel)
    assert loaded.metadata["median_rate_hz"] == pytest.approx(100.0)
    assert loaded.metadata["max_gap_s"] == pytest.approx(0.01)
    assert len(loaded.metadata["files"]) == 2
    assert loaded.metadata["orientation_covariance_0"] == [-1]
    template = tmp_path / "template.yaml"
    monkeypatch.setattr(sys, "argv", ["walk-imu", "template", str(template)])
    main()
    assert yaml.safe_load(template.read_text())["hand"] == "left"
    monkeypatch.setattr(sys, "argv", ["walk-imu", "inspect", str(bag), "--topic", "/hand/imu"])
    main()
    assert '"samples":' in capsys.readouterr().out
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol))
    output = tmp_path / "result"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "walk-imu",
            "analyze",
            str(bag),
            "--topic",
            "/hand/imu",
            "--protocol",
            str(protocol_path),
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads((output / "report.json").read_text())
    assert report["verdict"] == "sensor_adapter_required"
    assert "No IMU" not in (output / "report.md").read_text()
    csv = np.loadtxt(output / "observations.csv", delimiter=",", skiprows=1)
    assert csv.shape[1] == 25
    # Protect both the manual annotation file and finished analysis from overwrite.
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_invalid_sensor_clocks_and_mixed_frames(tmp_path, motion):
    recording = copy.deepcopy(motion[0])
    bag = tmp_path / "bad.mcap"

    def zero_time(message, i):
        message["header"]["stamp"] = {"sec": 0, "nanosec": 0}

    write_bag(bag, recording, end=100, overrides=zero_time)
    with pytest.raises(ValueError, match="Zero header"):
        read_bag(bag, "/hand/imu")
    assert read_bag(bag, "/hand/imu", "log").metadata["median_rate_hz"] == pytest.approx(100.0)
    with pytest.raises(ValueError, match="Fewer than two"):
        read_bag(bag, "/missing")

    def mixed_frame(message, i):
        message["header"]["frame_id"] = "imu" if i % 2 else "palm"

    write_bag(bag, recording, end=100, overrides=mixed_frame)
    with pytest.raises(ValueError, match="Mixed frame_id"):
        read_bag(bag, "/hand/imu")


def test_left_mjcf_rotation_matches_export_frame():
    matrix = model_rotation()
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
    assert np.linalg.det(matrix) == pytest.approx(1.0)
    np.testing.assert_allclose(matrix[:, 0], [-0.03904918, -0.03922998, 0.99846691], atol=1e-8)
