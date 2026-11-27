"""Compare a passive left-hand ROS 2 IMU recording with the policy interface."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import yaml

G = 9.80665
AXES = {f"{sign}{axis}": np.eye(3)[i] * value for i, axis in enumerate("xyz") for sign, value in (("+", 1), ("-", -1))}


@dataclass
class Recording:
    time: np.ndarray
    accel: np.ndarray
    gyro: np.ndarray
    metadata: dict


def read_bag(path, topic, clock="header"):
    """Decode MCAP without ROS, the SDK, Torch, or a connection to the hand."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    files = [path] if path.is_file() else sorted(path.glob("*.mcap"))
    if not files or any(file.suffix != ".mcap" for file in files):
        raise ValueError("Expected a .mcap file or a rosbag2 directory containing .mcap files")
    rows, frames, orientation_flags, sources = [], set(), set(), []
    for file in files:
        with file.open("rb") as stream:
            reader = make_reader(stream, decoder_factories=[DecoderFactory()])
            for schema, _, message, imu in reader.iter_decoded_messages(topics=[topic]):
                if schema is None or schema.name not in ("sensor_msgs/msg/Imu", "sensor_msgs/Imu"):
                    raise ValueError(f"{topic} must contain sensor_msgs/msg/Imu")
                stamp = imu.header.stamp
                header_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
                a, w = imu.linear_acceleration, imu.angular_velocity
                rows.append((message.log_time, header_ns, a.x, a.y, a.z, w.x, w.y, w.z))
                frames.add(imu.header.frame_id)
                orientation_flags.add(float(imu.orientation_covariance[0]))
        with file.open("rb") as stream:
            sources.append({"name": file.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()})
    if len(rows) < 2:
        raise ValueError(f"Fewer than two IMU samples on {topic}")
    if len(frames) != 1:
        raise ValueError(f"Mixed frame_id values: {sorted(frames)}")
    # Merge split bags in recorder order. Never sort or deduplicate sensor stamps.
    rows.sort(key=lambda row: row[0])
    stamps = np.array([row[1 if clock == "header" else 0] for row in rows], dtype=np.int64)
    if clock == "header" and np.any(stamps == 0):
        raise ValueError("Zero header stamp: fix the driver clock, or explicitly use --clock log for diagnosis")
    time = (stamps - stamps[0]).astype(np.float64) * 1e-9
    values = np.array([row[2:] for row in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("IMU contains NaN or infinite measurements")
    dt = np.diff(time)
    positive = dt[dt > 0]
    if not len(positive):
        raise ValueError("No increasing timestamps")
    median = float(np.median(positive))
    metadata = {
        "topic": topic,
        "clock": clock,
        "frame_id": next(iter(frames)),
        "samples": len(rows),
        "duration_s": float(time[-1]),
        "median_rate_hz": 1 / median,
        "nonincreasing_timestamps": int(np.count_nonzero(dt <= 0)),
        "gaps_over_1_5_periods": int(np.count_nonzero(dt > 1.5 * median)),
        "max_gap_s": float(dt.max()),
        "period_jitter_p95_s": float(np.percentile(abs(dt - median), 95)),
        "orientation_covariance_0": sorted(orientation_flags),
        "files": sources,
    }
    return Recording(time, values[:, :3], values[:, 3:], metadata)


def protocol_template(ekf=False):
    def static(name, up, use):
        return {
            "name": name,
            "kind": "static",
            "use": use,
            "start_s": None,
            "end_s": None,
            "up_axis": up,
            "resting": name in ("table_start", "table_end"),
        }

    segments = [static("table_start", "+y", "fit")]
    segments += [static(f"pose_{up}", up, "fit") for up in ("-y", "+x", "-x", "+z", "-z")]
    segments += [static(f"check_{up}", up, "check") for up in AXES]
    for use in ("fit", "check"):
        for axis in "xyz":
            for sign in (1, -1):
                segments.append(
                    {
                        "name": f"turn_{use}_{axis}_{'plus' if sign == 1 else 'minus'}",
                        "kind": "rotation",
                        "use": use,
                        "start_s": None,
                        "end_s": None,
                        "axis": axis,
                        "angle_deg": 90 * sign,
                    }
                )
    for name, displacement in (
        ("lift", [0, 0.10, 0]),
        ("lower", [0, -0.10, 0]),
        ("slide_fingers", [0, 0, -0.10]),
        ("slide_back", [0, 0, 0.10]),
    ):
        segments.append(
            {
                "name": name,
                "kind": "translation",
                "use": "check",
                "start_s": None,
                "end_s": None,
                "up_axis": "+y",
                "displacement_m": displacement,
            }
        )
    segments.append(static("table_end", "+y", "check"))
    if ekf:
        fit = [segment for segment in segments if segment["use"] == "fit"]
        check = [segment for segment in segments if segment["use"] == "check" and segment["kind"] != "translation"]
        final = check.pop()
        translations = (
            ("lift", [0, 0.10, 0], False),
            ("lower", [0, -0.10, 0], False),
            ("slide_fingers", [0, 0, -0.10], True),
            ("slide_back", [0, 0, 0.10], True),
            ("slide_thumb", [0.10, 0, 0], True),
            ("slide_little", [-0.10, 0, 0], True),
        )
        for use, block in (("fit", fit), ("check", check)):
            for name, displacement, fixed in translations:
                block.append(
                    {
                        "name": f"{use}_{name}",
                        "kind": "translation",
                        "use": use,
                        "start_s": None,
                        "end_s": None,
                        "up_axis": "+y",
                        "displacement_m": displacement,
                        "fixed_orientation": fixed,
                        "relative_tilt_uncertainty_deg": 1.0 if fixed else 10.0,
                    }
                )
        segments = fit + check + [final]
    return {
        "schema_version": 1,
        "hand": "left",
        "raw_imu_convention": "wuji_sdk_native",
        "device_serial": None,
        "reference": "Native left l_wrist / policy palm, before HandAdapter",
        "pose_uncertainty_deg": 10.0,
        "turn_uncertainty_deg": 15.0,
        "training_envelope": {
            "source": "Repository full-adaptation defaults; verify against the checkpoint's resolved config/stage",
            "verified_for_checkpoint": False,
            "gravity_error_deg": math.sqrt(2) * (0.25 + 0.25),
            "gyro_component_error_rad_s": 0.005 + 0.005,
        },
        "segments": segments,
    }


def model_mounting():
    """Read the manufacturer's IMU pose relative to the native left wrist."""
    from importlib.resources import files

    source = "assets/wuji_hand2/mjcf/left.xml"
    xml = files("thing_learns_to_walk").joinpath(source).read_bytes()
    root = ElementTree.fromstring(xml)
    site = root.find(".//body[@name='l_wrist']/site[@name='l_wrist_imu_frame']")
    quaternion = np.fromstring(site.attrib["quat"], sep=" ")
    return {
        "source": source,
        "source_xml_sha256": hashlib.sha256(xml).hexdigest(),
        "body": "l_wrist",
        "site": "l_wrist_imu_frame",
        "position_m": np.fromstring(site.attrib["pos"], sep=" ").tolist(),
        "quaternion_wxyz": (quaternion / np.linalg.norm(quaternion)).tolist(),
    }


def model_rotation():
    """Rotate sensor vectors into native left palm using the manufacturer pose."""
    w, x, y, z = model_mounting()["quaternion_wxyz"]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def unit(value):
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("A zero vector cannot define gravity or an axis")
    return value / norm


def angle_deg(a, b):
    return np.rad2deg(np.arccos(np.clip(np.sum(unit(a) * unit(b), axis=-1), -1, 1)))


def gravity_trace(time, accel, gyro):
    """Replay hand.py's current Euler/complementary filter at recorded sensor rate."""
    gravity = np.empty_like(accel)
    if not 8 < np.linalg.norm(accel[0]) < 12:
        return np.full_like(accel, np.nan)
    gravity[0] = -unit(accel[0])
    for i in range(1, len(time)):
        dt = time[i] - time[i - 1]
        value = gravity[i - 1] + dt * np.cross(gravity[i - 1], gyro[i])
        magnitude = np.linalg.norm(accel[i])
        if 8 < magnitude < 12:
            value += min(1.0, dt / 0.5) * (-accel[i] / magnitude - value)
        gravity[i] = unit(value)
    return gravity


def windows(recording, protocol):
    if protocol.get("schema_version") != 1 or protocol.get("hand") != "left":
        raise ValueError("Expected schema_version: 1 and hand: left")
    if recording.metadata["nonincreasing_timestamps"] or recording.metadata["max_gap_s"] > 0.1:
        raise ValueError("Discontinuous IMU timestamps; inspect the bag and repair/re-record before comparison")
    if not 0 <= float(protocol["pose_uncertainty_deg"]) < 45 or not 0 <= float(protocol["turn_uncertainty_deg"]) < 45:
        raise ValueError("Reference uncertainties must be in [0, 45) degrees")
    envelope = protocol["training_envelope"]
    if any(not 0 < float(envelope[key]) < math.inf for key in ("gravity_error_deg", "gyro_component_error_rad_s")):
        raise ValueError("Training envelope bounds must be positive and finite")
    result, names = [], set()
    for segment in protocol["segments"]:
        name = segment["name"]
        if name in names:
            raise ValueError(f"Duplicate segment name: {name}")
        names.add(name)
        start, end = segment["start_s"], segment["end_s"]
        if start is None or end is None:
            raise ValueError(f"Fill start_s/end_s for {name}, or remove the unrecorded segment")
        if not 0 <= start < end <= recording.time[-1] + 1e-6:
            raise ValueError(f"Invalid time window: {name}")
        if segment["kind"] not in ("static", "rotation", "translation") or segment["use"] not in ("fit", "check"):
            raise ValueError(f"Invalid kind/use: {name}")
        if segment["kind"] in ("static", "translation") and segment["up_axis"] not in AXES:
            raise ValueError(f"Invalid up_axis: {name}")
        if segment["kind"] == "rotation":
            angle = float(segment["angle_deg"])
            if segment["axis"] not in "xyz" or len(segment["axis"]) != 1 or not 15 <= abs(angle) <= 180:
                raise ValueError(f"Invalid rotation axis/angle: {name}")
        if segment["kind"] != "static" and "reference_margin_s" in segment:
            margin = float(segment["reference_margin_s"])
            if not 0.1 <= margin < (end - start) / 2:
                raise ValueError(f"Invalid stationary reference margin: {name}")
        index = np.flatnonzero((recording.time >= start) & (recording.time <= end))
        if len(index) < 20 or recording.time[index[-1]] - recording.time[index[0]] < 0.5:
            raise ValueError(f"Too few samples/too short: {name}")
        result.append((segment, index))
    result.sort(key=lambda pair: pair[0]["start_s"])
    for (a, _), (b, _) in itertools.pairwise(result):
        if a["end_s"] >= b["start_s"]:
            raise ValueError(f"Overlapping windows: {a['name']} and {b['name']}")
    return result


def fit_transforms(recording, segments):
    static = [(s, i) for s, i in segments if s["kind"] == "static" and s["use"] == "fit"]
    if {s["up_axis"] for s, _ in static} != set(AXES):
        raise ValueError("Need six fit static poses: +x, -x, +y, -y, +z, -z")
    means = np.array([recording.accel[i].mean(axis=0) for _, i in static])
    expected = np.array([AXES[s["up_axis"]] * G for s, _ in static])
    design = np.column_stack((means, np.ones(len(means))))
    if np.linalg.matrix_rank(design) != 4 or np.linalg.cond(design[:, :3] - means.mean(axis=0)) > 20:
        raise ValueError("Static poses do not excite three independent axes")
    affine = np.linalg.lstsq(design, expected, rcond=None)[0]
    accel_matrix, offset = affine[:3].T, affine[3]
    if abs(np.linalg.det(accel_matrix)) < 1e-12:
        raise ValueError("Degenerate accelerometer fit")
    accel_bias = -np.linalg.solve(accel_matrix, offset)
    resting = [i for s, i in static if s.get("resting", False)]
    if not resting:
        raise ValueError("Need a fit static window marked resting: true, fully supported without hand motion")
    gyro_bias = np.mean([recording.gyro[i].mean(axis=0) for i in resting], axis=0)
    turns = [(s, i) for s, i in segments if s["kind"] == "rotation" and s["use"] == "fit"]
    if {(s["axis"], int(np.sign(s["angle_deg"]))) for s, _ in turns} != {(a, sign) for a in "xyz" for sign in (-1, 1)}:
        raise ValueError("Need positive and negative fit rotations about x, y and z")
    measured = np.array([np.trapezoid(recording.gyro[i] - gyro_bias, recording.time[i], axis=0) for _, i in turns])
    targets = np.array([AXES[f"+{s['axis']}"] * math.radians(s["angle_deg"]) for s, _ in turns])
    if np.linalg.matrix_rank(measured) != 3 or np.linalg.cond(measured) > 20:
        raise ValueError("Rotations do not excite three independent axes")
    # Directions set mounting; approximate hand-turned angles do not rescale rad/s.
    u, _, vt = np.linalg.svd(unit(targets).T @ unit(measured))
    gyro_rotation = u @ vt
    if np.linalg.det(gyro_rotation) < 0:
        raise ValueError("Gyro directions imply a reflection: check turn signs and left palm axes")
    apparent_scales = np.linalg.norm(targets, axis=1) / np.linalg.norm(measured, axis=1)
    return accel_matrix, accel_bias, gyro_rotation, gyro_bias, apparent_scales


def evaluate(recording, segments, accel, gyro, gravity):
    result = []
    for segment, index in segments:
        row = segment.copy()
        row["samples"] = len(index)
        row["duration_s"] = float(recording.time[index[-1]] - recording.time[index[0]])
        if segment["kind"] in ("static", "translation"):
            up = AXES[segment["up_axis"]]
            available = bool(np.isfinite(gravity[index]).all())
            tilt = angle_deg(gravity[index], -up) if available else None
            row.update(
                gravity_available=available,
                gravity_error_p95_deg=float(np.percentile(tilt, 95)) if available else None,
                gravity_error_max_deg=float(tilt.max()) if available else None,
                accel_norm_mean_m_s2=float(np.linalg.norm(accel[index], axis=1).mean()),
            )
        if segment["kind"] == "static":
            w = gyro[index]
            row.update(
                gyro_mean_rad_s=w.mean(axis=0).tolist(),
                gyro_std_rad_s=w.std(axis=0).tolist(),
                gyro_abs_component_p99_rad_s=float(np.percentile(abs(w), 99, axis=0).max()),
                accel_direction_error_deg=float(angle_deg(accel[index].mean(axis=0), up)),
            )
        elif segment["kind"] == "rotation":
            integrated = np.trapezoid(gyro[index], recording.time[index], axis=0)
            target = AXES[f"+{segment['axis']}"] * math.radians(segment["angle_deg"])
            error = float(angle_deg(integrated, target)) if np.linalg.norm(integrated) > 1e-12 else 180.0
            row.update(
                integrated_rotation_deg=np.rad2deg(integrated).tolist(),
                axis_error_deg=error,
                angle_error_deg=float(np.linalg.norm(integrated) * 180 / math.pi - abs(segment["angle_deg"])),
            )
        else:
            # A diagnostic for level, rest-to-rest motion. Do not use as odometry.
            time = recording.time[index]
            linear = accel[index] - G * up
            dt = np.diff(time)[:, None]
            velocity = np.vstack((np.zeros(3), np.cumsum((linear[1:] + linear[:-1]) * dt / 2, axis=0)))
            displacement = np.trapezoid(velocity, time, axis=0)
            row.update(
                displacement_diagnostic_m=displacement.tolist(),
                end_velocity_diagnostic_m_s=velocity[-1].tolist(),
                expected_displacement_m=segment["displacement_m"],
            )
        result.append(row)
    return result


def classify(rows, protocol):
    """A measured mismatch is different from evidence that retraining is needed."""
    checks = [row for row in rows if row["use"] == "check"]
    static = [row for row in checks if row["kind"] == "static"]
    resting = [row for row in static if row.get("resting", False)]
    turns = [row for row in checks if row["kind"] == "rotation"]
    motions = [row for row in checks if row["kind"] == "translation"]
    if (
        {row["up_axis"] for row in static} != set(AXES)
        or {(row["axis"], int(np.sign(row["angle_deg"]))) for row in turns}
        != {(axis, sign) for axis in "xyz" for sign in (-1, 1)}
        or len(motions) < 2
        or not resting
    ):
        return {
            "status": "insufficient_checks",
            "reason": "Need six held-out poses, six held-out turns, two level translations and a supported rest check",
        }
    pose_u, turn_u = protocol["pose_uncertainty_deg"], protocol["turn_uncertainty_deg"]
    envelope = protocol["training_envelope"]
    if any(not row["gravity_available"] for row in static + motions):
        return {
            "status": "gravity_estimator_unavailable",
            "reason": "Gravity initialization requires stationary acceleration magnitude between 8 and 12 m/s^2",
        }
    tilt = max(row["gravity_error_p95_deg"] for row in static + motions)
    gyro = max(row["gyro_abs_component_p99_rad_s"] for row in resting)
    axis = max(row["axis_error_deg"] for row in turns)
    scale = max(abs(row["angle_error_deg"]) for row in turns)
    if axis > turn_u or scale > turn_u:
        status = "sensor_mapping_or_units_mismatch"
    elif tilt > pose_u + envelope["gravity_error_deg"] or gyro > envelope["gyro_component_error_rad_s"]:
        status = "outside_training_envelope"
    elif tilt + pose_u > envelope["gravity_error_deg"]:
        status = "compatible_with_manual_checks"
    else:
        status = "within_tested_envelope"
    return {
        "status": status,
        "max_gravity_p95_deg": tilt,
        "max_static_gyro_p99_rad_s": gyro,
        "max_turn_axis_error_deg": axis,
        "max_turn_angle_error_deg": scale,
    }


def analyze(recording, protocol, rotation=None):
    segments = windows(recording, protocol)
    am, ab, gr, gb, scales = fit_transforms(recording, segments)
    rotation = model_rotation() if rotation is None else rotation
    current_accel, current_gyro = recording.accel @ rotation.T, recording.gyro @ rotation.T
    candidate_accel = (recording.accel - ab) @ am.T
    candidate_gyro = (recording.gyro - gb) @ gr.T
    current_gravity = gravity_trace(recording.time, current_accel, current_gyro)
    candidate_gravity = gravity_trace(recording.time, candidate_accel, candidate_gyro)
    current_rows = evaluate(recording, segments, current_accel, current_gyro, current_gravity)
    candidate_rows = evaluate(recording, segments, candidate_accel, candidate_gyro, candidate_gravity)
    current, candidate = classify(current_rows, protocol), classify(candidate_rows, protocol)
    if "insufficient_checks" in (current["status"], candidate["status"]):
        verdict = "inconclusive"
        action = "Record the missing independent checks before deciding about policy observations."
    elif candidate["status"] in ("sensor_mapping_or_units_mismatch", "gravity_estimator_unavailable"):
        verdict = "check_recording_and_units"
        action = "Check turn signs, timing and units. Approximate turns do not justify changing the trained policy."
    elif candidate["status"] == "outside_training_envelope":
        verdict = "improve_estimator_or_training"
        action = "Retest with corrected sensor mapping and improved gravity estimation; consider IMU domain adaptation if the residual persists."
    elif current["status"] in (
        "sensor_mapping_or_units_mismatch",
        "outside_training_envelope",
        "gravity_estimator_unavailable",
    ):
        verdict = "sensor_adapter_required"
        action = "A sensor transform/bias correction can address the observed mismatch without retraining. Validate it before live policy use."
    else:
        verdict = "usable_in_tested_conditions"
        action = "No IMU interface reason for retraining was found in these passive tests. Validate policy behavior separately in simulation and commissioning."
    if recording.metadata["median_rate_hz"] < 50:
        verdict = "check_recording_and_units"
        action = "Recorded IMU rate is below the 50 Hz policy rate. Check driver output and recording before deciding about retraining."
    warnings = []
    if protocol["pose_uncertainty_deg"] > protocol["training_envelope"]["gravity_error_deg"]:
        warnings.append(
            "Manual pose accuracy cannot certify the sub-degree training envelope; only gross compatibility is established."
        )
    if not protocol["training_envelope"].get("verified_for_checkpoint", False):
        warnings.append("Training bounds have not been verified for this checkpoint and its reached training stage.")
    if recording.metadata["clock"] == "log":
        warnings.append(
            "Recorder clock includes transport/scheduling jitter; it does not establish sensor timing or latency."
        )
    if recording.metadata["gaps_over_1_5_periods"]:
        warnings.append("The recording contains gaps; inspect rate statistics before interpreting fast motion.")
    u, singular, vt = np.linalg.svd(am)
    accel_orthogonal = u @ vt
    if np.linalg.det(accel_orthogonal) < 0:
        warnings.append("Accelerometer fit reverses handedness/sign: check pose labels and specific-force convention.")
    report = {
        "schema_version": 1,
        "hand": "left",
        "verdict": verdict,
        "next_action": action,
        "scope": "Passive IMU observation compatibility, not walking performance or proof that retraining is necessary",
        "recording": recording.metadata,
        "protocol": protocol,
        "current": {"summary": current, "segments": current_rows},
        "candidate": {"summary": candidate, "segments": candidate_rows},
        "candidate_parameters": {
            "accel_to_native_palm_matrix": am.tolist(),
            "accel_bias_raw": ab.tolist(),
            "gyro_to_native_palm_rotation": gr.tolist(),
            "gyro_bias_raw": gb.tolist(),
            "accel_singular_scales": singular.tolist(),
            "gyro_apparent_scale_per_fit_turn": scales.tolist(),
            "gyro_scale_applied": 1.0,
            "accel_orthogonal_component": accel_orthogonal.tolist(),
            "accel_gyro_frame_difference_deg": float(
                math.degrees(math.acos(np.clip((np.trace(accel_orthogonal @ gr.T) - 1) / 2, -1, 1)))
            )
            if np.linalg.det(accel_orthogonal) > 0
            else None,
            "current_imu_to_palm": rotation.tolist(),
            "note": "Diagnostic fit, not a deployment configuration. Gyro rad/s scale is retained; manual angles only check it.",
        },
        "warnings": warnings,
    }
    # Policy-rate zero-order hold. History is term-major in the actual actor.
    sensor_ns = np.rint(recording.time * 1e9).astype(np.int64)
    ticks_ns = np.arange(0, sensor_ns[-1], 20_000_000, dtype=np.int64)
    ticks = ticks_ns * 1e-9
    indices = np.searchsorted(sensor_ns, ticks_ns, side="right") - 1
    native = np.column_stack(
        (current_gravity[indices], current_gyro[indices], candidate_gravity[indices], candidate_gyro[indices])
    )
    actor = native * np.array([1, -1, 1, -1, 1, -1] * 2)
    return report, np.column_stack((ticks, native, actor))


def markdown_report(report):
    lines = [
        "# Left-hand IMU / policy observation comparison",
        "",
        f"Verdict: **{report['verdict']}**",
        "",
        report["next_action"],
        "",
        report["scope"],
        "",
        "The current path uses the native left MJCF rotation and the existing gravity filter. The candidate adds an offline sensor correction; it is not installed into deployment.",
        "",
        "| Path | Result | Gravity p95, worst segment (deg) | Static gyro p99 (rad/s) | Turn axis / angle errors (deg) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for name in ("current", "candidate"):
        row = report[name]["summary"]
        if "max_gravity_p95_deg" not in row:
            lines.append(f"| {name} | {row['status']} | — | — | — |")
        else:
            lines.append(
                f"| {name} | {row['status']} | {row['max_gravity_p95_deg']:.3f} | {row['max_static_gyro_p99_rad_s']:.6f} | {row['max_turn_axis_error_deg']:.2f} / {row['max_turn_angle_error_deg']:.2f} |"
            )
    lines += [
        "",
        "Reference uncertainty is separate from sensor error. Fit residuals are not independent validation.",
        "",
    ]
    lines += [f"- {warning}" for warning in report["warnings"]]
    lines += [
        "",
        "See report.json for parameters, segment results, provenance and declared training bounds. observations.csv contains native and right-actor IMU terms at 50 Hz, before normalization; joint/action/command histories are not reconstructed.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    template = sub.add_parser("template", help="write a manual protocol with unfilled time windows")
    template.add_argument("output", type=Path)
    template.add_argument("--ekf", action="store_true", help="collect fit-first and held-out EKF trials (37 windows)")
    for command in ("inspect", "analyze"):
        child = sub.add_parser(command)
        child.add_argument("bag", type=Path)
        child.add_argument("--topic", required=True)
        child.add_argument("--clock", choices=("header", "log"), default="header")
        if command == "analyze":
            child.add_argument("--protocol", type=Path, required=True)
            child.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        if args.command == "template":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                yaml.safe_dump(protocol_template(ekf=args.ekf), stream, sort_keys=False)
            print(f"Fill time windows in {args.output}; see docs/imu-policy-check.md for actions and axes.")
            return
        recording = read_bag(args.bag, args.topic, args.clock)
        if args.command == "inspect":
            print(json.dumps(recording.metadata, indent=2, allow_nan=False))
            return
        protocol = yaml.safe_load(args.protocol.read_text())
        report, observations = analyze(recording, protocol)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        (args.output / "report.md").write_text(markdown_report(report))
        with (args.output / "imu.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s"] + [f"{term}_{axis}" for term in ("accel_raw", "gyro_raw") for axis in "xyz"])
            writer.writerows(np.column_stack((recording.time, recording.accel, recording.gyro)))
        with (args.output / "observations.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["time_s"]
                + [
                    f"{frame}_{path}_{term}_{axis}"
                    for frame in ("native_left", "right_actor")
                    for path in ("current", "candidate")
                    for term in ("gravity", "gyro_rad_s")
                    for axis in "xyz"
                ]
            )
            writer.writerows(observations)
        print(f"{report['verdict']}: {report['next_action']}\nReport: {args.output / 'report.md'}")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"walk-imu: {error}\n")


if __name__ == "__main__":
    main()
