"""Initial EKF calibration/tuning from annotated MCAP, with held-out checks."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from .imu_calibration import (
    AXES,
    G,
    Recording,
    angle_deg,
    fit_transforms,
    model_mounting,
    model_rotation,
    read_bag,
    windows,
)
from .imu_ekf import CalibratedEkf, EkfConfig, replay, rotation_and_jacobian, write_replay


def noise_covariance(values, floor_std):
    result = np.cov(values, rowvar=False)
    eigenvalues, axes = np.linalg.eigh(result)
    return (axes * np.maximum(eigenvalues, floor_std**2)) @ axes.T


def estimate_bias_walk(time, gyro, noise):
    """Conservative short-run random-walk estimate, not an Allan/thermal model."""
    blocks = [gyro[(time >= start) & (time < start + 1)].mean(axis=0) for start in np.arange(time[0], time[-1] - 1, 1)]
    if len(blocks) < 20:
        raise ValueError("Use at least 30 seconds of supported fit rest for initial noise/bias tuning")
    rate = 1 / np.median(np.diff(time))
    difference = np.diff(blocks, axis=0)
    variance = np.maximum(0, np.mean(difference**2, axis=0) - 2 * np.diag(noise) / rate)
    return float(np.clip(np.sqrt(1.5 * variance.max()), 1e-5, 0.01))


def fit_ekf_transforms(recording, segments):
    """Use the manufacturer's left IMU mounting for both sensor channels.

    A sphere fit uses gravity magnitude without treating hand-set pose angles as
    exact. Manual poses and turns only diagnose the fixed model rotation.
    Separate affine/gyro fits never replace the manufacturer's mounting.
    """
    _, _, turn_rotation, gyro_bias, scales = fit_transforms(recording, segments)
    static = [(s, i) for s, i in segments if s["kind"] == "static" and s["use"] == "fit"]
    means = np.array([recording.accel[i].mean(axis=0) for _, i in static])
    targets = np.array([AXES[s["up_axis"]] for s, _ in static])
    design = np.column_stack((2 * means, np.ones(len(means))))
    sphere = np.linalg.lstsq(design, np.sum(means**2, axis=1), rcond=None)[0]
    bias = sphere[:3]
    radius_squared = sphere[3] + bias @ bias
    if radius_squared <= 0 or not np.isfinite(radius_squared):
        raise ValueError("Invalid accelerometer sphere fit")
    radius = math.sqrt(radius_squared)
    rotation = model_rotation()
    diagnostics = {
        "model": "manufacturer_rotation_isotropic_accel",
        "mounting": model_mounting(),
        "accel_scale": G / radius,
        "accel_sphere_residual_rms_m_s2": float(np.sqrt(np.mean((np.linalg.norm(means - bias, axis=1) - radius) ** 2))),
        "fit_pose_direction_errors_deg": angle_deg((means - bias) @ rotation.T, targets).tolist(),
        "static_vs_turn_mount_difference_deg": math.degrees(
            math.acos(np.clip((np.trace(rotation @ turn_rotation.T) - 1) / 2, -1, 1))
        ),
        "assumption": "Raw accel and gyro share sensor axes; manual references do not identify axis-specific gains.",
    }
    return rotation * (G / radius), bias, rotation, gyro_bias, scales, diagnostics


def segment_metrics(recording, values, segments, bundle):
    calibrated = CalibratedEkf(bundle)
    accel = (recording.accel - calibrated.accel_bias) @ calibrated.accel_matrix.T
    rows = []
    for segment, index in segments:
        selected = np.isfinite(values[index, 1])
        row = {"name": segment["name"], "kind": segment["kind"], "use": segment["use"]}
        if np.count_nonzero(selected) < max(10, int(0.8 * len(index))):
            row["available"] = False
            rows.append(row)
            continue
        index = index[selected]
        gravity = values[index, 1:4]
        row.update(
            available=True,
            accel_acceptance_fraction=float(values[index, 11].mean()),
            predicted_tilt_std_p95_deg=float(np.percentile(values[index, 10], 95)),
        )
        if segment["kind"] == "static":
            error = angle_deg(gravity, -AXES[segment["up_axis"]])
            row.update(
                gravity_error_p95_deg=float(np.percentile(error, 95)),
                gravity_accel_disagreement_p95_deg=float(np.percentile(angle_deg(gravity, -accel[index]), 95)),
                gravity_jitter_deg=float(np.sqrt(np.mean(angle_deg(gravity, gravity.mean(axis=0)) ** 2))),
                resting=segment.get("resting", False),
                gyro_mean_rad_s=values[index, 7:10].mean(axis=0).tolist(),
                gyro_component_p99_rad_s=float(np.percentile(abs(values[index, 7:10]), 99, axis=0).max()),
            )
        else:
            margin = float(segment.get("reference_margin_s", 1.0))
            start = index[recording.time[index] < segment["start_s"] + margin]
            end = index[recording.time[index] > segment["end_s"] - margin]
            if len(start) < 5 or len(end) < 5:
                raise ValueError(f"Include stationary margins in {segment['name']}")
            reference = -accel[start].mean(axis=0)
            reference /= np.linalg.norm(reference)
            if segment["kind"] == "rotation":
                rotate, _ = rotation_and_jacobian(-AXES[f"+{segment['axis']}"] * math.radians(segment["angle_deg"]))
                row["end_gravity_error_deg"] = float(angle_deg(gravity[-len(end) :].mean(axis=0), rotate @ reference))
                row["end_accel_disagreement_deg"] = float(
                    angle_deg(gravity[-len(end) :].mean(axis=0), -accel[end].mean(axis=0))
                )
            elif segment.get("fixed_orientation", False):
                error = angle_deg(gravity, reference)
                # An independent gyro-only change check catches obvious tilting of
                # the platform. It is not treated as ground-truth filter accuracy.
                gyro = (recording.gyro[index] - calibrated.gyro_bias) @ calibrated.gyro_rotation.T
                direction = reference.copy()
                rotation_peak = 0.0
                for i in range(1, len(index)):
                    rotate, _ = rotation_and_jacobian(
                        -gyro[i] * (recording.time[index[i]] - recording.time[index[i - 1]])
                    )
                    direction = rotate @ direction
                    rotation_peak = max(rotation_peak, float(angle_deg(direction, reference)))
                uncertainty = float(segment.get("relative_tilt_uncertainty_deg", 1.0))
                row.update(
                    fixed_orientation=True,
                    gravity_error_p95_deg=float(np.percentile(error, 95)),
                    gravity_error_max_deg=float(error.max()),
                    reference_uncertainty_deg=uncertainty,
                    gyro_only_tilt_change_deg=rotation_peak,
                    reference_consistent=rotation_peak <= uncertainty + 1.0,
                )
        rows.append(row)
    return rows


def tuning_score(rows, protocol):
    fixed = [row for row in rows if row.get("fixed_orientation") and row.get("reference_consistent")]
    static = [row for row in rows if row["kind"] == "static" and row.get("available")]
    if len(fixed) < 2 or any(not row["available"] for row in rows):
        raise ValueError("Need two valid fit translations on a supported, fixed-orientation platform")
    losses = [row["gravity_error_p95_deg"] ** 2 for row in fixed]
    losses += [row["gravity_jitter_deg"] ** 2 + row["gravity_accel_disagreement_p95_deg"] ** 2 for row in static]
    # A manually requested 90-degree turn is not a measured angle. Stationary
    # endpoint accel supplies gravity without rewarding a biased filter for
    # compensating a human angle error. Nominal errors remain check diagnostics.
    losses += [row["end_accel_disagreement_deg"] ** 2 for row in rows if row["kind"] == "rotation"]
    return float(np.mean(losses))


def tune(recording, protocol, progress=None):
    segments = windows(recording, protocol)
    fit = [(s, i) for s, i in segments if s["use"] == "fit"]
    checks = [(s, i) for s, i in segments if s["use"] == "check"]
    if not checks or max(s["end_s"] for s, _ in fit) >= min(s["start_s"] for s, _ in checks):
        raise ValueError("All fit windows must precede all check windows; collect with walk-imu template --ekf")
    if recording.metadata["clock"] != "header" or recording.metadata["median_rate_hz"] < 50 * (1 - 1e-6):
        raise ValueError("Use sensor header timestamps and at least 50 Hz IMU output")
    initial = [(s, i) for s, i in fit if s["kind"] == "static" and s.get("resting")]
    if not initial or initial[0][0] != fit[0][0]:
        raise ValueError("Begin fit data with a supported stationary window")
    rest = initial[0][1]
    if recording.time[rest[-1]] - recording.time[rest[0]] < 30:
        raise ValueError("The first supported fit rest must last at least 30 seconds")
    am, ab, gr, gb, scales, calibration_diagnostics = fit_ekf_transforms(recording, segments)
    if np.any((scales < 0.5) | (scales > 2)):
        raise ValueError("Gross gyro scale/sign mismatch: fix units or turn labels before tuning EKF")
    static_accel = (recording.accel[rest] - ab) @ am.T
    static_gyro = (recording.gyro[rest] - gb) @ gr.T
    accel_cov = noise_covariance(static_accel, 1e-4)
    gyro_cov = noise_covariance(static_gyro, 1e-5)
    bias_walk = estimate_bias_walk(recording.time[rest], static_gyro, gyro_cov)
    base = {
        "schema_version": 1,
        "hand": "left",
        "frame": "native_left_palm",
        "sensor_frame_id": recording.metadata["frame_id"],
        "sensor_convention": protocol.get("raw_imu_convention", "unverified"),
        "device_serial": protocol.get("device_serial"),
        "sample_rate_hz": float(1 / np.median(np.diff(recording.time[rest]))),
        "calibration": {
            "accel_matrix": am.tolist(),
            "accel_bias_raw": ab.tolist(),
            "gyro_rotation": gr.tolist(),
            "gyro_bias_raw": gb.tolist(),
        },
        "provenance": {
            "recording": recording.metadata,
            "protocol": protocol,
            "gyro_apparent_scale_per_fit_turn": scales.tolist(),
            "calibration_diagnostics": calibration_diagnostics,
            "scope": "Initial manual-data tuning, not verified hardware deployment or an Allan/thermal calibration",
        },
    }
    start = rest[0]
    stop = max(i[-1] for _, i in fit) + 1
    # Strict prefix: no held-out sensor sample, including initialization, enters
    # candidate scoring or noise/calibration estimation.
    prefix = Recording(
        recording.time[start:stop], recording.accel[start:stop], recording.gyro[start:stop], recording.metadata
    )
    fit_indices = [(s, i - start) for s, i in fit]
    candidates = []
    for model_std, hard_gate in ((0.03, 11.345), (0.03, 25.0), (0.15, 11.345), (0.15, 25.0)):
        config = EkfConfig(
            gyro_cov.tolist(),
            accel_cov.tolist(),
            bias_walk_std_rad_s_sqrt_s=bias_walk,
            accel_model_std_m_s2=model_std,
            innovation_hard_nis=hard_gate,
        )
        bundle = {**base, "ekf": asdict(config)}
        values = replay(prefix, bundle)
        metrics = segment_metrics(prefix, values, fit_indices, bundle)
        score = tuning_score(metrics, protocol)
        candidates.append({"score_deg2": score, "ekf": asdict(config), "fit_segments": metrics})
        if progress:
            progress(f"Candidate {len(candidates)}/4: score={score:.6g} deg^2")
    best = min(candidates, key=lambda candidate: candidate["score_deg2"])
    bundle = {**base, "ekf": best["ekf"]}
    remaining = Recording(recording.time[start:], recording.accel[start:], recording.gyro[start:], recording.metadata)
    values = replay(remaining, bundle)
    check_indices = [(s, i - start) for s, i in checks]
    metrics = segment_metrics(remaining, values, check_indices, bundle)
    fixed = [row for row in metrics if row.get("fixed_orientation") and row.get("reference_consistent")]
    coverage = (
        len(fixed) >= 2
        and {s["up_axis"] for s, _ in checks if s["kind"] == "static"} == set(AXES)
        and {(s["axis"], int(np.sign(s["angle_deg"]))) for s, _ in checks if s["kind"] == "rotation"}
        == {(axis, sign) for axis in "xyz" for sign in (-1, 1)}
        and any(row.get("resting") for row in metrics)
    )
    failures = []
    for row in metrics:
        if not row["available"]:
            failures.append(row["name"])
        elif row.get("fixed_orientation"):
            if not row["reference_consistent"] or row["gravity_error_p95_deg"] > row["reference_uncertainty_deg"]:
                failures.append(row["name"])
        elif row["kind"] == "static":
            if row["gravity_error_p95_deg"] > protocol["pose_uncertainty_deg"]:
                failures.append(row["name"])
            if (
                row.get("resting")
                and row["gyro_component_p99_rad_s"] > protocol["training_envelope"]["gyro_component_error_rad_s"]
            ):
                failures.append(row["name"])
        elif row["kind"] == "rotation" and row["end_gravity_error_deg"] > protocol["turn_uncertainty_deg"]:
            failures.append(row["name"])
    report = {
        "status": "inconclusive" if not coverage else "needs_investigation" if failures else "manual_checks_passed",
        "selected_fit_score_deg2": best["score_deg2"],
        "candidates": candidates,
        "check_segments": metrics,
        "failed_check_names": sorted(set(failures)),
        "bias_walk_std_rad_s_sqrt_s": bias_walk,
        "limitations": [
            "Approximate poses/turns do not establish sub-degree absolute accuracy.",
            "Internal covariance is a model prediction, not a measured error bound.",
            "A short stationary run does not identify temperature effects or long-term bias instability.",
            "No held-out values were used to choose parameters. No deployment config was modified.",
        ],
    }
    bundle["initial_validation"] = {"status": report["status"], "failed_check_names": report["failed_check_names"]}
    return bundle, report, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output}")
        recording = read_bag(args.bag, args.topic)
        bundle, report, values = tune(
            recording, yaml.safe_load(args.protocol.read_text()), progress=lambda s: print(s, flush=True)
        )
        args.output.mkdir(parents=True)
        (args.output / "config.yaml").write_text(yaml.safe_dump(bundle, sort_keys=False))
        (args.output / "tuning.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        write_replay(args.output / "gravity.csv", values)
        lines = [
            "# Initial gravity EKF tuning",
            "",
            f"Status: **{report['status']}**",
            "",
            f"Selected fit score: {report['selected_fit_score_deg2']:.6g} deg².",
            "",
            "| Held-out window | Kind | Gravity error (deg) | Accel updates accepted |",
            "| --- | --- | ---: | ---: |",
        ]
        for row in report["check_segments"]:
            error = row.get("gravity_error_p95_deg", row.get("end_gravity_error_deg"))
            text = "—" if error is None else f"{error:.3f}"
            lines.append(f"| {row['name']} | {row['kind']} | {text} | {row.get('accel_acceptance_fraction', 0):.1%} |")
        lines += ["", *[f"- {line}" for line in report["limitations"]], ""]
        (args.output / "report.md").write_text("\n".join(lines))
        print(f"{report['status']}: {args.output / 'config.yaml'}")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"walk-imu-tune: {error}\n")


if __name__ == "__main__":
    main()
