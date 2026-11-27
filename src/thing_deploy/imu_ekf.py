"""Causal six-state gravity/bias EKF, independent of ROS and hardware drivers."""

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from .imu_calibration import G, read_bag


def vector(value):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Expected three finite IMU values")
    return result


def covariance(value):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3, 3) or not np.isfinite(result).all() or not np.allclose(result, result.T, atol=1e-12):
        raise ValueError("Expected a finite symmetric 3x3 covariance")
    if np.linalg.eigvalsh(result).min() <= 0:
        raise ValueError("Noise covariance must be positive definite")
    return result


def skew(value):
    x, y, z = value
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rotation_and_jacobian(phi):
    """SO(3) exponential and right Jacobian, including the small-angle limit."""
    angle = np.linalg.norm(phi)
    cross = skew(phi)
    if angle < 1e-5:
        a = 1 - angle**2 / 6
        b = 0.5 - angle**2 / 24
        c = 1 / 6 - angle**2 / 120
    else:
        a = math.sin(angle) / angle
        b = (1 - math.cos(angle)) / angle**2
        c = (angle - math.sin(angle)) / angle**3
    return np.eye(3) + a * cross + b * cross @ cross, np.eye(3) - b * cross + c * cross @ cross


@dataclass
class EkfConfig:
    gyro_noise_cov: list
    accel_noise_cov: list
    bias_walk_std_rad_s_sqrt_s: float = 0.0001
    accel_model_std_m_s2: float = 0.05
    innovation_soft_nis: float = 7.815
    innovation_hard_nis: float = 25.0
    init_seconds: float = 1.0
    init_tilt_std_deg: float = 0.5
    init_bias_std_rad_s: float = 0.005
    init_gyro_max_rad_s: float = 0.05
    init_accel_std_max_m_s2: float = 0.15
    max_gap_s: float = 0.1

    def __post_init__(self):
        covariance(self.gyro_noise_cov)
        covariance(self.accel_noise_cov)
        for name, value in asdict(self).items():
            if name not in ("gyro_noise_cov", "accel_noise_cov") and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if self.innovation_soft_nis >= self.innovation_hard_nis:
            raise ValueError("Innovation hard gate must exceed the soft threshold")


class GravityEkf:
    """State = [unit downward gravity in native palm, residual gyro bias].

    Input acceleration is specific force in m/s^2, angular rate is rad/s in the
    same right-handed palm frame. Initial samples MUST be stationary. Prediction
    uses Exp(-(omega-bias)*dt). Correction uses f = -G*gravity + disturbance.
    Accelerometer NIS gates/inflates the correction; it cannot resolve arbitrary
    sustained translational acceleration. No future samples enter an update.
    """

    def __init__(self, config: EkfConfig):
        self.config = config
        self.gyro_cov = covariance(config.gyro_noise_cov)
        self.accel_cov = covariance(config.accel_noise_cov) + np.eye(3) * config.accel_model_std_m_s2**2
        self.gravity = None
        self.bias = np.zeros(3)
        self.P = np.zeros((6, 6))
        self.last_time = None
        self.initial = []
        self.accepted = False
        self.nis = None

    def update(self, timestamp, accel, gyro):
        accel, gyro = vector(accel), vector(gyro)
        if not math.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        dt = None if self.last_time is None else timestamp - self.last_time
        if dt is not None and not 0 < dt <= self.config.max_gap_s:
            raise ValueError("Discontinuous IMU timestamps; restart the EKF while stationary")
        self.last_time = timestamp
        if self.gravity is None:
            self._initialize(timestamp, accel, gyro)
            return None if self.gravity is None else self.gravity.copy()

        angular_rate = gyro - self.bias
        rotate, right_jacobian = rotation_and_jacobian(-angular_rate * dt)
        derivative = -rotate @ skew(self.gravity) @ right_jacobian * dt
        transition = np.eye(6)
        transition[:3, :3] = rotate
        transition[:3, 3:] = derivative
        process = np.zeros((6, 6))
        # Measured sample variance, rather than continuous-time gyro noise density.
        process[:3, :3] = derivative @ self.gyro_cov @ derivative.T
        process[3:, 3:] = np.eye(3) * self.config.bias_walk_std_rad_s_sqrt_s**2 * dt
        self.gravity = rotate @ self.gravity
        self.P = transition @ self.P @ transition.T + process

        innovation = accel + G * self.gravity
        observation = np.zeros((3, 6))
        observation[:, :3] = -G * np.eye(3)
        residual_cov = observation @ self.P @ observation.T + self.accel_cov
        self.nis = float(innovation @ np.linalg.solve(residual_cov, innovation))
        self.accepted = self.nis <= self.config.innovation_hard_nis
        if self.accepted:
            noise = self.accel_cov * max(1.0, self.nis / self.config.innovation_soft_nis)
            residual_cov = observation @ self.P @ observation.T + noise
            gain = np.linalg.solve(residual_cov, observation @ self.P).T
            correction = gain @ innovation
            self.gravity += correction[:3]
            self.bias += correction[3:]
            residual = np.eye(6) - gain @ observation
            # Joseph form preserves positive semidefiniteness during long runs.
            self.P = residual @ self.P @ residual.T + gain @ noise @ gain.T
        self._normalize()
        return self.gravity.copy()

    def _initialize(self, timestamp, accel, gyro):
        if np.linalg.norm(gyro) > self.config.init_gyro_max_rad_s or not 0.8 * G < np.linalg.norm(accel) < 1.2 * G:
            self.initial.clear()
            return
        self.initial.append((timestamp, accel.copy(), gyro.copy()))
        if timestamp - self.initial[0][0] < self.config.init_seconds:
            return
        accelerations = np.array([row[1] for row in self.initial])
        if accelerations.std(axis=0).max() > self.config.init_accel_std_max_m_s2:
            self.initial.clear()
            return
        mean = accelerations.mean(axis=0)
        self.gravity = -mean / np.linalg.norm(mean)
        # Zero-rate observation is valid only under the explicit stationary start.
        self.bias = np.mean([row[2] for row in self.initial], axis=0)
        self.P[:3, :3] = np.eye(3) * math.radians(self.config.init_tilt_std_deg) ** 2
        self.P[3:, 3:] = np.eye(3) * self.config.init_bias_std_rad_s**2
        self.initial.clear()
        self._normalize()

    def _normalize(self):
        norm = np.linalg.norm(self.gravity)
        if norm < 1e-12 or not math.isfinite(norm):
            raise ValueError("Invalid EKF gravity estimate")
        self.gravity /= norm
        projection = np.eye(6)
        projection[:3, :3] = (np.eye(3) - np.outer(self.gravity, self.gravity)) / norm
        self.P = projection @ self.P @ projection.T
        self.P = (self.P + self.P.T) / 2

    @property
    def tilt_std_deg(self):
        return math.degrees(math.sqrt(max(0.0, np.trace(self.P[:3, :3]))))


class CalibratedEkf:
    """The same checked sensor boundary for offline replay and live viewing."""

    def __init__(self, bundle):
        if (
            bundle.get("schema_version") != 1
            or bundle.get("hand") != "left"
            or bundle.get("frame") != "native_left_palm"
        ):
            raise ValueError("Expected a left-hand EKF bundle in native palm coordinates")
        self.bundle = bundle
        if (
            not isinstance(bundle.get("sensor_frame_id"), str)
            or not 0 < float(bundle.get("sample_rate_hz", 0)) < math.inf
        ):
            raise ValueError("Expected sensor frame_id and a positive finite sample rate")
        cal = bundle["calibration"]
        self.accel_matrix = np.asarray(cal["accel_matrix"], dtype=float)
        self.gyro_rotation = np.asarray(cal["gyro_rotation"], dtype=float)
        for matrix in (self.accel_matrix, self.gyro_rotation):
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
                raise ValueError("Invalid sensor-to-palm matrix")
        if (
            not np.allclose(self.gyro_rotation.T @ self.gyro_rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(self.gyro_rotation) < 0
        ):
            raise ValueError("Gyro mounting must be a proper rotation, before left-to-right reflection")
        self.accel_bias = vector(cal["accel_bias_raw"])
        self.gyro_bias = vector(cal["gyro_bias_raw"])
        self.ekf = GravityEkf(EkfConfig(**bundle["ekf"]))

    def update(self, timestamp, accel, gyro):
        acceleration = self.accel_matrix @ (vector(accel) - self.accel_bias)
        angular_rate = self.gyro_rotation @ (vector(gyro) - self.gyro_bias)
        gravity = self.ekf.update(timestamp, acceleration, angular_rate)
        return gravity, acceleration, angular_rate - self.ekf.bias


def load_bundle(path):
    bundle = yaml.safe_load(path.read_text())
    CalibratedEkf(bundle)
    return bundle


def validate_deployment_imu(bundle, policy_config, serial=None):
    """Check the calibrated sensor boundary against a verified exported policy."""
    calibrated = CalibratedEkf(bundle)
    if policy_config["hand"] != bundle["hand"]:
        raise ValueError("EKF calibration hand differs from the exported policy")
    if bundle.get("sensor_convention") != "wuji_sdk_native":
        raise ValueError("Deployment EKF requires native SDK sensor axes and units")
    if serial is not None and bundle.get("device_serial") not in (None, serial):
        raise ValueError("EKF calibration belongs to a different device serial")
    rotation = np.asarray(policy_config["imu_to_palm"], dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(calibrated.gyro_rotation, rotation, atol=1e-6, rtol=0):
        raise ValueError("EKF sensor mounting differs from the exported manufacturer IMU frame")
    # Only an isotropic positive gain may accompany the fixed mounting.
    scale = np.trace(calibrated.accel_matrix @ rotation.T) / 3
    if scale <= 0 or not np.allclose(calibrated.accel_matrix, scale * rotation, atol=1e-6, rtol=0):
        raise ValueError("EKF accel calibration must retain the exported manufacturer IMU frame")
    if bundle["sample_rate_hz"] < 1 / policy_config["period_s"]:
        raise ValueError("EKF sensor rate is below the policy rate")


def check_recording(recording, bundle):
    if recording.metadata["clock"] != "header":
        raise ValueError("EKF tuning/replay requires header timestamps, not recorder time")
    if recording.metadata["frame_id"] != bundle["sensor_frame_id"]:
        raise ValueError("Recording frame_id differs from the tuned sensor frame")
    if recording.metadata["nonincreasing_timestamps"] or recording.metadata["max_gap_s"] > bundle["ekf"]["max_gap_s"]:
        raise ValueError("Discontinuous IMU recording")
    if not 0.8 <= recording.metadata["median_rate_hz"] / bundle["sample_rate_hz"] <= 1.2:
        raise ValueError("IMU sample rate differs from the tuned rate by more than 20%")


def replay(recording, bundle):
    check_recording(recording, bundle)
    estimator = CalibratedEkf(bundle)
    # t, native gravity, right-actor gravity, unbiased native gyro, tilt sigma,
    # accepted accelerometer correction, raw innovation NIS.
    values = np.full((len(recording.time), 13), np.nan)
    values[:, 0] = recording.time
    for index, timestamp in enumerate(recording.time):
        gravity, _, gyro = estimator.update(timestamp, recording.accel[index], recording.gyro[index])
        if gravity is not None:
            values[index, 1:4] = gravity
            values[index, 4:7] = gravity * [1, -1, 1]
            values[index, 7:10] = gyro
            values[index, 10:] = estimator.ekf.tilt_std_deg, float(estimator.ekf.accepted), estimator.ekf.nis or 0.0
    if not np.isfinite(values[:, 1]).any():
        raise ValueError("EKF did not initialize: begin with a supported stationary interval")
    return values


CSV_HEADER = (
    ["time_s"]
    + [f"gravity_left_{axis}" for axis in "xyz"]
    + [f"gravity_actor_{axis}" for axis in "xyz"]
    + [f"gyro_left_rad_s_{axis}" for axis in "xyz"]
    + ["tilt_std_deg", "accel_update_accepted", "innovation_nis"]
)


def write_replay(path, values):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_HEADER)
        writer.writerows(values)


def main():
    parser = argparse.ArgumentParser(description="Replay the causal gravity EKF on a ROS 2 MCAP bag")
    parser.add_argument("config", type=Path)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--topic", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    try:
        bundle = load_bundle(args.config)
        recording = read_bag(args.bag, args.topic)
        values = replay(recording, bundle)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_replay(args.output, values)
        print(f"Filtered {len(values)} samples; native left and raw right-actor gravity: {args.output}")
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"walk-imu-ekf: {error}\n")


if __name__ == "__main__":
    main()
