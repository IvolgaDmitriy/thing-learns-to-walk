"""Wuji SDK transport. Device acquisition happens only on explicit live startup."""

import time
from collections import deque
from contextlib import ExitStack
from threading import Lock

import numpy as np

from .imu_ekf import CalibratedEkf, validate_deployment_imu
from .policy import vector


class WujiHand:
    def __init__(self, stack: ExitStack, policy, serial, imu_bundle=None):
        if imu_bundle is not None:
            validate_deployment_imu(imu_bundle, policy.config, serial)
        elif policy.config["hand"] == "left":
            raise ValueError("Live left-hand deployment requires a calibrated gravity EKF")
        from wuji_sdk import JointCommand, SdkManager, WujiHand2

        manager = SdkManager.instance()
        stack.callback(manager.disconnect_all)
        hand = manager.connect(sn=serial, device_name="walk")
        if not isinstance(hand, WujiHand2) or hand.serial_number != serial:
            raise ValueError("Expected the specified Wuji Hand 2")
        if hand.handedness().get() != policy.config["hand"]:
            raise ValueError("Hand side differs from exported policy")
        self.hand = hand
        self.command = JointCommand
        self.rotation = np.asarray(policy.config["imu_to_palm"])
        self.lock = Lock()
        self.samples = {}
        self.error = None
        self.gravity = None
        self.last_imu = None
        self.imu_filter = CalibratedEkf(imu_bundle) if imu_bundle is not None else None
        self.filtered_imu = None
        self.imu_origin_us = None
        self.imu_periods = deque(maxlen=100)
        self.previous_imu_us = None
        self.enabled = False
        hand.disable()
        for key, topic in (
            ("joint", hand.joint_states()),
            ("imu", hand.imu()),
            ("diagnostics", hand.joint_diagnostics()),
        ):

            def receive(frame, key=key):
                self.receive(key, frame)

            sub = topic.subscribe_with_callback(receive, on_error=self.subscription_error)
            stack.callback(sub.close)
        self.publisher = hand.joint_command().publish()
        stack.callback(self.publisher.close)
        stack.callback(self.disable)
        end = time.monotonic() + 5
        while self.error is None and time.monotonic() < end:
            with self.lock:
                if len(self.samples) == 3 and (self.imu_filter is None or self.filtered_imu is not None):
                    break
            time.sleep(0.01)
        self.read()

    def receive(self, key, frame):
        with self.lock:
            try:
                if key == "imu" and self.imu_filter is not None:
                    stamp = int(frame.header.timestamp_us)
                    if stamp <= 0:
                        raise ValueError("IMU sensor timestamp must be positive")
                    if self.imu_origin_us is None:
                        self.imu_origin_us = stamp
                    if self.previous_imu_us is not None:
                        self.imu_periods.append((stamp - self.previous_imu_us) * 1e-6)
                    self.previous_imu_us = stamp
                    if len(self.imu_periods) == self.imu_periods.maxlen:
                        rate = 1 / np.median(self.imu_periods)
                        if not 0.8 <= rate / self.imu_filter.bundle["sample_rate_hz"] <= 1.2:
                            raise ValueError("Live IMU rate differs from the calibrated rate by more than 20%")
                    a, w = frame.linear_acceleration, frame.angular_velocity
                    gravity, _, gyro = self.imu_filter.update(
                        (stamp - self.imu_origin_us) * 1e-6, [a.x, a.y, a.z], [w.x, w.y, w.z]
                    )
                    if gravity is not None:
                        self.filtered_imu = gravity.copy(), gyro.copy()
                self.samples[key] = (time.monotonic(), frame)
            except Exception as error:
                self.error = error

    def subscription_error(self, error):
        self.error = error

    def read(self):
        with self.lock:
            samples = self.samples.copy()
            filtered = self.filtered_imu
        now = time.monotonic()
        if self.error is not None:
            raise ConnectionError(str(self.error))
        if set(samples) != {"joint", "imu", "diagnostics"}:
            raise TimeoutError("Missing Wuji telemetry")
        for key, (received, _) in samples.items():
            if now - received > (0.5 if key == "diagnostics" else 0.1):
                raise TimeoutError(f"Stale Wuji {key} telemetry")
        diagnostics = samples["diagnostics"][1].joints
        if len(diagnostics) != 20 or any(j.error_code_current for j in diagnostics):
            raise RuntimeError("Joint fault or offline joint")
        if self.enabled and not all(j.status_word.ext_state == 2 for j in diagnostics):
            raise RuntimeError("One or more joints failed to stay enabled")
        positions = np.full(20, np.nan)
        for joint in samples["joint"][1].joints:
            index = self.hand.nid_to_joint_index(joint.nid)
            if not 0 <= index < 20 or np.isfinite(positions[index]):
                raise ValueError("Invalid or duplicate Wuji joint")
            positions[index] = joint.position
        positions = vector(positions, 20)
        if self.imu_filter is not None:
            if filtered is None:
                raise TimeoutError("Waiting for stationary gravity EKF initialization")
            return positions, filtered[0].copy(), filtered[1].copy()
        frame = samples["imu"][1]
        timestamp = frame.header.timestamp_us * 1e-6
        accel, gyro = (
            self.rotation @ vector((v.x, v.y, v.z), 3) for v in (frame.linear_acceleration, frame.angular_velocity)
        )
        if timestamp != self.last_imu:
            magnitude = np.linalg.norm(accel)
            if self.gravity is None:
                if not 8 < magnitude < 12:
                    raise ValueError("Initialize gravity with the palm stationary")
                self.gravity = -accel / magnitude
            else:
                dt = timestamp - self.last_imu
                if not 0 < dt <= 0.1:
                    raise ValueError("Discontinuous IMU timestamps")
                self.gravity += dt * np.cross(self.gravity, gyro)
                if 8 < magnitude < 12:
                    self.gravity += min(1.0, dt / 0.5) * (-accel / magnitude - self.gravity)
                self.gravity /= np.linalg.norm(self.gravity)
            self.last_imu = timestamp
        return positions, self.gravity.copy(), gyro

    def enable(self, policy):
        from wuji_sdk import ControlMode

        if self.hand.online_joints_count().get() != 20:
            raise RuntimeError("All 20 joints must be online")
        self.hand.control_mode().set(ControlMode.MitV2)
        if self.hand.control_mode().get() != ControlMode.MitV2:
            raise RuntimeError("MIT V2 physical-unit control is required")
        gains = self.hand.mit_params().get()
        if len(gains) != 20 or any(
            g is None or not np.isfinite([g.kp, g.kd]).all() or g.kp <= 0 or g.kd < 0 for g in gains
        ):
            raise ValueError("Invalid device MIT gains")
        # Retain commissioned gains and never raise an existing device effort limit.
        caps = np.minimum(vector(self.hand.effort_limit().get(), 20), policy.effort)
        if (caps <= 0).any():
            raise ValueError("Expected positive device effort limits")
        self.hand.effort_limit().set(caps.tolist())
        if not np.allclose(vector(self.hand.effort_limit().get(), 20), caps, rtol=1e-4, atol=1e-6):
            raise RuntimeError("Device effort limit readback differs")
        self.hand.enable()
        if self.imu_filter is None:
            self.gravity = self.last_imu = None
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            with self.lock:
                joints = self.samples["diagnostics"][1].joints
            if len(joints) == 20 and all(j.status_word.ext_state == 2 for j in joints):
                break
            if any(j.error_code_current for j in joints):
                raise RuntimeError("Joint fault during enable")
            time.sleep(0.005)
        else:
            raise TimeoutError("Waiting for all joints to enable")
        self.enabled = True

    def send(self, targets):
        self.publisher.send([self.command(float(q), 0.0, 0.0) for q in vector(targets, 20)])

    def disable(self):
        self.hand.disable()
        self.enabled = False
        if self.imu_filter is None:
            self.gravity = self.last_imu = None


class DryHand:
    def __init__(self, policy):
        self.q = np.zeros(20, dtype=np.float32).clip(policy.lower, policy.upper)
        self.enabled = False
        self.sent = 0
        # In the settled stance V is level, so gravity in palm is R_offset * -Z.
        w, x, y, z = policy.config["stance_frame_offset_wxyz"]
        self.gravity = np.array([-2 * (x * z + w * y), -2 * (y * z - w * x), 2 * (x * x + y * y) - 1])

    def read(self):
        return self.q.copy(), self.gravity, np.zeros(3)

    def enable(self, policy):
        self.enabled = True

    def send(self, targets):
        if not self.enabled:
            raise RuntimeError("Attempt to command a passive hand")
        self.q = vector(targets, 20).copy()
        self.sent += 1

    def disable(self):
        self.enabled = False
