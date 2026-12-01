"""Wuji SDK transport. Device acquisition happens only on explicit live startup."""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from functools import lru_cache
from threading import Lock

import numpy as np

from .imu_ekf import CalibratedEkf, validate_deployment_imu
from .policy import vector


@lru_cache(maxsize=256)
def joint_code_info(code):
    from wuji_sdk import WujiHand2

    return WujiHand2.describe_error(code)


def joint_fault_details(joints):
    faults = []
    for joint in joints:
        code = int(joint.error_code_current)
        if not code:
            continue
        info = joint_code_info(code)
        if info and info.get("severity") == "Warning":
            continue
        name = info.get("name", "Unknown") if info else "Unknown"
        faults.append(f"nid={joint.nid} code=0x{code:04X} {name}")
    return ", ".join(faults)


class WujiHand:
    def __init__(self, stack: ExitStack, policy, serial, imu_bundle=None, prepare_gains=(1.0, 0.05)):
        self.prepare_gains = np.tile(np.asarray(prepare_gains, dtype=float), (20, 1))
        if (
            self.prepare_gains.shape != (20, 2)
            or not np.isfinite(self.prepare_gains).all()
            or np.any(self.prepare_gains[:, 0] <= 0)
            or np.any(self.prepare_gains[:, 1] < 0)
        ):
            raise ValueError("Preparation gains require finite kp > 0 and kd >= 0")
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
        self.zero_torque_active = False
        self.joint_velocity = None
        self.profile_future = None
        self.profile_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hand-profile")
        stack.callback(self.profile_pool.shutdown, wait=True)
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
        stack.callback(self.shutdown)
        end = time.monotonic() + 5
        while self.error is None and time.monotonic() < end:
            with self.lock:
                if len(self.samples) == 3 and (self.imu_filter is None or self.filtered_imu is not None):
                    break
            time.sleep(0.01)
        self.read()
        self._mit_mode()
        self._cap_effort(policy)
        self.zero_torque()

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
            if now - received > 0.05:
                raise TimeoutError(f"Stale Wuji {key} telemetry")
        diagnostics = samples["diagnostics"][1].joints
        if len(diagnostics) != 20:
            raise RuntimeError(f"Joint diagnostics: {len(diagnostics)}/20 joints; NIDs={[j.nid for j in diagnostics]}")
        faults = joint_fault_details(diagnostics)
        if faults:
            raise RuntimeError(f"Joint fault: {faults}")
        if self.enabled and not all(j.status_word.ext_state == 2 for j in diagnostics):
            states = [(j.nid, int(j.status_word.ext_state)) for j in diagnostics if j.status_word.ext_state != 2]
            raise RuntimeError(f"Joints no longer enabled: (NID, state)={states}")
        positions = np.full(20, np.nan)
        velocities = np.full(20, np.nan)
        for joint in samples["joint"][1].joints:
            index = self.hand.nid_to_joint_index(joint.nid)
            if not 0 <= index < 20 or np.isfinite(positions[index]):
                raise ValueError("Invalid or duplicate Wuji joint")
            positions[index] = joint.position
            velocities[index] = getattr(joint, "velocity", np.nan)
        positions = vector(positions, 20)
        self.joint_velocity = velocities.astype(np.float32) if np.isfinite(velocities).all() else None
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

    def _mit_mode(self):
        from wuji_sdk import ControlMode

        if self.hand.online_joints_count().get() != 20:
            raise RuntimeError("All 20 joints must be online")
        self.hand.control_mode().set(ControlMode.MitV2)
        if self.hand.control_mode().get() != ControlMode.MitV2:
            raise RuntimeError("MIT V2 physical-unit control is required")

    def _set_gains(self, gains):
        self.hand.mit_params().set([(float(kp), float(kd)) for kp, kd in gains])
        readback = self.hand.mit_params().get()
        if len(readback) != 20 or any(g is None for g in readback):
            raise RuntimeError("Missing MIT V2 gain readback")
        measured = np.array([(g.kp, g.kd) for g in readback])
        if not np.allclose(measured, gains, rtol=1e-4, atol=1e-6):
            raise RuntimeError("MIT V2 gain readback differs")
        self.active_gains = np.asarray(gains).copy()

    def _no_feedforward(self):
        from wuji_sdk import FeedForwardMode

        self.hand.set_constant(FeedForwardMode.Off)
        self.hand.set_position_table(False)

    def _cap_effort(self, policy):
        # Never raise an existing device effort limit.
        caps = np.minimum(vector(self.hand.effort_limit().get(), 20), policy.effort)
        if (caps <= 0).any():
            raise ValueError("Expected positive device effort limits")
        self.hand.effort_limit().set(caps.tolist())
        if not np.allclose(vector(self.hand.effort_limit().get(), 20), caps, rtol=1e-4, atol=1e-6):
            raise RuntimeError("Device effort limit readback differs")
        self.active_effort_caps = caps.copy()

    def _start_motors(self):
        started = time.monotonic()
        self.hand.enable()
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            with self.lock:
                received, frame = self.samples["diagnostics"]
                joints = frame.joints
            faults = joint_fault_details(joints)
            if faults:
                raise RuntimeError(f"Joint fault during enable: {faults}")
            if received >= started and len(joints) == 20 and all(j.status_word.ext_state == 2 for j in joints):
                break
            time.sleep(0.005)
        else:
            raise TimeoutError("Waiting for all joints to enable")
        self.enabled = True

    def zero_torque(self):
        # Disable first: a failed mode/gain/FF RPC must leave the motors off.
        self.disable()
        self._mit_mode()
        self._set_gains(np.zeros((20, 2)))
        self._no_feedforward()
        # Match the proven bench sequence: clear gains before publishing q=0.
        self.publisher.send([self.command(0.0, 0.0, 0.0) for _ in range(20)])
        self._start_motors()
        self.zero_torque_active = True

    def send_zero(self):
        if not self.enabled or not self.zero_torque_active:
            raise RuntimeError("Zero command requested outside zero_torque")
        self.publisher.send([self.command(0.0, 0.0, 0.0) for _ in range(20)])

    def enable(self, policy):
        self.disable()
        self._mit_mode()
        self._cap_effort(policy)
        positions, _, _ = self.read()
        self._no_feedforward()
        self._set_gains(self.prepare_gains)
        self.publisher.send([self.command(float(q), 0.0, 0.0) for q in positions])
        self._start_motors()

    def activate_policy(self, policy, positions):
        if not self.enabled or self.zero_torque_active:
            raise RuntimeError("Prepare the hand before activating policy gains")
        # Seed measured q before increasing stiffness; the output filter starts here.
        self.send(positions)
        self._set_gains(policy.gains)

    def begin_policy_transition(self, policy, positions):
        if not self.enabled or self.zero_torque_active or self.profile_future is not None:
            raise RuntimeError("Cannot start a second or inactive policy transition")
        self.send(positions)

        def configure():
            caps = getattr(self, "active_effort_caps", None)
            if caps is None or np.any(caps > policy.effort):
                self._cap_effort(policy)
            self._set_gains(policy.gains)

        self.profile_future = self.profile_pool.submit(configure)

    def policy_transition_done(self):
        if self.profile_future is None:
            return True
        if not self.profile_future.done():
            return False
        self.profile_future.result()
        self.profile_future = None
        return True

    def send(self, targets):
        if not self.enabled or self.zero_torque_active:
            raise RuntimeError("Position command requested outside active control")
        self.publisher.send([self.command(float(q), 0.0, 0.0) for q in vector(targets, 20)])

    def disable(self):
        try:
            self.hand.disable()
        finally:
            self.enabled = False
            self.zero_torque_active = False
            future = getattr(self, "profile_future", None)
            self.profile_future = None
            if future is not None:
                future.cancel()
                # Finish the pending write before zero_torque/shutdown clear gains.
                with suppress(Exception):
                    future.result()
        if self.imu_filter is None:
            self.gravity = self.last_imu = None

    def shutdown(self):
        try:
            self.disable()
        finally:
            # Like the proven bench cleanup, leave no active PD gains behind.
            self._set_gains(np.zeros((20, 2)))


class DryHand:
    def __init__(self, policy, prepare_gains=(1.0, 0.05)):
        self.q = np.zeros(20, dtype=np.float32).clip(policy.lower, policy.upper)
        self.enabled = False
        self.sent = 0
        self.zero_sent = 0
        self.joint_velocity = np.zeros(20, dtype=np.float32)
        self.pending_policy = None
        self.prepare_gains = np.tile(prepare_gains, (20, 1))
        # In the settled stance V is level, so gravity in palm is R_offset * -Z.
        w, x, y, z = policy.config["stance_frame_offset_wxyz"]
        self.gravity = np.array([-2 * (x * z + w * y), -2 * (y * z - w * x), 2 * (x * x + y * y) - 1])
        self.zero_torque()

    def read(self):
        return self.q.copy(), self.gravity, np.zeros(3)

    def enable(self, policy):
        self.enabled = True
        self.zero_torque_active = False
        self.gains = self.prepare_gains.copy()

    def activate_policy(self, policy, positions):
        if not self.enabled or self.zero_torque_active:
            raise RuntimeError("Prepare the hand before activating policy gains")
        self.gains = policy.gains.copy()

    def begin_policy_transition(self, policy, positions):
        if not self.enabled or self.zero_torque_active or self.pending_policy is not None:
            raise RuntimeError("Cannot start a second or inactive policy transition")
        self.pending_policy = policy

    def policy_transition_done(self):
        if self.pending_policy is not None:
            self.gains = self.pending_policy.gains.copy()
            self.pending_policy = None
        return True

    def zero_torque(self):
        self.enabled = True
        self.zero_torque_active = True
        self.gains = np.zeros((20, 2))
        self.pending_policy = None
        self.joint_velocity = np.zeros(20, dtype=np.float32)

    def send_zero(self):
        if not self.enabled or not self.zero_torque_active:
            raise RuntimeError("Zero command requested outside zero_torque")
        self.zero_sent += 1

    def send(self, targets):
        if not self.enabled or self.zero_torque_active:
            raise RuntimeError("Position command requested outside active control")
        target = vector(targets, 20).copy()
        self.joint_velocity = (target - self.q) / 0.005
        self.q = target
        self.sent += 1

    def disable(self):
        self.enabled = False
        self.zero_torque_active = False
        self.gains = np.zeros((20, 2))
        self.pending_policy = None
