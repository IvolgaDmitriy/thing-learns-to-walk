"""Execute Wuji Hand 2 policy bundles using a DualShock 4 or a finite dry run."""

import argparse
import math
import signal
import time
from contextlib import ExitStack
from enum import StrEnum
from pathlib import Path

import numpy as np

from .gamepad import Gamepad, Input
from .hand import DryHand, WujiHand
from .imu_ekf import load_bundle, validate_deployment_imu
from .policy import load_policy


class State(StrEnum):
    ZERO_TORQUE = "zero_torque"
    PREPARE = "prepare"
    READY = "ready"
    POLICY = "policy"
    SWITCH = "switch"


class Controller:
    def __init__(self, policies, hand):
        self.policies = policies
        self.hand = hand
        self.index = 0
        self.state = State.ZERO_TORQUE
        self.steps = 0
        self.phase = 0
        self.pending_index = None
        self.transition_index = None

    @property
    def policy(self):
        return self.policies[self.index]

    def find_policy(self, task):
        for offset in range(1, len(self.policies) + 1):
            candidate = (self.index + offset) % len(self.policies)
            if self.policies[candidate].task == task:
                return candidate
        return None

    def request_policy(self, task):
        if self.policy.task == task:
            return
        candidate = self.find_policy(task)
        if candidate is None or candidate == self.index:
            return
        source, target = self.policy, self.policies[candidate]
        fields = ("hand", "joint_order", "period_s", "drive_period_s", "cutoff_hz", "imu_to_palm")
        compatible = all(np.array_equal(source.config[key], target.config[key]) for key in fields)
        compatible &= all(
            np.array_equal(getattr(source, key), getattr(target, key)) for key in ("lower", "upper", "speed", "effort")
        )
        if not compatible:
            print(f"{source.task} -> {target.task} rejected: physical control profiles differ", flush=True)
            return
        self.pending_index = candidate

    def tick(self, controls):
        event = controls.event
        selection = {"previous": "WujiHand2-GetUp", "next": "WujiHand2-Flat", "dance": "WujiHand2-Dance"}
        if event == "stop":
            self.pending_index = None
            self.transition_index = None
            if self.state != State.ZERO_TORQUE:
                self.hand.zero_torque()
            self.state = State.ZERO_TORQUE
            self.hand.read()
            self.hand.send_zero()
            return
        if self.state == State.ZERO_TORQUE:
            if event in selection:
                candidate = self.find_policy(selection[event])
                if candidate is not None:
                    self.index = candidate
                elif event in ("previous", "next"):
                    self.index = (self.index + (1 if event == "next" else -1)) % len(self.policies)
            if event != "prepare":
                self.hand.read()
                self.hand.send_zero()
                return

        policy = self.policy
        q, gravity, gyro = self.hand.read()
        dt = policy.config["drive_period_s"]
        if self.state == State.SWITCH:
            if self.phase == 0 and self.hand.policy_transition_done():
                self.index = self.transition_index
                self.transition_index = None
                policy = self.policy
                policy.reset(self.output)
                self.state = State.POLICY
                event = ""
            else:
                self.phase = (self.phase + 1) % round(policy.config["period_s"] / dt)
                self.hand.send(self.output)
                return
        if self.state == State.ZERO_TORQUE:
            if (q < policy.lower).any() or (q > policy.upper).any():
                raise ValueError("Measured pose outside policy joint limits")
            self.hand.enable(policy)
            q, _, _ = self.hand.read()
            if (q < policy.lower).any() or (q > policy.upper).any():
                raise ValueError("Enabled pose outside policy joint limits")
            self.output = q.copy()
            self.state = State.PREPARE if policy.requires_nominal_start else State.READY
            self.prepare_ticks = 0

        if self.state == State.PREPARE:
            self.prepare_ticks += 1
            self.output += (policy.prepare_target - self.output).clip(-dt * policy.speed, dt * policy.speed)
            if (
                np.allclose(self.output, policy.prepare_target, atol=1e-5)
                and np.max(np.abs(q - policy.prepare_target)) < 0.12
            ):
                self.state = State.READY
            elif self.prepare_ticks * dt > 5:
                raise TimeoutError("Hand did not reach the policy starting pose")
        elif self.state == State.READY and event == "run":
            if policy.requires_nominal_start and np.max(np.abs(q - policy.prepare_target)) >= 0.12:
                raise ValueError("Measured hand moved outside the ready pose")
            seed = self.output.copy() if policy.needs_joint_velocity else q.copy()
            if policy.needs_joint_velocity and self.hand.joint_velocity is None:
                raise ValueError("Dance requires measured joint velocities")
            policy.reset(seed)
            self.hand.activate_policy(policy, seed)
            self.output = seed
            self.phase = 0
            self.state = State.POLICY

        if self.state == State.POLICY:
            if event in selection:
                self.request_policy(selection[event])
            if self.phase == 0:
                if self.pending_index is not None:
                    target = self.policies[self.pending_index]
                    if target.needs_joint_velocity and self.hand.joint_velocity is None:
                        raise ValueError("Dance requires measured joint velocities")
                    if not np.array_equal(policy.gains, target.gains):
                        self.hand.begin_policy_transition(target, self.output)
                        self.transition_index = self.pending_index
                        self.pending_index = None
                        self.state = State.SWITCH
                        self.phase = (self.phase + 1) % round(policy.config["period_s"] / dt)
                        self.hand.send(self.output)
                        return
                    self.index = self.pending_index
                    self.pending_index = None
                    policy = self.policy
                    policy.reset(self.output)
                    # Keep the filtered command and existing PD preload intact.
                if policy.needs_joint_velocity:
                    policy.step(q, gravity, gyro, controls.sticks, joint_velocities=self.hand.joint_velocity)
                else:
                    policy.step(q, gravity, gyro, controls.sticks)
                self.steps += 1
            self.phase = (self.phase + 1) % round(policy.config["period_s"] / dt)
            alpha = -math.expm1(-2 * math.pi * policy.config["cutoff_hz"] * dt)
            self.output += (alpha * (policy.target - self.output)).clip(-dt * policy.speed, dt * policy.speed)
        self.hand.send(self.output.clip(policy.lower, policy.upper))


def shutdown(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "configs",
        type=Path,
        nargs="+",
        metavar="CONFIG.yaml",
        help="ordered policy slots (D-pad left/right in zero_torque)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="scripted inputs and mock hand")
    mode.add_argument("--serial", help="enable live mode for this specific Wuji Hand 2")
    parser.add_argument("--imu-config", type=Path, help="calibrated gravity EKF bundle; required for a live left hand")
    parser.add_argument("--prepare-kp", type=float, default=1.0, help="preparation/hold stiffness in N*m/rad")
    parser.add_argument("--prepare-kd", type=float, default=0.05, help="preparation/hold damping in N*m*s/rad")
    parser.add_argument("--joystick", type=Path, help="Linux joydev path (live default: /dev/input/js0)")
    parser.add_argument("--steps", type=int, help="number of policy steps in scripted dry run (default 100)")
    args = parser.parse_args()
    if args.steps is not None and (args.steps < 1 or not args.dry_run or args.joystick):
        parser.error("--steps requires scripted --dry-run and a positive count")
    if (
        not math.isfinite(args.prepare_kp)
        or not math.isfinite(args.prepare_kd)
        or args.prepare_kp <= 0
        or args.prepare_kd < 0
    ):
        parser.error("Preparation gains require finite kp > 0 and kd >= 0")
    policies = [load_policy(config) for config in args.configs]
    if len({p.config["hand"] for p in policies}) != 1:
        parser.error("All policy slots must target the same physical hand")
    imu_bundle = load_bundle(args.imu_config) if args.imu_config else None
    if args.serial and policies[0].config["hand"] == "left" and imu_bundle is None:
        parser.error("Live left-hand deployment requires --imu-config from walk-imu-tune")
    if imu_bundle is not None:
        for policy in policies:
            validate_deployment_imu(imu_bundle, policy.config, args.serial)
    scripted = args.dry_run and args.joystick is None
    with ExitStack() as stack:
        if not scripted:
            previous = signal.signal(signal.SIGTERM, shutdown)
            stack.callback(signal.signal, signal.SIGTERM, previous)
            device = args.joystick or Path("/dev/input/js0")
            pad = Gamepad(stack.enter_context(device.open("rb", buffering=0)))
        prepare_gains = (args.prepare_kp, args.prepare_kd)
        hand = (
            DryHand(policies[0], prepare_gains)
            if args.dry_run
            else WujiHand(stack, policies[0], args.serial, imu_bundle, prepare_gains)
        )
        controller = Controller(policies, hand)
        if args.dry_run:
            stack.callback(hand.disable)
        deadline = time.monotonic()
        print(f"zero_torque | {args.configs[0]}", flush=True)
        while True:
            before = controller.state, controller.index
            if scripted:
                event = {State.ZERO_TORQUE: "prepare", State.READY: "run"}.get(controller.state, "")
                controls = Input(event, (0.25, 0.0, 0.0))
            else:
                controls = pad.poll()
            controller.tick(controls)
            if before != (controller.state, controller.index):
                print(f"{controller.state} | {args.configs[controller.index]}", flush=True)
            if scripted:
                if controller.steps == (args.steps or 100):
                    controller.tick(Input("stop"))
                    print(f"zero_torque | completed {controller.steps} policy steps and {hand.sent} mock writes")
                    break
                continue
            now = time.monotonic()
            if before[0] != controller.state:
                # A checked operator transition can include blocking gain RPCs.
                deadline = now
            if controller.state != State.ZERO_TORQUE and now - deadline > controller.policy.config["period_s"]:
                raise TimeoutError("Missed an entire policy period")
            deadline += controller.policy.config["drive_period_s"]
            if deadline < now:
                deadline = now
            time.sleep(max(0.0, deadline - time.monotonic()))
