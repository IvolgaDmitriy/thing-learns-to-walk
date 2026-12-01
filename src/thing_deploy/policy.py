"""Execute the exported Flat velocity policy on CPU."""

import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

TERMS = ("joint_pos", "gravity", "angular_velocity", "last_action", "command")
JOINTS = [f"right_finger{finger}_joint{joint}" for finger in range(1, 6) for joint in range(1, 5)]


def digest_config(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def vector(value, size):
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"Expected {size} finite values")
    return result


class VelocityPolicy:
    task = "WujiHand2-Flat"
    requires_nominal_start = True
    needs_joint_velocity = False
    velocity_commands = True
    actor_terms = TERMS
    history_length = 8
    observation_size = 392

    def __init__(self, model: bytes, config, directory=None):
        if config["task"] != self.task:
            raise ValueError("Unsupported deployment controller or task")
        if (
            config["joint_order"] != JOINTS
            or tuple(config["observation_order"]) != self.actor_terms
            or config["history"] != self.history_length
        ):
            raise ValueError("Incompatible joint or observation layout")
        if config["hand"] not in ("left", "right") or config["period_s"] != 0.02 or config["drive_period_s"] != 0.005:
            raise ValueError("Incompatible hand or control timing")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        if self.session.get_modelmeta().custom_metadata_map.get("config_sha256") != digest_config(config):
            raise ValueError("The deployment YAML and ONNX do not match")
        for nodes, name, size in (
            (self.session.get_inputs(), "observation", self.observation_size),
            (self.session.get_outputs(), "action", 20),
        ):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, [1, size], "tensor(float)"):
                raise ValueError(f"Incompatible ONNX {name}")
        self.config = config
        self.command_limits = vector(config["command_limits"], 3)
        invalid_commands = (
            np.any(self.command_limits <= 0) or config["max_linear_speed"] <= 0
            if self.velocity_commands
            else np.any(self.command_limits != 0) or config["max_linear_speed"] != 0
        )
        if invalid_commands or min(config["action_scale"], config["cutoff_hz"]) <= 0:
            raise ValueError("Invalid control or command limits")
        self.nominal = vector(config["nominal_rad"], 20)
        self.lower = vector(config["min_rad"], 20)
        self.upper = vector(config["max_rad"], 20)
        self.speed = vector(config["max_speed_rad_s"], 20)
        self.effort = vector(config["max_effort_nm"], 20)
        if "policy_kp_nm_per_rad" not in config or "policy_kd_nm_s_per_rad" not in config:
            raise ValueError("Re-export this policy to include its trained joint PD gains")
        self.gains = np.column_stack(
            (vector(config["policy_kp_nm_per_rad"], 20), vector(config["policy_kd_nm_s_per_rad"], 20))
        )
        if np.any(self.gains[:, 0] <= 0) or np.any(self.gains[:, 1] < 0):
            raise ValueError("Invalid exported policy PD gains")
        if np.any(self.lower >= self.upper) or np.any(self.speed <= 0) or np.any(self.effort <= 0):
            raise ValueError("Invalid joint limits")
        if (self.nominal < self.lower).any() or (self.nominal > self.upper).any():
            raise ValueError("Nominal pose outside joint limits")
        self.reset()

    @property
    def prepare_target(self):
        return self.nominal

    def reset(self, positions=None):
        self.history = deque(maxlen=self.config["history"])
        self.previous = np.zeros(20, dtype=np.float32)
        self.target = self.nominal.copy()

    def step(self, positions, gravity, gyro, sticks):
        if self.target is None:
            raise ValueError("Initialize recovery targets from measured joint positions")
        command = vector(sticks, 3).clip(-1, 1) * self.command_limits
        linear = np.linalg.norm(command[:2])
        if linear > self.config["max_linear_speed"]:
            command[:2] *= self.config["max_linear_speed"] / linear
        sample = (
            vector(positions, 20) - self.nominal,
            vector(gravity, 3).copy(),
            vector(gyro, 3).copy(),
            self.previous,
            command,
        )
        return self.infer(sample)

    def infer(self, sample):
        if not self.history:
            self.history.extend([sample] * self.history.maxlen)
        else:
            self.history.append(sample)
        observation = np.concatenate([np.concatenate(term) for term in zip(*self.history, strict=True)])
        output = self.session.run(["action"], {"observation": observation.astype(np.float32)[None]})[0]
        self.previous = vector(output[0], 20).clip(-1, 1)
        self.target = (self.target + self.config["action_scale"] * np.tanh(self.previous)).clip(self.lower, self.upper)
        return self.target


class RecoveryPolicy(VelocityPolicy):
    task = "WujiHand2-GetUp"
    requires_nominal_start = False
    velocity_commands = False

    def reset(self, positions=None):
        super().reset()
        # Match RecoveryAction.reset(): a fallen hand starts from measured q.
        self.target = None if positions is None else vector(positions, 20).copy()
        if self.target is not None and ((self.target < self.lower).any() or (self.target > self.upper).any()):
            raise ValueError("Recovery start pose outside joint limits")


CONTROLLERS = {"flat_velocity_v1": VelocityPolicy, "getup_position_v1": RecoveryPolicy}


def load_policy(path: Path):
    config = yaml.safe_load(path.read_text())
    controller = CONTROLLERS.get(config["controller"])
    if config["controller"] == "dance_tracking_v1":
        from .dance_policy import DancePolicy

        controller = DancePolicy
    if controller is None:
        raise ValueError(f"Unsupported deployment controller: {config['controller']}")
    model = path.with_name("policy.onnx").read_bytes()
    if hashlib.sha256(model).hexdigest() != config.pop("onnx_sha256"):
        raise ValueError("The deployment YAML and ONNX do not match")
    return controller(model, config, directory=path.parent)
