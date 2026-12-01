"""Phase-conditioned dance actor with native-palm encoder forward kinematics."""

import hashlib
from pathlib import Path

import numpy as np

from .policy import VelocityPolicy, vector

DANCE_TERMS = (
    "joint_pos",
    "joint_vel",
    "gravity",
    "angular_velocity",
    "last_action",
    "action_target",
    "motion",
    "reference_gravity",
    "tip_position_error",
)


def checked_asset(directory, entry):
    name = entry["file"]
    if Path(name).name != name:
        raise ValueError("Deployment assets must be local to the policy bundle")
    path = Path(directory) / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(f"Deployment asset checksum differs: {name}")
    return path


class PalmKinematics:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            for name, shape in (("axes", (5, 4, 3)), ("anchors", (5, 4, 3)), ("home", (5, 4)), ("tips", (5, 3))):
                value = np.asarray(archive[name], dtype=float)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid fixed-base kinematics: {name}")
                setattr(self, name, value)
        if not np.allclose(np.linalg.norm(self.axes, axis=-1), 1, atol=1e-8):
            raise ValueError("Kinematics requires unit hinge axes")

    def positions(self, joints):
        angles = vector(joints, 20).reshape(5, 4) - self.home
        points = self.tips.copy()
        # Space-frame product of hinge transforms, applied rightmost first.
        for joint in range(3, -1, -1):
            axes, anchors = self.axes[:, joint], self.anchors[:, joint]
            relative = points - anchors
            sine, cosine = np.sin(angles[:, joint, None]), np.cos(angles[:, joint, None])
            points = anchors + cosine * relative + sine * np.cross(axes, relative)
            points += (1 - cosine) * axes * np.sum(axes * relative, axis=-1, keepdims=True)
        return points


class DancePolicy(VelocityPolicy):
    task = "WujiHand2-Dance"
    needs_joint_velocity = True
    velocity_commands = False
    actor_terms = DANCE_TERMS
    history_length = 4
    observation_size = 584

    def __init__(self, model, config, directory=None):
        super().__init__(model, config, directory)
        if directory is None:
            raise ValueError("Dance requires a complete export bundle")
        self.kinematics = PalmKinematics(checked_asset(directory, config["kinematics"]))
        with np.load(checked_asset(directory, config["motion"]), allow_pickle=False) as motion:
            self.reference = {name: motion[name].copy() for name in ("joint_pos", "joint_vel", "gravity", "tips")}
        self.frames = config["motion"]["frames"]
        shapes = {
            "joint_pos": (self.frames, 20),
            "joint_vel": (self.frames, 20),
            "gravity": (self.frames, 3),
            "tips": (self.frames, 5, 3),
        }
        if not isinstance(self.frames, int) or self.frames < 2 or config["motion"]["fps"] != 1 / config["period_s"]:
            raise ValueError("Invalid dance reference timing")
        for name, shape in shapes.items():
            if self.reference[name].shape != shape or not np.isfinite(self.reference[name]).all():
                raise ValueError(f"Invalid dance reference: {name}")
            self.reference[name] = self.reference[name].astype(np.float32)
        if (self.reference["joint_pos"] < self.lower - 1e-6).any() or (
            self.reference["joint_pos"] > self.upper + 1e-6
        ).any():
            raise ValueError("Dance reference exceeds exported joint limits")
        angles = np.arange(self.frames, dtype=np.float32) / np.float32(self.frames) * np.float32(2 * np.pi)
        self.phase_signals = np.column_stack((np.sin(angles), np.cos(angles)))

    @property
    def prepare_target(self):
        return self.reference["joint_pos"][0]

    def reset(self, positions=None):
        super().reset()
        self.frame = 0
        self.target = None if positions is None else vector(positions, 20).copy()
        if self.target is not None and ((self.target < self.lower).any() or (self.target > self.upper).any()):
            raise ValueError("Dance start target outside joint limits")

    def step(self, positions, gravity, gyro, sticks, joint_velocities=None):
        if self.target is None:
            raise ValueError("Initialize dance targets before inference")
        frame = self.frame
        motion = np.concatenate(
            (self.phase_signals[frame], self.reference["joint_pos"][frame], self.reference["joint_vel"][frame])
        )
        tip_error = self.reference["tips"][frame] - self.kinematics.positions(positions)
        sample = (
            vector(positions, 20) - self.nominal,
            vector(joint_velocities, 20),
            vector(gravity, 3).copy(),
            vector(gyro, 3).copy(),
            self.previous,
            self.target - self.nominal,
            motion,
            self.reference["gravity"][frame],
            tip_error.astype(np.float32).ravel(),
        )
        result = self.infer(sample)
        self.frame = (frame + 1) % self.frames
        return result
