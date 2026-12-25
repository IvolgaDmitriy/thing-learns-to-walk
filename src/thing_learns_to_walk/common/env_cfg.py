# SPDX-License-Identifier: MIT
"""Record nominal control timing separately from the training delay envelope."""

import math
from dataclasses import dataclass, field
from typing import Literal

import tyro

from thing_learns_to_walk.tasks.baseline.scene import HandVelocityEnvCfg


@dataclass(kw_only=True)
class RandomizationCfg:
    """Strength of the added DR; steps are policy steps relative to this stage."""

    mode: Literal["curriculum", "fixed", "off"] = "curriculum"
    initial_level: float = 0.0
    final_level: float = 1.0
    warmup_steps: int = 192_000
    ramp_steps: int = 0
    nominal_fraction: float = 0.0
    pose_scale: float = 1.0
    inertia_scale: float = 1.0
    friction_scale: float = 1.0
    motor_scale: float = 1.0
    bias_scale: float = 1.0
    delay_scale: float = 1.0
    disturbance_scale: float = 1.0
    joint_noise: float = 0.005
    gravity_noise: float = 0.01
    gyro_noise: float = 0.02
    joint_bias: float = 0.005
    gravity_bias: float = 0.01
    gyro_bias: float = 0.005

    def __post_init__(self):
        self.validate()

    def validate(self):
        if self.mode not in ("curriculum", "fixed", "off"):
            raise ValueError("Unknown randomization mode")
        for name in (
            "initial_level",
            "final_level",
            "nominal_fraction",
            *(f"{group}_scale" for group in ("pose", "inertia", "friction", "motor", "bias", "delay", "disturbance")),
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"randomization.{name} must be between 0 and 1")
        if self.initial_level > self.final_level or self.warmup_steps < 0 or self.ramp_steps < 0:
            raise ValueError("DR levels must increase and schedule steps must be nonnegative")
        for name in ("joint_noise", "gravity_noise", "gyro_noise", "joint_bias", "gravity_bias", "gyro_bias"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"randomization.{name} must be finite and nonnegative")

    def level(self, stage_steps):
        if self.mode == "off":
            return 0.0
        if self.mode == "fixed":
            return self.final_level
        progress = min(1.0, max(0.0, (stage_steps - self.warmup_steps) / max(1, self.ramp_steps)))
        if self.ramp_steps == 0 and stage_steps >= self.warmup_steps:
            progress = 1.0
        return self.initial_level + progress * (self.final_level - self.initial_level)


@dataclass(kw_only=True)
class ImuCorruptionCfg:
    """Baseline IMU errors, independent of the physical DR warmup.

    Gravity angles are per roll/pitch axis in the stance-calibrated frame.
    Gyro pairs give the nominal-stage and adaptation-stage uniform half-widths.
    """

    enabled: bool = False
    gravity_noise_deg: float = 0.25
    gravity_bias_deg: float = 0.25
    gyro_noise_rad_s: tuple[float, float] = (0.002, 0.005)
    gyro_bias_rad_s: tuple[float, float] = (0.002, 0.005)

    def validate(self):
        for name in ("gravity_noise_deg", "gravity_bias_deg"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"imu.{name} must be finite and nonnegative")
        for name in ("gyro_noise_rad_s", "gyro_bias_rad_s"):
            values = getattr(self, name)
            if len(values) != 2 or any(not math.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"imu.{name} needs two finite nonnegative half-widths")
            if values[0] > values[1]:
                raise ValueError(f"imu.{name} must not decrease during adaptation")


@dataclass(kw_only=True)
class RandomizedHandEnvCfg(HandVelocityEnvCfg):
    nominal_motor_delay_steps: tyro.conf.Suppress[int] = 4
    """Nominal policy timing; training delay bounds are a recorded DR envelope."""
    randomization: RandomizationCfg = field(default_factory=RandomizationCfg)
    imu: ImuCorruptionCfg = field(default_factory=ImuCorruptionCfg)
    randomization_profile: tyro.conf.Suppress[Literal["paper", "full", "ok"]] = "paper"
    privileged_critic: bool = False
    """Zero the extra critic block when False, for an information-only ablation."""
