# SPDX-License-Identifier: MIT
"""Flat's stopping, valid support and participation objectives."""

import math
from dataclasses import dataclass

import torch
from mjlab.managers import MetricsTermCfg, RewardTermCfg

from thing_learns_to_walk.tasks.baseline import mdp


@dataclass(kw_only=True)
class GaitCfg:
    stop_grace_s: float = 0.4
    stop_ramp_s: float = 0.3
    stop_linear_width: float = 0.03
    stop_yaw_width: float = 0.15
    unloaded_timeout_s: float = 1.5
    unloaded_ramp_s: float = 1.0
    soft_limit_margin: float = 0.05

    def validate(self):
        for name in (
            "stop_grace_s",
            "stop_ramp_s",
            "stop_linear_width",
            "stop_yaw_width",
            "unloaded_timeout_s",
            "unloaded_ramp_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"gait.{name} must be finite and positive")
        if not 0 < self.soft_limit_margin < 0.5:
            raise ValueError("gait.soft_limit_margin must be between zero and one half")


class FlatTaskState:
    def __init__(self, env):
        env.cfg.gait.validate()
        self.env = env
        self.stop_elapsed = torch.zeros(env.num_envs, device=env.device)
        self.last_step = env.common_step_counter

    def reset(self, env_ids=None):
        self.stop_elapsed[slice(None) if env_ids is None else env_ids] = 0

    def update(self):
        if self.last_step != self.env.common_step_counter:
            stopped = self.env.command_manager.get_command("twist").abs().amax(-1) <= 1e-6
            self.stop_elapsed[:] = torch.where(stopped, self.stop_elapsed + self.env.step_dt, 0).clamp(max=10)
            self.last_step = self.env.common_step_counter
        return self


def task_state(env):
    if not hasattr(env, "flat_task_state"):
        env.flat_task_state = FlatTaskState(env)
    return env.flat_task_state.update()


def stop_gate(env):
    cfg = env.cfg.gait
    elapsed = task_state(env).stop_elapsed
    ramp = ((elapsed - cfg.stop_grace_s) / cfg.stop_ramp_s).clamp(0, 1)
    velocity = mdp.walking_velocity(env)
    braking = torch.exp(
        -velocity[:, :2].square().sum(-1) / cfg.stop_linear_width**2 - velocity[:, 2].square() / cfg.stop_yaw_width**2
    )
    stopped = env.command_manager.get_command("twist").abs().amax(-1) <= 1e-6
    return ramp * braking * stopped


def stop_joint_speed(env):
    return env.scene["robot"].data.joint_vel.square().mean(-1) * stop_gate(env)


def stop_target_increment(env):
    # Penalize the requested increment before clipping, including outward pushes
    # at a saturated target. Increment scale is inherited and fixed at 0.060 rad.
    return env.action_manager.action.clamp(-1, 1).tanh().square().mean(-1) * stop_gate(env)


def invalid_support(env):
    sensor = env.scene["pad_contact"]
    return (sensor.invalid_force / (sensor.valid_force + sensor.invalid_force + sensor.cfg.force_on_n)).sum(-1)


def unloaded_fingers(env):
    cfg = env.cfg.gait
    age = env.scene["pad_contact"].unloaded_time
    cost = ((age - cfg.unloaded_timeout_s) / cfg.unloaded_ramp_s).clamp(0, 1).mean(-1)
    return cost * mdp.moving_command(env)


def soft_joint_limits(env):
    robot = env.scene["robot"].data
    lo, hi = robot.joint_pos_limits.unbind(-1)
    margin = (hi - lo) * env.cfg.gait.soft_limit_margin
    excess = torch.maximum(lo + margin - robot.joint_pos, robot.joint_pos - hi + margin).clamp_min(0)
    return (excess / margin.clamp_min(1e-6)).clamp(max=1).square().mean(-1)


def gait_metric(env, quantity):
    sensor = env.scene["pad_contact"]
    if quantity == "pad_load_fraction":
        return sensor.qualified.float().mean(-1)
    if quantity == "invalid_support":
        return invalid_support(env)
    if quantity == "max_unloaded_s":
        return sensor.unloaded_time.max(-1).values
    if quantity == "stop_joint_speed":
        return env.scene["robot"].data.joint_vel.square().mean(-1).sqrt() * stop_gate(env)
    if quantity == "soft_limit_cost":
        return soft_joint_limits(env)
    raise ValueError(f"Unknown gait metric: {quantity}")


def gait_rewards():
    return {
        "stop_joint_speed": RewardTermCfg(func=stop_joint_speed, weight=-0.10),
        "stop_target_increment": RewardTermCfg(func=stop_target_increment, weight=-0.05),
        "invalid_support": RewardTermCfg(func=invalid_support, weight=-0.10),
        "unloaded_fingers": RewardTermCfg(func=unloaded_fingers, weight=-0.10),
        "soft_joint_limits": RewardTermCfg(func=soft_joint_limits, weight=-0.02),
    }


def gait_metrics():
    quantities = ("pad_load_fraction", "invalid_support", "max_unloaded_s", "stop_joint_speed", "soft_limit_cost")
    return {name: MetricsTermCfg(func=gait_metric, params={"quantity": name}) for name in quantities}
