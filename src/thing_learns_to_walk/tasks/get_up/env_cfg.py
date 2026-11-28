"""Self-righting followed by a quiet, supported stand at the Baseline reference."""

import math

import torch
from mjlab.managers import MetricsTermCfg, ObservationTermCfg, RewardTermCfg

from thing_learns_to_walk.common.pad_contact import pad_contact_cfg
from thing_learns_to_walk.tasks.baseline.env_cfg import baseline_env_cfg
from thing_learns_to_walk.tasks.baseline.mdp import height, palm_contact, walking_frame_quat
from thing_learns_to_walk.tasks.drive import set_uniform_pd_gains

from .contact import finger_contact_cost, finger_pair_sensors
from .critic import GetUpCriticState
from .reset import RecoveryActionCfg, TabletopReset

HOLD_SECONDS = 0.5


def zero_twist(env):
    return torch.zeros(env.num_envs, 3, device=env.device)


def alignment(env):
    _, x, y, _ = walking_frame_quat(env).unbind(-1)
    return (1 - 2 * (x.square() + y.square())).clamp(-1, 1)


def upright_reward(env):
    return (alignment(env) + 1) / 2


def stance_errors(env):
    reference = env.cfg.events["reset"].params["reference"]
    joints = env.scene["robot"].data.joint_pos
    return height(env) - reference["root"][2], joints - joints.new_tensor(reference["joint_pos"])


def stance_reward(env):
    dz, dq = stance_errors(env)
    # Gradually enable the stance objective as the hand turns upright.
    return alignment(env).clamp_min(0) * torch.exp(-(dz / 0.035).square() - (dq / 0.55).square().mean(-1))


def standing(env):
    dz, dq = stance_errors(env)
    robot = env.scene["robot"].data
    supported = env.scene["finger_contact"].data.force.norm(dim=-1) > 0.15
    return (
        (alignment(env) > math.cos(math.radians(12)))
        & (dz.abs() < 0.015)
        & (dq.abs().amax(-1) < 0.30)
        & (palm_contact(env) == 0)
        & (supported.sum(-1) >= 3)
        & (robot.root_link_lin_vel_w.norm(dim=-1) < 0.04)
        & (robot.root_link_ang_vel_w.norm(dim=-1) < 0.4)
        & (robot.joint_vel.square().mean(-1) < 0.5**2)
    )


class HeldStand:
    def __init__(self, cfg, env):
        self.ticks = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids=None):
        self.ticks[env_ids] = 0

    def __call__(self, env):
        self.ticks[:] = torch.where(standing(env), self.ticks + 1, 0)
        return (self.ticks >= math.ceil(HOLD_SECONDS / env.step_dt)).float()


def get_up_env_cfg(num_envs=2048, play=False):
    cfg = baseline_env_cfg(num_envs, play, randomization_profile="paper")
    cfg.policy_variant = "get_up"
    set_uniform_pd_gains(cfg, kp=1.0, kd=0.02)
    cfg.commands.clear()
    for group in cfg.observations.values():
        group.terms["command"] = ObservationTermCfg(func=zero_twist)
    cfg.scene.sensors += (pad_contact_cfg(), *finger_pair_sensors(cfg.decimation))
    cfg.privileged_critic = True
    cfg.observations["critic"].terms["domain_state"] = ObservationTermCfg(func=GetUpCriticState)
    action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = RecoveryActionCfg(
        entity_name=action.entity_name,
        actuator_names=action.actuator_names,
        scale=action.scale,
        use_default_offset=action.use_default_offset,
    )
    reset = cfg.events["reset"]
    reset.func = TabletopReset
    reset.params = {"reference": reset.params["reference"], "near_stance_fraction": 0.0 if play else 0.2}
    del cfg.terminations["fallen"]
    cfg.rewards = {
        "upright": RewardTermCfg(func=upright_reward, weight=1.0),
        "stance": RewardTermCfg(func=stance_reward, weight=3.0),
        "standing": RewardTermCfg(func=standing, weight=4.0),
        "inter_finger_contact": RewardTermCfg(func=finger_contact_cost, weight=-1.0),
        "action_rate": cfg.rewards["action_rate"],
        "torque": cfg.rewards["torque"],
    }
    cfg.metrics = {"held_stand": MetricsTermCfg(func=HeldStand, reduce="last")}
    return cfg
