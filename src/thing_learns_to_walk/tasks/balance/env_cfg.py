# SPDX-License-Identifier: MIT
"""Train right-hand velocity control on a freely rolling size 7 basketball."""

from dataclasses import dataclass, fields
from typing import ClassVar

from mjlab.envs import mdp as base
from mjlab.managers import EventTermCfg, MetricsTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from thing_learns_to_walk.common.privileged import PrivilegedHandState
from thing_learns_to_walk.common.runner_cfg import robustness_ppo_cfg
from thing_learns_to_walk.hand_adapter import BALANCE_HISTORY_LENGTH

from ..baseline.env_cfg import baseline_env_cfg
from ..baseline.mdp import BoundedPositionActionCfg
from ..baseline.scene import add_table
from ..drive import set_uniform_pd_gains
from ..flat.control import PreloadedPositionActuatorCfg
from . import mdp
from .ball import basketball_cfg, randomize_ball
from .commands import BalanceCommandCfg
from .stance import configure_stance


@dataclass(kw_only=True)
class BalanceActionCfg(BoundedPositionActionCfg):
    """Bounded joint offsets around the preloaded equilibrium on the ball."""

    action_mapping: ClassVar[str] = "bounded_absolute_stance_offset_v1"


def _scene(spec):
    add_table(spec)
    spec.geom("table").solref = (0.01, 1)
    # Equal priority takes the larger friction, so let the ball set this pair.
    spec.geom("table").friction[0] = 0.2
    # Warp runs forward on qpos0 before the first reset. Keep the two free
    # bodies separated even in the model's straight-finger compilation pose.
    spec.body("robot/right_palm_link").pos = (0.0, 0.0, 0.5)


def balance_env_cfg(num_envs=2048, play=False):
    return build_balance_env(num_envs, play, configure_stance)


def build_balance_env(num_envs, play, configure_hand):
    """Build a fresh basketball environment with a mass-specific equilibrium."""
    cfg = baseline_env_cfg(num_envs, play)
    cfg.policy_variant = "balance"
    cfg.scene.spec_fn = _scene
    cfg.scene.entities["ball"] = basketball_cfg()
    cfg.sim.mujoco.cone = "elliptic"
    cfg.viewer.entity_name = "ball"
    cfg.viewer.body_name = "basketball"
    cfg.viewer.distance = 0.66
    cfg.viewer.elevation = -29.0
    set_uniform_pd_gains(cfg, kp=1.0, kd=0.02)
    robot = cfg.scene.entities["robot"]
    motor = robot.articulation.actuators[0]
    robot.articulation.actuators = (
        PreloadedPositionActuatorCfg(**{f.name: getattr(motor, f.name) for f in fields(motor)}),
    )
    configure_hand(cfg, play)
    cfg.actions["joint_pos"] = BalanceActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=0.25, use_default_offset=True
    )
    for sensor in cfg.scene.sensors:
        sensor.secondary = ContactMatch(mode="geom", entity="ball", pattern="surface")
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="hand_ground",
            primary=ContactMatch(mode="subtree", entity="robot", pattern="right_palm_link"),
            secondary=ContactMatch(mode="geom", pattern="table"),
            fields=("found",),
        ),
    )
    cfg.commands["twist"] = BalanceCommandCfg(
        limits=(0.10, 0.10, 0.25),
        max_linear_speed=0.10,
        stand_fraction=0.15,
        resampling_time_range=(4.0, 7.0),
        fixed_command=(0, 0, 0) if play else None,
        debug_vis=play,
    )
    actor = cfg.observations["actor"]
    actor.terms["joint_vel"] = ObservationTermCfg(func=base.joint_vel_rel)
    actor.history_length = BALANCE_HISTORY_LENGTH
    # The critic also receives the entire actor history through the runner's obs_groups.
    cfg.privileged_critic = True
    cfg.observations["critic"].terms.update(
        ball_state=ObservationTermCfg(func=mdp.ball_state),
        domain_state=ObservationTermCfg(func=PrivilegedHandState),
        ball_dynamics=ObservationTermCfg(func=mdp.ball_dynamics),
    )
    cfg.terminations["lost_support"] = TerminationTermCfg(func=mdp.lost_support)
    # Table gait direction and lift rewards assume a stationary support surface.
    cfg.rewards = {
        "centered": RewardTermCfg(func=mdp.centered, weight=1.5),
        "tip_support": RewardTermCfg(func=mdp.support, weight=0.6),
        "track_velocity": RewardTermCfg(func=mdp.track_velocity, weight=4.0),
        "floor_slip": RewardTermCfg(func=mdp.floor_slip, weight=-2.0),
        **{
            name: cfg.rewards[name]
            for name in (
                "footprint",
                "undesired_contact",
                "vertical",
                "angular_xy",
                "action_rate",
                "torque",
                "joint_acceleration",
            )
        },
    }
    cfg.metrics.update(
        com_offset_m=MetricsTermCfg(func=mdp.lateral_offset),
        ball_xy_error_m_s=MetricsTermCfg(func=mdp.ball_error),
        floor_slip_m_s=MetricsTermCfg(func=mdp.floor_slip),
        loaded_tips=MetricsTermCfg(func=mdp.loaded_tips),
    )
    cfg.randomization.warmup_steps = 5000 * 24
    cfg.randomization.ramp_steps = 2500 * 24
    if not play:
        cfg.events["motor_effort"].params["effort_limit_range"] = (0.85, 1.0)
        cfg.events["basketball"] = EventTermCfg(
            func=randomize_ball,
            mode="reset",
            params={"mass_range": (0.580, 0.620), "friction_range": (0.5, 1.1)},
        )
    return cfg


def balance_ppo_cfg():
    cfg = robustness_ppo_cfg("balance")
    cfg.max_iterations = 10_000
    cfg.save_interval = 250
    cfg.algorithm.entropy_coef = 0.002
    cfg.actor.distribution_cfg.update(init_std=0.25, std_range=(0.03, 0.35))
    return cfg
