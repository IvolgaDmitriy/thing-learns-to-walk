# SPDX-License-Identifier: MIT
"""Whole-hand mass and local inertial-position variation at native reset events."""

import math
from dataclasses import asdict, dataclass

import torch
from mjlab.managers import CurriculumTermCfg, EventTermCfg, MetricsTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from thing_learns_to_walk.common.env_cfg import RandomizationCfg
from thing_learns_to_walk.common.randomization import randomize_effort, randomize_gains
from thing_learns_to_walk.common.schedule import prepare_randomization, randomization_curriculum, randomization_state


@dataclass(kw_only=True)
class OkRandomizationCfg(RandomizationCfg):
    total_mass_range: tuple[float, float] = (0.8, 1.2)
    segment_mass_range: tuple[float, float] = (0.65, 1.35)
    palm_com_half_width_m: float = 0.025
    finger_com_half_width_m: float = 0.005
    finger_friction_range: tuple[float, float] = (0.25, 1.8)
    palm_friction_range: tuple[float, float] = (0.25, 1.8)
    flange_friction_range: tuple[float, float] = (0.15, 1.5)
    contact_time_constant_range_s: tuple[float, float] = (0.008, 0.025)
    contact_damping_ratio_range: tuple[float, float] = (0.8, 1.2)

    def validate(self):
        super().validate()
        for bounds in (self.total_mass_range, self.segment_mass_range):
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] <= 1 <= bounds[1]:
                raise ValueError("Mass ranges must be positive finite factors enclosing one")
        for value in (self.palm_com_half_width_m, self.finger_com_half_width_m):
            if not math.isfinite(value) or value < 0:
                raise ValueError("CoM half widths must be finite and nonnegative")
        for bounds in (
            self.finger_friction_range,
            self.palm_friction_range,
            self.flange_friction_range,
            self.contact_time_constant_range_s,
            self.contact_damping_ratio_range,
        ):
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] <= bounds[1]:
                raise ValueError("Contact ranges must be positive finite ordered pairs")


@requires_model_fields("body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_hand_mass_com(env, env_ids, asset_cfg, palm_level=None):
    state = randomization_state(env)
    cfg = state.cfg
    cfg.validate()
    robot = env.scene[asset_cfg.name]
    bodies = robot.indexing.body_ids[asset_cfg.body_ids]
    fixed = robot.indexing.body_ids[robot.find_bodies("right_mount")[0]]
    default = env.sim.get_default_field
    nominal = default("body_mass")[bodies]
    fixed_mass = default("body_mass")[fixed].sum()
    if (nominal.sum() + fixed_mass) * cfg.total_mass_range[0] <= fixed_mass:
        raise ValueError("The minimum total mass must exceed the fixed mount mass")
    level = state.levels[env_ids, None] * cfg.inertia_scale

    def factors(shape, bounds):
        sample = torch.empty(shape, device=env.device).uniform_(*bounds)
        return 1 + level * (sample - 1)

    target_mass = (nominal.sum() + fixed_mass) * factors((len(env_ids), 1), cfg.total_mass_range)
    masses = nominal * factors((len(env_ids), len(bodies)), cfg.segment_mass_range)
    masses *= (target_mass - fixed_mass) / masses.sum(-1, keepdim=True)
    # Restore exactly, including nominal episodes during the full DR stage.
    masses = torch.where(level == 0, nominal, masses)
    ratio = masses / nominal
    widths = torch.full((len(bodies),), cfg.finger_com_half_width_m, device=env.device)
    widths[bodies == robot.indexing.root_body_id] = cfg.palm_com_half_width_m
    delta = (torch.rand(len(env_ids), len(bodies), 3, device=env.device) * 2 - 1) * widths[None, :, None]
    env.sim.model.body_mass[env_ids[:, None], bodies] = masses
    env.sim.model.body_inertia[env_ids[:, None], bodies] = default("body_inertia")[bodies] * ratio[..., None]
    if palm_level is not None:
        level = torch.where(bodies == robot.indexing.root_body_id, palm_level[:, None] * cfg.inertia_scale, level)
    env.sim.model.body_ipos[env_ids[:, None], bodies] = default("body_ipos")[bodies] + delta * level[..., None]


@requires_model_fields("geom_friction", "geom_solref")
def randomize_mat_contacts(env, env_ids, asset_cfg, finger_bounds=None):
    state = randomization_state(env)
    cfg = state.cfg
    robot = env.scene[asset_cfg.name]
    geoms = robot.indexing.geom_ids[asset_cfg.geom_ids]
    default = env.sim.get_default_field
    level = state.levels[env_ids, None]
    friction = default("geom_friction")[geoms].expand(len(env_ids), -1, -1).clone()
    names = [env.sim.mj_model.geom(int(i)).name.rsplit("/", 1)[-1] for i in geoms.cpu().tolist()]
    groups = [(f"right_finger{i}_", cfg.finger_friction_range) for i in range(1, 6)]
    groups += [("right_palm_collision", cfg.palm_friction_range), ("right_mount_collision", cfg.flange_friction_range)]
    for prefix, bounds in groups:
        columns = [i for i, name in enumerate(names) if name.startswith(prefix)]
        if not columns:
            raise ValueError(f"Missing contact region: {prefix}")
        nominal = default("geom_friction")[geoms[columns], 0]
        if finger_bounds is not None and prefix.startswith("right_finger"):
            low, high = finger_bounds
            sample = low + torch.rand_like(level) * (high - low)
            strength = (level > 0) * state.level
        else:
            sample = torch.empty_like(level).uniform_(*bounds)
            strength = level
        friction[:, columns, 0] = nominal + strength * (sample - nominal)
    env.sim.model.geom_friction[env_ids[:, None], geoms] = friction
    # Hand geoms have higher priority than the plane, so these parameters
    # govern the effective hand/table contacts, including low-friction cases.
    solref = default("geom_solref")[geoms].expand(len(env_ids), -1, -1).clone()
    for column, bounds in enumerate((cfg.contact_time_constant_range_s, cfg.contact_damping_ratio_range)):
        sample = torch.empty(len(env_ids), 1, device=env.device).uniform_(*bounds)
        nominal = default("geom_solref")[geoms, column]
        solref[:, :, column] = nominal + level * (sample - nominal)
    env.sim.model.geom_solref[env_ids[:, None], geoms] = solref


# The supported PPO recipe collects 24 policy steps per iteration.
POLICY_STEPS_PER_ITERATION = 24
NOMINAL_ITERATIONS = 3000
RAMP_ITERATIONS = 1000


def sampled_dr_level(env):
    return randomization_state(env).levels


def configure_randomization(cfg, play=False):
    cfg.randomization = OkRandomizationCfg(
        mode="off" if play else "curriculum",
        warmup_steps=NOMINAL_ITERATIONS * POLICY_STEPS_PER_ITERATION,
        ramp_steps=RAMP_ITERATIONS * POLICY_STEPS_PER_ITERATION,
        nominal_fraction=0.1,
        pose_scale=0.0,
        bias_scale=0.0,
        delay_scale=0.0,
        disturbance_scale=0.0,
    )
    if play:
        return cfg
    # Sample strength once, then perturb the model before resetting the motion.
    cfg.events = {
        "randomization_state": EventTermCfg(func=prepare_randomization, mode="reset"),
        "palm_inertia": EventTermCfg(
            func=randomize_hand_mass_com,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("right_palm_link", "right_finger.*")),
            },
        ),
        "contact_friction": EventTermCfg(
            func=randomize_mat_contacts,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", geom_names=(".*_col", "right_palm_collision", "right_mount_collision")
                ),
            },
        ),
        "motor_gains": EventTermCfg(
            func=randomize_gains,
            mode="reset",
            params={"kp_range": (0.78, 1.22), "kd_range": (0.78, 1.22)},
        ),
        "motor_effort": EventTermCfg(
            func=randomize_effort,
            mode="reset",
            params={"effort_limit_range": (0.8, 1.0)},
        ),
        **cfg.events,
    }
    cfg.curriculum["randomization"] = CurriculumTermCfg(func=randomization_curriculum)
    cfg.metrics["dr_level"] = MetricsTermCfg(func=sampled_dr_level)
    return cfg


def randomization_snapshot(env):
    """Capture the physical samples used by a fixed-strength evaluation."""
    robot = env.scene["robot"]
    bodies = robot.indexing.body_ids
    palm = robot.indexing.root_body_id
    controls = robot.indexing.ctrl_ids
    geoms = robot.indexing.geom_ids
    state = randomization_state(env)

    def field(name, ids):
        value = getattr(env.sim.model, name)[:, ids]
        return value.expand(env.num_envs, *value.shape[1:]).detach().cpu().tolist()

    return {
        "settings": asdict(env.cfg.randomization),
        "level_by_env": state.levels.detach().cpu().tolist(),
        "body_names": list(robot.body_names),
        "body_mass": field("body_mass", bodies),
        "body_ipos": field("body_ipos", bodies),
        "body_inertia": field("body_inertia", bodies),
        "total_mass_kg": env.sim.model.body_mass[:, bodies].sum(-1).detach().cpu().tolist(),
        "geom_solref": field("geom_solref", geoms),
        "palm_mass_kg": field("body_mass", palm),
        "palm_com_m": field("body_ipos", palm),
        "palm_inertia_kg_m2": field("body_inertia", palm),
        "geom_friction": field("geom_friction", geoms),
        "actuator_gainprm": field("actuator_gainprm", controls),
        "actuator_biasprm": field("actuator_biasprm", controls),
        "actuator_forcerange": field("actuator_forcerange", controls),
    }
