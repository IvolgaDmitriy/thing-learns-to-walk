# SPDX-License-Identifier: MIT
"""Free size 7 basketball with a single spherical contact surface."""

import math

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields

from thing_learns_to_walk.common.schedule import randomization_state

# Midpoints of FIBA's size 7 circumference and mass ranges.
RADIUS = 0.760 / (2 * math.pi)
MASS = 0.600


def _seams(spec):
    """Two great circles and two curved channels. Only the sphere participates in contact."""
    t = np.linspace(0, 2 * math.pi, 128, endpoint=False)
    x, y, zero = np.cos(t), np.sin(t), np.zeros_like(t)
    arc = 0.53 + 0.24 * np.cos(2 * t)
    curves = np.array([(x, y, zero), (x, zero, y), (x, arc, y), (x, -arc, y)]).transpose(0, 2, 1)
    curves /= np.linalg.norm(curves, axis=-1, keepdims=True)
    tangent = np.roll(curves, -1, axis=1) - np.roll(curves, 1, axis=1)
    side = np.cross(curves, tangent)
    side /= np.linalg.norm(side, axis=-1, keepdims=True)
    center = (RADIUS + 0.0003) * curves
    vertices = np.stack((center - 0.002 * side, center + 0.002 * side), axis=2)
    a = 2 * np.arange(len(curves) * len(t)).reshape(len(curves), -1)
    b = np.roll(a, -1, axis=1)
    faces = np.stack((a, b, a + 1, a + 1, b, b + 1), axis=-1)
    spec.add_mesh(name="seams", uservert=vertices.ravel(), userface=faces.ravel())


def basketball_spec():
    spec = mujoco.MjSpec()
    _seams(spec)
    # Thin spherical shell. Explicit inertia keeps visual geometry out of the dynamics.
    body = spec.worldbody.add_body(
        name="basketball", pos=(0, 0, RADIUS), mass=MASS, ipos=(0, 0, 0), inertia=(2 * MASS * RADIUS**2 / 3,) * 3
    )
    body.add_freejoint(name="rolling")
    body.add_geom(
        name="surface",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(RADIUS, 0, 0),
        rgba=(0.89, 0.29, 0.065, 1),
        friction=(0.8, 0.005, 0.0001),
        solref=(0.01, 1),
    )
    body.add_geom(
        name="channels",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="seams",
        rgba=(0.055, 0.035, 0.025, 1),
        contype=0,
        conaffinity=0,
        group=1,
        mass=0,
    )
    return spec


def basketball_cfg():
    return EntityCfg(spec_fn=basketball_spec, init_state=EntityCfg.InitialStateCfg(pos=(0, 0, RADIUS)))


@requires_model_fields("body_mass", "body_inertia", "geom_friction", recompute=RecomputeLevel.set_const)
def randomize_ball(env, env_ids, mass_range, friction_range):
    """Keep shell inertia proportional to mass. The hand has higher friction priority."""
    ball = env.scene["ball"]
    body = ball.indexing.root_body_id
    surface = ball.indexing.geom_ids[ball.find_geoms("surface")[0][0]]
    state = randomization_state(env)
    levels = state.levels[env_ids]
    mass = MASS + (torch.empty_like(levels).uniform_(*mass_range) - MASS) * levels * state.cfg.inertia_scale
    mu = torch.empty_like(levels).uniform_(*friction_range)
    nominal = env.sim.get_default_field("geom_friction")[surface, 0]
    env.sim.model.body_mass[env_ids, body] = mass
    env.sim.model.body_inertia[env_ids, body] = env.sim.get_default_field("body_inertia")[body] * (mass / MASS)[:, None]
    env.sim.model.geom_friction[env_ids, surface, 0] = nominal + (mu - nominal) * levels * state.cfg.friction_scale
