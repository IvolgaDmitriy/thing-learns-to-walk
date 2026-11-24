# SPDX-License-Identifier: MIT
"""Floating Hand 2. Keep the upstream geometry, inertia and motor limits."""

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from thing_learns_to_walk.assets.wuji_hand2.model import load_spec

# Native palm +Y faces down; native -Z (fingers) faces walking +X.
PALM_DOWN = (0.5, -0.5, -0.5, 0.5)
JOINT_NAMES = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
CRAB_Q = (
    -0.073,
    -1.35,
    0.213,
    1.322,
    0.791,
    -0.453,
    1.077,
    0.581,
    0.858,
    -0.207,
    0.990,
    0.511,
    0.851,
    0.249,
    1.079,
    0.558,
    1.20,
    0.55,
    0.35,
    0.65,
)
ROOT_HEIGHT = 0.093
PAPER_PAYLOAD_MASS = 0.08


def floating_hand_spec(stiffness_scale=1.0, hand_side="right", payload_mass=0.0, friction=0.8):
    spec = load_spec(hand_side)
    defaults = mujoco.MjSpec().option
    for field in ("integrator", "iterations", "jacobian", "tolerance"):
        setattr(spec.option, field, getattr(defaults, field))
    spec.body("right_palm_link").add_freejoint(name="floating_palm")
    if payload_mass:
        # The paper supplies mass, not module CAD. Use an explicit lumped payload
        # 25 mm dorsally from the palm, with a 15 mm sphere's principal inertia.
        spec.body("right_palm_link").add_body(
            name="dorsal_payload",
            mass=payload_mass,
            ipos=(0.0, -0.025 if hand_side == "right" else 0.025, 0.0),
            inertia=(0.4 * payload_mass * 0.015**2,) * 3,
        )
    # Experimental hardware-response hypothesis from arXiv:2609.17172, Table II.
    # Our Hand 2 has not been measured: keep this opt-in and retain force limits.
    # sqrt(k) on damping preserves the original second-order damping ratio.
    for actuator in spec.actuators:
        actuator.gainprm[0] *= stiffness_scale
        actuator.biasprm[1] *= stiffness_scale
        actuator.biasprm[2] *= stiffness_scale**0.5
    for name, kind in (
        ("imu_acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER),
        ("imu_gyro", mujoco.mjtSensor.mjSENS_GYRO),
    ):
        spec.add_sensor(
            name=name,
            type=kind,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname="right_wrist_imu_frame",
        )
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.group = 3  # Keep collision overlays out of normal renders.
            geom.friction = (friction, 0.005, 0.0001)
            geom.solref = (0.008, 1.0)
            geom.condim = 3
            geom.priority = 1
    return spec


def get_walking_hand_cfg():
    return EntityCfg(
        spec_fn=floating_hand_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, ROOT_HEIGHT),
            rot=PALM_DOWN,
            joint_pos=dict(zip(JOINT_NAMES, CRAB_Q, strict=True)),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=("right_finger[1-5]_joint[1-4]",)),),
            soft_joint_pos_limit_factor=0.9,
        ),
    )
