# SPDX-License-Identifier: MIT
"""Static equilibrium of the measured 868 g hand on the size 7 ball."""

from functools import partial

from ..balance.stance import configure_stance

# Mesh-contact IK with five normal forces balancing gravity, the hand's
# subtree CoM centred on the sphere and the original stance orientation.
ROOT = (-0.048799044, -0.003619131, 0.311400140)
JOINTS = (
    0.117228298,
    -1.393996761,
    0.222746653,
    1.312408550,
    0.678708418,
    -0.508549640,
    1.122567131,
    0.624299462,
    0.794434966,
    -0.218600929,
    0.951468050,
    0.493962274,
    0.849320124,
    0.293320813,
    1.009460344,
    0.495622425,
    1.359000001,
    0.451536168,
    0.434786204,
    0.678825842,
)
# Inverse statics, (gravity - J.T @ forces) / kp, with kp = 1 Nm/rad.
# Normal forces from thumb to pinky in N are 3.014, 1.188, 1.346, 1.608, 2.686.
PRELOAD = (
    0.201115402,
    0.006771257,
    0.094033405,
    0.013254762,
    0.027129361,
    0.009297076,
    0.004530792,
    -0.004074036,
    0.054882406,
    0.002390342,
    0.015522958,
    0.002986392,
    0.040542793,
    -0.035597343,
    0.005287266,
    -0.002716918,
    -0.011564127,
    -0.140137767,
    -0.014893381,
    -0.016256302,
)


def configure_hand(cfg, play):
    robot = cfg.scene.entities["robot"]
    # The measured mass includes accessories. Avoid adding the paper's dorsal payload twice.
    robot.spec_fn = partial(robot.spec_fn, total_mass_kg=0.868, payload_mass=0.0)
    configure_stance(cfg, play, root_pos=ROOT, joints=JOINTS, preload=PRELOAD)
