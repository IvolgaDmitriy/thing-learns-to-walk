# SPDX-License-Identifier: MIT
"""Match the OK checkpoint's nominal mass before domain randomization."""

import math

from thing_learns_to_walk.tasks.baseline.robot import floating_hand_spec


def scaled_hand_spec(*, total_mass_kg, **kwargs):
    spec = floating_hand_spec(**kwargs)
    bodies = [body for body in spec.bodies if body.name != "right_mount" and body.mass > 0]
    mount_mass = spec.body("right_mount").mass
    if not math.isfinite(total_mass_kg) or total_mass_kg <= mount_mass:
        raise ValueError("The total mass must exceed the fixed mount mass")
    # Only the whole hand was weighed. Keep the modeled mount fixed and
    # distribute the difference proportionally across the palm and fingers.
    scale = (total_mass_kg - mount_mass) / sum(body.mass for body in bodies)
    for body in bodies:
        body.mass *= scale
        body.inertia *= scale
    return spec
