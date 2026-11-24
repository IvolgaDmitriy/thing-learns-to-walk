"""Inter-finger contacts during tabletop recovery."""

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg


def finger_pair_sensors(history_length):
    # Each column measures one unordered pair of complete fingers, including the tip pads.
    return tuple(
        ContactSensorCfg(
            name=f"finger_pairs_{second}",
            primary=ContactMatch(
                mode="subtree",
                entity="robot",
                pattern=tuple(f"right_finger{first}_link1" for first in range(1, second)),
            ),
            secondary=ContactMatch(mode="subtree", entity="robot", pattern=f"right_finger{second}_link1"),
            fields=("dist",),
            reduce="mindist",
            history_length=history_length,
        )
        for second in range(2, 6)
    )


def touching_pair_counts(env):
    """Number of distinct touching finger pairs per world and physics substep."""
    distances = torch.cat([env.scene[f"finger_pairs_{i}"].data.dist_history for i in range(2, 6)], dim=1)
    return (distances < 0).sum(dim=1)


def finger_contact_cost(env):
    return touching_pair_counts(env).float().mean(dim=-1)
