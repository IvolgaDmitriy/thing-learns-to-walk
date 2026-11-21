"""Side conversion at the raw, right-trained actor boundary; no simulator needed."""

from typing import Literal

import torch
from torch import nn

HandSide = Literal["right", "left"]

# Native left/right MJCFs reflect palm Y. Joint coordinates, limits and finger
# order already agree. Polar vectors reflect Y; axial vectors reflect X and Z.
ACTOR_TERMS = ("joint_pos", "gravity", "angular_velocity", "last_action", "command")
TERM_SIGNS = ((1,) * 20, (1, -1, 1), (-1, 1, -1), (1,) * 20, (1, -1, -1))


class HandAdapter(nn.Module):
    """Map native hand observations/actions to/from the canonical right policy.

    Observations must be unnormalized and term-major, oldest to newest within
    each term. Commands use the physical hand's palm-heading frame. Each hand
    must maintain its own history and accumulated position targets.
    """

    def __init__(self, hand: HandSide = "right", history_length: int = 8):
        super().__init__()
        if hand not in ("right", "left"):
            raise ValueError(f"Unknown hand side: {hand}")
        if history_length < 1:
            raise ValueError("history_length must be positive")
        self.hand = hand
        self.history_length = history_length
        self.observation_size = 49 * history_length
        signs = [value for term in TERM_SIGNS for _ in range(history_length) for value in term]
        self.register_buffer("observation_signs", torch.tensor(signs, dtype=torch.float32))

    def observations_to_policy(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.shape[-1] != self.observation_size:
            raise ValueError(f"Expected {self.observation_size} raw actor values, got {observations.shape[-1]}")
        if self.hand == "right":
            return observations
        return observations * self.observation_signs.to(observations)

    def actions_from_policy(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.shape[-1] != 20:
            raise ValueError(f"Expected 20 actions, got {actions.shape[-1]}")
        # Both native models use the same joint coordinate signs. In particular,
        # negating abduction would reverse anatomical motion on the left hand.
        return actions


class AdaptedHandPolicy(nn.Module):
    """Frozen tensor-in/tensor-out actor, including its trained normalizer."""

    def __init__(self, actor: nn.Module, adapter: HandAdapter):
        super().__init__()
        self.actor = actor.eval().requires_grad_(False)
        self.adapter = adapter
        self.eval()

    @torch.inference_mode()
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.adapter.actions_from_policy(self.actor(self.adapter.observations_to_policy(observations)))
