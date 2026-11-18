# SPDX-License-Identifier: MIT
"""Optional command-level heading hold; does not modify actions or joint targets."""

import torch


class HeadingHold:
    def __init__(self, num_envs, device, gain=1.0, max_yaw_rate=0.15):
        self.gain = gain
        self.max_yaw_rate = max_yaw_rate
        self.reference = torch.zeros(num_envs, device=device)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids=None):
        self.active[slice(None) if env_ids is None else env_ids] = False

    def apply(self, command, heading, enabled, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        user = command[ids]
        current = heading[ids]
        hold = enabled[ids] & (user[..., :2].norm(dim=-1) > 1e-6) & (user[..., 2].abs() <= 1e-6)
        # Capture heading on entry. A turn or stop releases the reference, so
        # the next translation starts along the user's newly chosen heading.
        capture = ~self.active[ids] | ~hold
        self.reference[ids] = torch.where(capture, current, self.reference[ids])
        self.active[ids] = hold
        difference = self.reference[ids] - current
        error = torch.atan2(difference.sin(), difference.cos())
        correction = (self.gain * error).clamp(-self.max_yaw_rate, self.max_yaw_rate)
        result = command.clone()
        result[ids, 2] = user[..., 2] + torch.where(hold, correction, 0.0)
        return result
