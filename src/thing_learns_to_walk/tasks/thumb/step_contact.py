# SPDX-License-Identifier: MIT
"""Accumulate full footfall cycles at physics rate without losing brief contacts."""

from dataclasses import dataclass

import torch
from mjlab.sensor.contact_sensor import ContactSensor, ContactSensorCfg


class StepCycles:
    def __init__(self, shape, device, min_air_s=0.06, min_load_n=0.15):
        self.min_air_s = min_air_s
        self.min_load_n = min_load_n
        self.count = torch.zeros(shape, dtype=torch.long, device=device)
        self.support_seen = torch.zeros(shape, dtype=torch.bool, device=device)
        self.flight_seen = torch.zeros_like(self.support_seen)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.count[ids] = 0
        self.support_seen[ids] = False
        self.flight_seen[ids] = False

    def update(self, touching, force, continuous_air_time):
        loaded = touching & (force.norm(dim=-1) >= self.min_load_n)
        self.flight_seen |= ~touching & (continuous_air_time >= self.min_air_s - 1e-6) & self.support_seen
        completed = self.flight_seen & loaded
        self.count += completed
        self.flight_seen &= ~completed
        self.support_seen |= loaded


class StepContactSensor(ContactSensor):
    """The same MuJoCo sensors and contact fields, with additional Torch counters."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        if self.cfg.num_slots != 1 or self._air_time_state is None:
            raise ValueError("Step counting needs one slot and track_air_time=True")
        self.cycles = StepCycles(
            self._air_time_state.current_air_time.shape,
            device,
            self.cfg.min_step_air_s,
            self.cfg.min_step_load_n,
        )

    def update(self, dt):
        super().update(dt)
        # scene.update calls this after every physics substep, before reward queries.
        contact = self._extract_sensor_data()
        self.cycles.update(
            contact.found > 0,
            contact.force,
            self._air_time_state.current_air_time,
        )

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.cycles.reset(env_ids)


@dataclass(kw_only=True)
class StepContactSensorCfg(ContactSensorCfg):
    min_step_air_s: float = 0.06
    min_step_load_n: float = 0.15

    def build(self):
        return StepContactSensor(self)
