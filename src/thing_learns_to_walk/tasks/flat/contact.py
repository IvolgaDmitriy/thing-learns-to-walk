# SPDX-License-Identifier: MIT
"""Pad/tip support classification over mjlab's native contact sensors."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg
from mjlab.utils.lab_api.math import quat_apply_inverse


def support_patch(local_pos, local_normal, axis, length, pad_normal, cfg):
    """Accept the distal pad face or rounded tip; reject the DIP and midsegment sides."""
    depth = (local_pos * axis).sum(-1)
    radial = (local_pos - depth[..., None] * axis).norm(dim=-1)
    on_pad = (
        (depth >= cfg.pad_start_fraction * length)
        & ((local_pos * pad_normal).sum(-1) >= 0)
        & ((local_normal * pad_normal).sum(-1) >= cfg.pad_normal_cos)
    )
    on_tip = (depth >= cfg.tip_start_fraction * length) & ((local_normal * axis).sum(-1) >= cfg.tip_normal_cos)
    return (on_pad | on_tip) & (depth <= cfg.tip_end_fraction * length) & (radial <= cfg.max_radius_m)


class PadContactSensor(ContactSensor):
    """Physics-rate, load-qualified support; collisions and raw contacts are retained."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        bodies, axes, lengths, normals = [], [], [], []
        for name in self.primary_names:
            if self.cfg.primary.entity:
                name = f"{self.cfg.primary.entity}/{name}"
            body = mj_model.body(name).id
            prefix = name.removesuffix("_link4")
            tip = mj_model.site(prefix + "_tip").pos.copy()
            axis = tip / np.linalg.norm(tip)
            pad_body = mj_model.body(prefix + "_tip_sensor").id
            pad_geom = mj_model.geom(prefix + "_tip_sensor_col").id
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, mj_model.body_quat[pad_body])
            center = mj_model.body_pos[pad_body] + rotation.reshape(3, 3) @ mj_model.geom_pos[pad_geom]
            normal = center - axis * np.dot(center, axis)
            if np.linalg.norm(normal) < 1e-6:
                raise ValueError("Cannot determine pad-facing direction from the pad geometry")
            bodies.append(body)
            axes.append(axis)
            lengths.append(np.linalg.norm(tip))
            normals.append(normal / np.linalg.norm(normal))
        self.body_ids = torch.tensor(bodies, device=device)
        self.axis = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.length = torch.tensor(lengths, dtype=torch.float32, device=device)
        self.pad_normal = torch.tensor(np.array(normals), dtype=torch.float32, device=device)
        self.body_pos = data.xpos
        self.body_quat = data.xquat
        shape = (data.time.shape[0], len(bodies))
        self.valid_force = torch.zeros(shape, device=device)
        self.invalid_force = torch.zeros_like(self.valid_force)
        self.loaded = torch.zeros(shape, dtype=torch.bool, device=device)
        self.qualified = torch.zeros_like(self.loaded)
        self.contact_time = torch.zeros_like(self.valid_force)
        self.unloaded_time = torch.zeros_like(self.valid_force)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        for name in ("valid_force", "invalid_force", "loaded", "qualified", "contact_time", "unloaded_time"):
            getattr(self, name)[ids] = 0

    def update(self, dt):
        super().update(dt)
        contact = self.data
        n, fingers = self.valid_force.shape
        slots = self.cfg.num_slots
        quat = self.body_quat[:, self.body_ids, None].expand(n, fingers, slots, 4)
        relative = contact.pos.view(n, fingers, slots, 3) - self.body_pos[:, self.body_ids, None]
        local_pos = quat_apply_inverse(quat, relative)
        local_normal = quat_apply_inverse(quat, contact.normal.view(n, fingers, slots, 3))
        valid = support_patch(
            local_pos,
            local_normal,
            self.axis[None, :, None],
            self.length[None, :, None],
            self.pad_normal[None, :, None],
            self.cfg,
        )
        force = contact.force.view(n, fingers, slots, 3)[..., 0].abs()
        force *= contact.found.view(n, fingers, slots) > 0
        self.valid_force[:] = (force * valid).sum(-1)
        self.invalid_force[:] = (force * ~valid).sum(-1)
        self.update_loads(dt)

    def update_loads(self, dt):
        threshold = torch.where(self.loaded, self.cfg.force_off_n, self.cfg.force_on_n)
        self.loaded[:] = self.valid_force >= threshold
        self.contact_time[:] = torch.where(self.loaded, self.contact_time + dt, 0)
        self.qualified[:] = self.loaded & (self.contact_time >= self.cfg.minimum_contact_s - 1e-6)
        self.unloaded_time[:] = torch.where(self.qualified, 0, self.unloaded_time + dt).clamp(max=10)


@dataclass
class PadContactSensorCfg(ContactSensorCfg):
    pad_start_fraction: float = 0.55
    tip_start_fraction: float = 0.85
    tip_end_fraction: float = 1.30
    pad_normal_cos: float = 0.50
    tip_normal_cos: float = 0.35
    max_radius_m: float = 0.012
    force_on_n: float = 0.15
    force_off_n: float = 0.10
    minimum_contact_s: float = 0.06

    def build(self):
        values = (
            self.pad_start_fraction,
            self.tip_start_fraction,
            self.tip_end_fraction,
            self.pad_normal_cos,
            self.tip_normal_cos,
            self.max_radius_m,
            self.force_on_n,
            self.force_off_n,
            self.minimum_contact_s,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Pad support settings must be finite")
        if not 0 < self.pad_start_fraction <= self.tip_start_fraction < self.tip_end_fraction:
            raise ValueError("Pad and tip regions need ordered positive length fractions")
        if not (0 < self.pad_normal_cos <= 1 and 0 < self.tip_normal_cos <= 1 and self.max_radius_m > 0):
            raise ValueError("Pad support needs positive normal alignment and radial bounds")
        if not 0 < self.force_off_n < self.force_on_n or self.minimum_contact_s <= 0:
            raise ValueError("Pad support needs positive contact duration and ordered force thresholds")
        return PadContactSensor(self)


def pad_contact_cfg():
    return PadContactSensorCfg(
        name="pad_contact",
        primary=ContactMatch(mode="subtree", entity="robot", pattern="right_finger[1-5]_link4"),
        secondary=ContactMatch(mode="geom", pattern="table"),
        fields=("found", "force", "pos", "normal"),
        reduce="maxforce",
        num_slots=4,
    )
