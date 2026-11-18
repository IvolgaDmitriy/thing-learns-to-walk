# SPDX-License-Identifier: MIT
"""Thumb clearance and load-transfer rewards, with physics-rate step accounting.

These objectives are Hand 2 experiments beyond the paper's footprint objective.
"""

import mujoco
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse
from scipy.spatial import ConvexHull

from thing_learns_to_walk.tasks.baseline import mdp
from thing_learns_to_walk.tasks.baseline.locomotion import LiftReward, lift_anneal_scale


class ThumbClearance:
    """Exact lowest vertex of the two distal collision hulls above the flat floor.

    Site height changes with distal-link rotation and is not ground clearance.
    A support-function dot product avoids expanding all vertices to world XYZ.
    """

    def __init__(self, env):
        robot = env.scene["robot"]
        self.ids, names = robot.find_geoms(("right_finger1_link4_col", "right_finger1_tip_sensor_col"))
        if len(names) != 2:
            raise ValueError("Expected the thumb distal and pad collision meshes")
        model = env.sim.mj_model
        self.vertices = []
        for local_id in self.ids:
            geom = int(robot.data.indexing.geom_ids[local_id])
            if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError("Thumb clearance expects mesh collision geometry")
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points = model.mesh_vert[start : start + count]
            points = points[ConvexHull(points).vertices]
            self.vertices.append(torch.tensor(points.copy(), device=env.device, dtype=torch.float32))
        self.up = torch.zeros(env.num_envs, 3, device=env.device)
        self.up[:, 2] = 1

    def __call__(self, env):
        robot = env.scene["robot"].data
        positions, rotations = robot.geom_pos_w[:, self.ids], robot.geom_quat_w[:, self.ids]
        heights = []
        for i, points in enumerate(self.vertices):
            vertical = quat_apply_inverse(rotations[:, i], self.up)
            heights.append(positions[:, i, 2] + (vertical @ points.T).amin(-1))
        return torch.stack(heights, dim=-1).amin(-1) - env.scene.env_origins[:, 2]


class ThumbClearanceLiftReward(LiftReward):
    """Spectral lift scaled by real clearance and physics-rate continuous flight."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.clearance = ThumbClearance(env)

    def __call__(self, env, asset_cfg, offset, hold_steps=24000, clearance_m=0.006, air_s=0.06):
        super().__call__(env, asset_cfg, offset, hold_steps)
        fraction = ((self.z[:, 0].norm(dim=-1) - 0.005) / 0.01).clamp(0, 1)
        contact = env.scene["finger_contact"].data
        height = (self.clearance(env) / clearance_m).clamp(0, 1)
        duration = (contact.current_air_time[:, 0] / air_s).clamp(0, 1)
        supported = (contact.force[:, 1:].norm(dim=-1) >= 0.15).sum(-1) >= 2
        gate = (contact.found[:, 0] == 0) & self.contact_seen[:, 0] & supported & mdp.moving_command(env)
        return 0.015 * fraction.square() * (3 - 2 * fraction) * height * duration * gate * lift_anneal_scale(hold_steps)


class ThumbStepCycleCost:
    def __init__(self, cfg, env):
        self.age = torch.zeros(env.num_envs, device=env.device)
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.command = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.age[ids] = 0
        self.count[ids] = 0
        self.command[ids] = 0

    def __call__(self, env, grace_cycles=1.5):
        command = env.command_manager.get_command("twist")
        moving = mdp.moving_command(env)
        changed = (command != self.command).any(-1) | ~moving
        current = env.scene["finger_contact"].cycles.count[:, 0]
        self.age[changed] = 0
        self.count[changed] = current[changed]
        self.command[:] = command
        completed = current > self.count
        self.age[:] = torch.where(completed, 0, self.age + env.step_dt)
        self.count[:] = current
        speed = torch.maximum(command[:, :2].norm(dim=-1), 0.07 * command[:, 2].abs())
        frequency = 1 + 2.5 * ((speed - 0.02) / 0.14).clamp(0, 1)
        return (self.age * frequency - grace_cycles).clamp(0, 1) * moving


class ThumbCycleUnloadingCost(ThumbStepCycleCost):
    def __call__(self, env, grace_cycles=1.5):
        overdue = super().__call__(env, grace_cycles)
        force = env.scene["finger_contact"].data.force.norm(dim=-1)
        return overdue * force[:, 0] / force.sum(-1).clamp_min(1.0)
