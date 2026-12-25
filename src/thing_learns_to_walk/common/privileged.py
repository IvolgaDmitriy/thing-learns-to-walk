# SPDX-License-Identifier: MIT
"""Critic-only dynamics and controller state; no changes to actor inputs."""

from dataclasses import asdict

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse

from .schedule import randomization_state

PRIVILEGED_DIM = 169
PRIVILEGED_SCHEMA = 1


class PrivilegedHandState:
    """A fixed 169-value block supplementing the existing 96 critic observations."""

    def __init__(self, cfg, env):
        del cfg
        self.robot = env.scene["robot"]
        self.palm = self.robot.indexing.root_body_id
        local_geom = self.robot.find_geoms("right_finger1_link4_col")[0][0]
        self.geom = self.robot.indexing.geom_ids[local_geom]
        self.ctrl = self.robot.indexing.ctrl_ids
        default = env.sim.get_default_field
        self.mass = default("body_mass")[self.palm]
        self.com = default("body_ipos")[self.palm]
        self.inertia_trace = default("body_inertia")[self.palm].sum().clamp_min(1e-9)
        self.kp = default("actuator_gainprm")[self.ctrl, 0].clamp_min(1e-9)
        self.kd = (-default("actuator_biasprm")[self.ctrl, 2]).clamp_min(1e-9)
        self.effort = default("actuator_forcerange")[self.ctrl].abs().amax(-1).clamp_min(1e-9)

    def __call__(self, env):
        if not env.cfg.privileged_critic:
            return torch.zeros(env.num_envs, PRIVILEGED_DIM, device=env.device)
        model = env.sim.model
        robot = self.robot.data
        state = randomization_state(env)

        def worlds(value):
            return value.expand(env.num_envs, *value.shape[1:])

        rotation = matrix_from_quat(worlds(model.body_iquat[:, self.palm]))
        inertia = worlds(model.body_inertia[:, self.palm])
        tensor = rotation @ torch.diag_embed(inertia) @ rotation.transpose(-1, -2)
        tensor = tensor[:, (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)] / self.inertia_trace
        mass = worlds(model.body_mass[:, self.palm, None]) / self.mass
        com = 100 * (worlds(model.body_ipos[:, self.palm]) - self.com)  # cm in the palm frame.
        kp = worlds(model.actuator_gainprm[:, self.ctrl, 0]) / self.kp
        kd = -worlds(model.actuator_biasprm[:, self.ctrl, 2]) / self.kd
        effort = worlds(model.actuator_forcerange[:, self.ctrl]).abs().amax(-1) / self.effort
        friction = worlds(model.geom_friction[:, self.geom, :1])
        target = env.action_manager.get_term("joint_pos").target - robot.default_joint_pos
        filtered = robot.data.ctrl[:, self.ctrl] - robot.default_joint_pos
        wrench = robot.body_external_wrench[:, 0]
        local_wrench = torch.cat(
            (
                quat_apply_inverse(robot.root_link_quat_w, wrench[:, :3]),
                quat_apply_inverse(robot.root_link_quat_w, wrench[:, 3:]),
            ),
            dim=-1,
        )
        pulse = env.event_manager.cfg.get("palm_disturbances")
        if pulse is None:
            timers = torch.zeros(env.num_envs, 4, device=env.device)
        else:
            pulse = pulse.func
            timers = torch.stack(
                (pulse.push.remaining, pulse.push.cooldown, pulse.load.remaining, pulse.load.cooldown), -1
            )
            timers *= (state.levels * state.cfg.disturbance_scale > 0)[:, None]
        return torch.cat(
            (
                robot.joint_vel,
                target,
                filtered,
                mass,
                com,
                tensor,
                friction,
                kp,
                kd,
                effort,
                state.joint_bias,
                state.gravity_bias,
                state.gyro_bias,
                state.delays[:, None] / max(1, env.cfg.nominal_motor_delay_steps),
                local_wrench,
                timers,
                state.levels[:, None],
            ),
            dim=-1,
        )


def randomization_snapshot(env):
    """Record actual initial samples for paired nominal/randomized evaluations."""
    robot = env.scene["robot"]
    state = randomization_state(env)
    palm = robot.indexing.root_body_id
    geoms = robot.indexing.geom_ids
    controls = robot.indexing.ctrl_ids

    def field(name, ids):
        value = getattr(env.sim.model, name)[:, ids]
        return value.expand(env.num_envs, *value.shape[1:]).cpu().tolist()

    snapshot = {
        "profile": env.cfg.randomization_profile,
        "settings": asdict(env.cfg.randomization),
        "imu_settings": asdict(env.cfg.imu),
        "stage_steps": state.stage_steps,
        "level_by_env": state.levels.cpu().tolist(),
        "palm_mass_kg": field("body_mass", palm),
        "palm_com_m": field("body_ipos", palm),
        "palm_principal_inertia_kg_m2": field("body_inertia", palm),
        "palm_inertia_quaternion_wxyz": field("body_iquat", palm),
        "sliding_friction": env.sim.model.geom_friction[:, geoms, 0].expand(env.num_envs, -1).cpu().tolist(),
        "kp": env.sim.model.actuator_gainprm[:, controls, 0].expand(env.num_envs, -1).cpu().tolist(),
        "kd": (-env.sim.model.actuator_biasprm[:, controls, 2]).expand(env.num_envs, -1).cpu().tolist(),
        "effort_limits": field("actuator_forcerange", controls),
        "joint_bias_rad": state.joint_bias.cpu().tolist(),
        "gravity_bias": state.gravity_bias.cpu().tolist(),
        "gravity_bias_quaternion_wxyz": state.gravity_bias_quat.cpu().tolist(),
        "gyro_bias_rad_s": state.gyro_bias.cpu().tolist(),
        "command_delay_physics_steps": state.delays.cpu().tolist(),
    }
    if "dorsal_payload" in robot.body_names:
        payload_ids, _ = robot.find_bodies("dorsal_payload")
        payload = robot.indexing.body_ids[payload_ids]
        snapshot["payload_mass_kg"] = field("body_mass", payload)
        snapshot["payload_com_m"] = field("body_ipos", payload)
    return snapshot
