# SPDX-License-Identifier: MIT
"""Extend mjlab's BeyondMimic reference command for a looping five-finger dance."""

import math
from dataclasses import dataclass

import torch
from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .motion import BODY_FIELDS, JOINT_FIELDS, mirror_reference, read_reference, validate_reference_kinematics


class DanceMotionCommand(MotionCommand):
    read_reference = staticmethod(read_reference)
    mirror_reference = staticmethod(mirror_reference)

    def __init__(self, cfg, env):
        robot = env.scene[cfg.entity_name]
        arrays = self.read_reference(
            cfg.motion_file,
            robot.joint_names,
            robot.body_names,
            robot.data.joint_pos_limits[0].detach().cpu().numpy(),
            env.step_dt,
        )
        if cfg.anchor_body_name != "right_palm_link" or cfg.body_names[0] != cfg.anchor_body_name:
            raise ValueError("Dance tracking requires the palm as the first tracked body and reset anchor")
        if env.cfg.hand_side == "left":
            arrays = self.mirror_reference(arrays, env.step_dt)
        validate_reference_kinematics(arrays, robot, env.sim.mj_model)
        # Reuse mjlab's ghost/scrubber, adaptive sampling, metrics and reset path.
        # The native loader is replaced by the validated arrays below so its
        # duplicate endpoint and the optional physical left conversion agree.
        super().__init__(cfg, env)
        for name in JOINT_FIELDS:
            setattr(self.motion, name, torch.as_tensor(arrays[name], dtype=torch.float32, device=self.device))
        for name in BODY_FIELDS:
            tensor = torch.as_tensor(arrays[name], dtype=torch.float32, device=self.device)
            setattr(self.motion, "_" + name, tensor)
            setattr(self.motion, name, tensor[:, self.body_indexes])
        self.motion.time_step_total = len(arrays["joint_pos"])
        self.tip_reference = torch.as_tensor(arrays["tip_pos_w"], dtype=torch.float32, device=self.device)
        self.support_reference = torch.as_tensor(arrays["support_mask"], dtype=torch.bool, device=self.device)
        self.tip_ids = robot.find_sites(tuple(f"right_finger{f}_tip" for f in range(1, 6)), preserve_order=True)[0]
        self.distal_ids = robot.find_bodies(tuple(f"right_finger{f}_link4" for f in range(1, 6)), preserve_order=True)[
            0
        ]
        self._advance = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        self._reference_prepared = False

    @property
    def phase(self):
        return self.time_steps.float() / self.motion.time_step_total

    @property
    def command(self):
        angle = 2 * math.pi * self.phase
        return torch.cat((angle.sin()[:, None], angle.cos()[:, None], self.joint_pos, self.joint_vel), dim=-1)

    @property
    def tip_pos_w(self):
        return self.tip_reference[self.time_steps] + self._env.scene.env_origins[:, None]

    @property
    def support_mask(self):
        return self.support_reference[self.time_steps]

    @property
    def robot_tip_pos_w(self):
        return self.robot.data.site_pos_w[:, self.tip_ids]

    def target_tips_in_palm(self):
        quat = self.robot_anchor_quat_w[:, None].expand(-1, 5, -1)
        return quat_apply_inverse(quat, self.tip_pos_w - self.robot_anchor_pos_w[:, None]).flatten(1)

    def _write_reference_state_to_sim(self, env_ids, *args):
        super()._write_reference_state_to_sim(env_ids, *args)
        # Action reset precedes command reset in mjlab. Repeat it after the
        # reference write so accumulated targets match the sampled phase.
        self._env.action_manager.get_term("joint_pos").reset(env_ids)

    def compute(self, dt, env_ids=None):
        self._advance.zero_()
        if env_ids is None:
            self._advance[:] = dt > 0
        else:
            self._advance[env_ids] = dt > 0
        if self._reference_prepared:
            # Actions already advanced the reference before the physics step.
            # In particular, do not advance newly reset worlds a second time.
            self._advance.zero_()
            self._reference_prepared = False
        super().compute(dt, env_ids)

    def prepare_physics_step(self):
        """Advance once before physics so rewards and returned observations agree."""
        if self._reference_prepared:
            raise RuntimeError("Dance reference was prepared twice without a command update")
        self.time_steps[:] = (self.time_steps + 1) % self.motion.time_step_total
        self._reference_prepared = True

    def _update_command(self, env_ids=None):
        # The closed clip wraps in reference space only. Never teleport the
        # simulated hand at the seam, and never advance dt=0 reset frames.
        self.time_steps[:] = (self.time_steps + self._advance.long()) % self.motion.time_step_total
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()
        self.update_relative_body_poses()
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count.mul_(1 - self.cfg.adaptive_alpha)
            self.bin_failed_count.add_(self._current_bin_failed, alpha=self.cfg.adaptive_alpha)
            self._current_bin_failed.zero_()

    def sampling_state_dict(self):
        return {"version": 1, "bin_failed_count": self.bin_failed_count.detach().cpu().clone()}

    def load_sampling_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError("Unsupported dance adaptive-sampling checkpoint version")
        values = torch.as_tensor(state["bin_failed_count"], device=self.device)
        if values.shape != self.bin_failed_count.shape or not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Dance adaptive-sampling bins are incompatible with this clip")
        self.bin_failed_count.copy_(values)
        self._current_bin_failed.zero_()


@dataclass(kw_only=True)
class DanceMotionCommandCfg(MotionCommandCfg):
    def build(self, env):
        return DanceMotionCommand(self, env)
