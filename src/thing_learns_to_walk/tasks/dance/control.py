# SPDX-License-Identifier: MIT
"""Reference-phase reset of the existing incremental action and filtered drive."""

from dataclasses import dataclass

import torch

from thing_learns_to_walk.tasks.baseline.locomotion import (
    FilteredPositionActuator,
    FilteredPositionActuatorCfg,
    IncrementalPositionAction,
    IncrementalPositionActionCfg,
)


class DancePositionAction(IncrementalPositionAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        # The policy observed phase t. Score the resulting physics state against
        # t+dt, rather than rewarding a one-frame-delayed copy of the motion.
        self._env.command_manager.get_term("motion").prepare_physics_step()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.target[ids] = self._entity.data.joint_pos[ids][:, self._target_ids]
        self._processed_actions[ids] = self.target[ids]
        self._entity.set_joint_position_target(self.target[ids], joint_ids=self._target_ids, env_ids=env_ids)


@dataclass(kw_only=True)
class DancePositionActionCfg(IncrementalPositionActionCfg):
    def build(self, env):
        return DancePositionAction(self, env)


class DancePositionActuator(FilteredPositionActuator):
    def edit_spec(self, spec, target_names):
        super().edit_spec(spec, target_names)
        for actuator in self._mjs_actuators:
            actuator.gainprm[0] = self.cfg.kp
            actuator.biasprm[1] = -self.cfg.kp
            actuator.biasprm[2] = -self.cfg.kd

    def reset(self, env_ids=None):
        super().reset(env_ids)
        # MotionCommand calls robot.reset() AFTER writing the reference state.
        # Seed both the 3 Hz filter and transport buffer from that exact phase,
        # rather than replaying zeros or the standing pose for the first 20 ms.
        positions = self.entity.data.joint_pos[:, self.target_ids]
        ids = torch.arange(len(positions), device=positions.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(len(positions), device=positions.device)[ids]
        self.filtered[ids] = positions[ids]
        self.initialized[ids] = True
        if self._delay_buffer is not None:
            seed = torch.stack((positions, torch.zeros_like(positions), torch.zeros_like(positions)), dim=-1)
            if self._delay_buffer.is_initialized:
                self._delay_buffer.backfill(seed, ids)
            else:
                self._delay_buffer.append(seed)


@dataclass(kw_only=True)
class DancePositionActuatorCfg(FilteredPositionActuatorCfg):
    kp: float = 1.0
    kd: float = 0.03

    def build(self, entity, target_ids, target_names):
        return DancePositionActuator(self, entity, target_ids, target_names)
