# SPDX-License-Identifier: MIT
"""Flat's startup preload, using the inherited drive and command delay."""

from dataclasses import dataclass

import torch

from thing_learns_to_walk.tasks.baseline.locomotion import FilteredPositionActuator, FilteredPositionActuatorCfg


class PreloadedPositionActuator(FilteredPositionActuator):
    def compute(self, cmd):
        if self.cfg.preload_on_reset:
            nominal = self.entity.data.default_joint_pos[:, self.target_ids]
            self.filtered[:] = torch.where(self.initialized, self.filtered, nominal)
            self.initialized[:] = True
        return super().compute(cmd)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not self.cfg.preload_on_reset:
            return
        nominal = self.entity.data.default_joint_pos[:, self.target_ids]
        ids = torch.arange(len(nominal), device=nominal.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(len(nominal), device=nominal.device)[ids]
        self.filtered[ids] = nominal[ids]
        self.initialized[ids] = True
        if self._delay_buffer is not None:
            # The transport buffer must also contain the reset target; an empty
            # buffer can otherwise replay zero targets during the first 20 ms.
            seed = torch.stack((nominal, torch.zeros_like(nominal), torch.zeros_like(nominal)), dim=-1)
            if self._delay_buffer.is_initialized:
                self._delay_buffer.backfill(seed, ids)
            else:
                self._delay_buffer.append(seed)


@dataclass(kw_only=True)
class PreloadedPositionActuatorCfg(FilteredPositionActuatorCfg):
    preload_on_reset: bool = True
    """Start the filter at the reset target, preserving static servo preload."""

    def build(self, entity, target_ids, target_names):
        return PreloadedPositionActuator(self, entity, target_ids, target_names)
