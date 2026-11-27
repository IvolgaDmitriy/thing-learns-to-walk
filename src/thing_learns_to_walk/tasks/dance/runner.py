# SPDX-License-Identifier: MIT
"""Archive the reference and retain BeyondMimic adaptive-sampling state."""

import os
import shutil
from pathlib import Path

from thing_learns_to_walk.policy import file_sha256
from thing_learns_to_walk.runner import HandOnPolicyRunner


class DanceOnPolicyRunner(HandOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", registry_name=None):
        super().__init__(env, train_cfg, log_dir, device)
        if log_dir is not None and int(os.environ.get("RANK", "0")) == 0:
            source = Path(env.unwrapped.cfg.commands["motion"].motion_file)
            destination = Path(log_dir) / "motion/reference.npz"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            sidecar = source.with_suffix(".source.json")
            destination_sidecar = destination.with_suffix(".source.json")
            if sidecar.is_file() and sidecar.resolve() != destination_sidecar.resolve():
                shutil.copy2(sidecar, destination_sidecar)
            self.provenance["motion_reference"] = {
                "file": "motion/reference.npz",
                "sha256": file_sha256(destination),
                "registry_name": registry_name,
            }
            self._write_provenance()

    def save(self, path, infos=None):
        state = self.env.unwrapped.command_manager.get_term("motion").sampling_state_dict()
        super().save(path, infos={**(infos or {}), "motion_sampling_state": state})

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        if load_cfg is None or load_cfg.get("critic"):
            state = (infos or {}).get("motion_sampling_state")
            if state is not None:
                self.env.unwrapped.command_manager.get_term("motion").load_sampling_state_dict(state)
        return infos
