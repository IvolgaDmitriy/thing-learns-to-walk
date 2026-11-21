"""mjlab PPO runner with policy compatibility and experiment provenance."""

import json
import os
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner

from .policy import checkpoint_interface, file_sha256, policy_interface, validate_interface


def _git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


class HandOnPolicyRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        initial_checkpoint = train_cfg.get("initial_checkpoint")
        if initial_checkpoint is not None and train_cfg.get("resume"):
            raise ValueError("Use either initial_checkpoint or mjlab resume, not both")
        super().__init__(env, train_cfg, log_dir, device)
        self.log_dir = log_dir
        self.interface = policy_interface(env.unwrapped.cfg)
        self.parent_checkpoint = None
        if log_dir is not None and int(os.environ.get("RANK", "0")) == 0:
            package = Path(__file__).parent
            self.provenance = {
                "python": platform.python_version(),
                "versions": {name: version(name) for name in ("mjlab", "torch", "mujoco", "mujoco-warp", "rsl-rl-lib")},
                "seed": train_cfg["seed"],
                "variant": env.unwrapped.cfg.policy_variant,
                "revision": _git("rev-parse", "HEAD"),
                "git_status": _git("status", "--porcelain"),
                "source_sha256": {
                    str(path.relative_to(package)): file_sha256(path) for path in sorted(package.rglob("*.py"))
                },
                "policy_interface": self.interface,
            }
            self._write_provenance()
            source_dir = Path(log_dir) / "task_source"
            for source in package.rglob("*.py"):
                target = source_dir / source.relative_to(package)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
            lock = package.parents[1] / "uv.lock"
            if lock.is_file():
                shutil.copy2(lock, Path(log_dir) / "uv.lock")
            self.add_git_repo_to_log(__file__)
        if initial_checkpoint is not None:
            self.load(initial_checkpoint)

    def _write_provenance(self):
        if self.log_dir is not None and hasattr(self, "provenance"):
            root = Path(self.log_dir)
            root.mkdir(parents=True, exist_ok=True)
            (root / "provenance.json").write_text(json.dumps(self.provenance, indent=2) + "\n")

    def save(self, path, infos=None):
        super().save(
            path,
            infos={**(infos or {}), "policy_interface": self.interface, "parent_checkpoint": self.parent_checkpoint},
        )

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        try:
            if self.env.unwrapped.cfg.hand_side != "right":
                raise ValueError("Policies must be trained on the right hand; use the hand adapter for left playback")
            return super().learn(num_learning_iterations, init_at_random_ep_len)
        except BaseException:
            self.env.close()
            raise
        finally:
            writer = self.logger.writer
            if writer is not None and hasattr(writer, "close"):
                writer.close()

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        validate_interface(self.interface, checkpoint_interface(Path(path), checkpoint))
        self.parent_checkpoint = {"name": Path(path).name, "sha256": file_sha256(Path(path))}
        if hasattr(self, "provenance"):
            self.provenance["parent_checkpoint"] = self.parent_checkpoint
            self._write_provenance()
        return super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location or self.device)
