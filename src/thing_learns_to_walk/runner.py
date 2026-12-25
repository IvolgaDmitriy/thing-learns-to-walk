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
        mode = train_cfg.get("initial_checkpoint_mode", "resume")
        if mode == "finetune" and initial_checkpoint is None:
            raise ValueError("Finetune requires an explicit initial_checkpoint; use resume for an existing stage")
        if train_cfg.get("freeze_actor_normalizer") and initial_checkpoint is None and not train_cfg.get("resume"):
            raise ValueError("Scratch training requires learning actor normalization; freezing requires a checkpoint")
        self.initialization_mode = (
            mode if initial_checkpoint is not None else "resume" if train_cfg.get("resume") else "scratch"
        )
        super().__init__(env, train_cfg, log_dir, device)
        self.log_dir = log_dir
        self.interface = policy_interface(env.unwrapped.cfg, self.alg.get_policy())
        from .common.privileged import PRIVILEGED_SCHEMA

        self.critic_interface = {
            "privileged_schema": getattr(
                env.unwrapped.cfg.observations["critic"].terms["domain_state"].func,
                "privileged_schema",
                PRIVILEGED_SCHEMA,
            )
            if "domain_state" in env.unwrapped.cfg.observations["critic"].terms
            else 0,
            "observations": train_cfg["obs_groups"]["critic"],
            "state_shapes": {key: list(value.shape) for key, value in self.alg.save()["critic_state_dict"].items()},
        }
        self.parent_checkpoint = None
        if log_dir is not None and int(os.environ.get("RANK", "0")) == 0:
            package = Path(__file__).parent
            self.provenance = {
                "python": platform.python_version(),
                "versions": {name: version(name) for name in ("mjlab", "torch", "mujoco", "mujoco-warp", "rsl-rl-lib")},
                "seed": train_cfg["seed"],
                "variant": env.unwrapped.cfg.policy_variant,
                "initialization_mode": self.initialization_mode,
                "revision": _git("rev-parse", "HEAD"),
                "git_status": _git("status", "--porcelain"),
                "source_sha256": {
                    str(path.relative_to(package)): file_sha256(path) for path in sorted(package.rglob("*.py"))
                },
                "policy_interface": self.interface,
                "critic_interface": self.critic_interface,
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
            self.load(initial_checkpoint, load_cfg={"actor": True} if mode == "finetune" else None)
        if train_cfg.get("freeze_actor_normalizer"):
            # RSL-RL explicitly calls update() during rollouts, even after eval().
            self.alg.get_policy().obs_normalizer.until = 0

    def _write_provenance(self):
        if self.log_dir is not None and hasattr(self, "provenance"):
            root = Path(self.log_dir)
            root.mkdir(parents=True, exist_ok=True)
            (root / "provenance.json").write_text(json.dumps(self.provenance, indent=2) + "\n")

    def save(self, path, infos=None):
        state = {}
        env = self.env.unwrapped
        if env.cfg.policy_variant in ("balance_v4", "balance_v5") and env.cfg.randomization.mode == "curriculum":
            term = env.command_manager.get_term("twist")
            state["balance_stages"] = term.stage.cpu()
            if env.cfg.policy_variant == "balance_v5":
                state["balance_passes"] = term.passed.cpu()
        if hasattr(self.env.unwrapped.cfg, "randomization"):
            from .common.schedule import randomization_state

            state["randomization_state"] = randomization_state(self.env.unwrapped).state_dict()
        super().save(
            path,
            infos={
                **(infos or {}),
                **state,
                "policy_interface": self.interface,
                "critic_interface": self.critic_interface,
                "parent_checkpoint": self.parent_checkpoint,
                "initialization_mode": self.initialization_mode,
            },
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
        if load_cfg is None or load_cfg.get("critic"):
            stored = (checkpoint.get("infos") or {}).get("critic_interface")
            if stored is not None:
                # Tuples in Python configurations may be represented as lists in JSON.
                compatible = json.dumps(stored, sort_keys=True) == json.dumps(self.critic_interface, sort_keys=True)
            else:
                compatible = self.critic_interface["privileged_schema"] == 0
            if not compatible:
                raise ValueError(
                    "Checkpoint critic is incompatible with this training configuration. "
                    "For a new adaptation stage use --agent.initial-checkpoint PATH "
                    "--agent.initial-checkpoint-mode finetune; this loads only the compatible actor."
                )
        self.parent_checkpoint = {"name": Path(path).name, "sha256": file_sha256(Path(path))}
        if self.initialization_mode == "scratch":
            self.initialization_mode = "resume" if load_cfg is None or load_cfg.get("critic") else "actor_only"
        if hasattr(self, "provenance"):
            self.provenance["parent_checkpoint"] = self.parent_checkpoint
            self.provenance["initialization_mode"] = self.initialization_mode
            self._write_provenance()
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location or self.device)
        if hasattr(self.env.unwrapped.cfg, "randomization"):
            from .common.schedule import randomization_state

            state = randomization_state(self.env.unwrapped)
            state.load_state_dict((infos or {}).get("randomization_state", {"origin_step": 0}))
            env = self.env.unwrapped
            if env.cfg.policy_variant in ("balance_v4", "balance_v5") and (load_cfg is None or load_cfg.get("critic")):
                from .tasks.balance_v4.curriculum import practice, training

                if training(env):
                    term = practice(env)
                    stages = (infos or {}).get("balance_stages")
                    if stages is None or stages.shape != term.stage.shape:
                        raise ValueError("Balance resume requires saved stages and the original number of worlds")
                    if (stages < 0).any() or (stages >= len(term.table)).any():
                        raise ValueError("Invalid balance stage in checkpoint")
                    passes = (infos or {}).get("balance_passes")
                    if env.cfg.policy_variant == "balance_v5":
                        if (
                            not isinstance(passes, torch.Tensor)
                            or passes.shape != term.passed.shape
                            or passes.dtype != torch.bool
                        ):
                            raise ValueError("Balance v5 resume requires saved directional results from v5")
                        term.passed.copy_(passes)
                        term.last_result.fill_(-1)
                    elif passes is not None:
                        raise ValueError("Cannot resume a Balance v5 curriculum with Balance v4")
                    term.stage.copy_(stages)
                    term.steps.zero_()
            # Model properties are resampled at the restored stage, not stage zero.
            self.env.reset()
        return infos
