# SPDX-License-Identifier: MIT
"""PPO configuration shared by the supported tasks."""

from dataclasses import dataclass

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class HandPpoRunnerCfg(RslRlOnPolicyRunnerCfg):
    initial_checkpoint: str | None = None
    """Explicit local checkpoint for continuation or staged fine-tuning."""


def velocity_ppo_cfg(variant="flat"):
    return HandPpoRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_range": (0.03, 0.5),
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=0.001),
        experiment_name=f"wuji_hand2_velocity_{variant}",
        run_name="",
        logger="tensorboard",
        num_steps_per_env=24,
        max_iterations=8000,
        save_interval=100,
        clip_actions=1.0,
    )
