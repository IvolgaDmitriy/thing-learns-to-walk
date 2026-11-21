"""Register the hand locomotion tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from thing_learns_to_walk.common.runner_cfg import robustness_ppo_cfg
from thing_learns_to_walk.runner import HandOnPolicyRunner

from .baseline.env_cfg import baseline_env_cfg
from .baseline.rl_cfg import velocity_ppo_cfg
from .flat.env_cfg import flat_env_cfg

TASKS = {
    "WujiHand2-Baseline": baseline_env_cfg,
    "WujiHand2-Flat": flat_env_cfg,
}

for task_id, factory in TASKS.items():
    variant = task_id.rsplit("-", 1)[-1].lower()
    register_mjlab_task(
        task_id=task_id,
        env_cfg=factory(),
        play_env_cfg=factory(num_envs=1, play=True),
        rl_cfg=velocity_ppo_cfg(variant) if variant == "baseline" else robustness_ppo_cfg(variant),
        runner_cls=HandOnPolicyRunner,
    )
