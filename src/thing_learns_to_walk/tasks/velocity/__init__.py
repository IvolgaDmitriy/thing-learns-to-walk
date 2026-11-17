"""Register the three supported hand locomotion tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from thing_learns_to_walk.runner import HandOnPolicyRunner

from .env_cfgs import flat_env_cfg, raised_env_cfg, thumb_env_cfg
from .rl_cfg import velocity_ppo_cfg

TASKS = {
    "WujiHand2-Velocity-Flat": flat_env_cfg,
    "WujiHand2-Velocity-Thumb": thumb_env_cfg,
    "WujiHand2-Velocity-Raised": raised_env_cfg,
}

for task_id, factory in TASKS.items():
    variant = task_id.rsplit("-", 1)[-1].lower()
    register_mjlab_task(
        task_id=task_id,
        env_cfg=factory(),
        play_env_cfg=factory(num_envs=1, play=True),
        rl_cfg=velocity_ppo_cfg(variant),
        runner_cls=HandOnPolicyRunner,
    )
