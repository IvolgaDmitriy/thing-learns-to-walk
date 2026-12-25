"""Register the hand locomotion tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from thing_learns_to_walk.runner import HandOnPolicyRunner

from .balance.env_cfg import balance_env_cfg, balance_ppo_cfg
from .balance_v2.env_cfg import balance_v2_env_cfg, balance_v2_ppo_cfg
from .balance_v3.env_cfg import balance_v3_env_cfg, balance_v3_ppo_cfg
from .balance_v4.env_cfg import balance_v4_env_cfg, balance_v4_ppo_cfg
from .balance_v5.env_cfg import balance_v5_env_cfg, balance_v5_ppo_cfg
from .baseline.env_cfg import baseline_env_cfg
from .baseline.rl_cfg import velocity_ppo_cfg
from .dance.env_cfg import dance_env_cfg
from .dance.rl_cfg import dance_ppo_cfg
from .dance.runner import DanceOnPolicyRunner
from .flat.env_cfg import flat_env_cfg
from .flat.rl_cfg import flat_ppo_cfg
from .get_up.env_cfg import get_up_env_cfg
from .get_up.rl_cfg import get_up_ppo_cfg
from .ok.env_cfg import ok_env_cfg
from .ok.rl_cfg import ok_ppo_cfg

TASKS = {
    "WujiHand2-Baseline": baseline_env_cfg,
    "WujiHand2-Flat": flat_env_cfg,
    "WujiHand2-GetUp": get_up_env_cfg,
    "WujiHand2-Dance": dance_env_cfg,
    "WujiHand2-OK": ok_env_cfg,
    "WujiHand2-Balance": balance_env_cfg,
    "WujiHand2-Balance-v2": balance_v2_env_cfg,
    "WujiHand2-Balance-v3": balance_v3_env_cfg,
    "WujiHand2-Balance-v4": balance_v4_env_cfg,
    "WujiHand2-Balance-v5": balance_v5_env_cfg,
}

_runner_configs = {
    "WujiHand2-Baseline": velocity_ppo_cfg("baseline"),
    "WujiHand2-Flat": flat_ppo_cfg(),
    "WujiHand2-GetUp": get_up_ppo_cfg(),
    "WujiHand2-Dance": dance_ppo_cfg(),
    "WujiHand2-OK": ok_ppo_cfg(),
    "WujiHand2-Balance": balance_ppo_cfg(),
    "WujiHand2-Balance-v2": balance_v2_ppo_cfg(),
    "WujiHand2-Balance-v3": balance_v3_ppo_cfg(),
    "WujiHand2-Balance-v4": balance_v4_ppo_cfg(),
    "WujiHand2-Balance-v5": balance_v5_ppo_cfg(),
}

for task_id, factory in TASKS.items():
    register_mjlab_task(
        task_id=task_id,
        env_cfg=factory(),
        play_env_cfg=factory(num_envs=1, play=True),
        rl_cfg=_runner_configs[task_id],
        runner_cls=DanceOnPolicyRunner if task_id in ("WujiHand2-Dance", "WujiHand2-OK") else HandOnPolicyRunner,
    )
