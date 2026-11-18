"""Train using mjlab's CLI and launcher, with a selectable hand model."""

import argparse
import sys
from dataclasses import dataclass, replace
from typing import Literal

import mjlab
import tyro
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab.tasks.registry import list_tasks

from thing_learns_to_walk.tasks import TASKS


@dataclass(frozen=True)
class HandTrainConfig(TrainConfig):
    hand: Literal["right", "left"] = "right"


def main():
    maybe_print_top_level_help("train")
    chosen_task, remaining = tyro.cli(
        tyro.extras.literal_type_from_choices(list_tasks()),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    # Select the task configuration before tyro applies the usual mjlab
    # overrides, so all overrides and distributed workers see the same model.
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--hand", choices=("right", "left"), default="right")
    selected, _ = selector.parse_known_args(remaining)
    base = TrainConfig.from_task(chosen_task)
    if chosen_task not in TASKS:
        raise ValueError(f"Unsupported hand task: {chosen_task}")
    default = HandTrainConfig(
        **vars(replace(base, env=TASKS[chosen_task](hand_side=selected.hand))), hand=selected.hand
    )
    args = tyro.cli(
        HandTrainConfig,
        args=remaining,
        default=default,
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
    main()
