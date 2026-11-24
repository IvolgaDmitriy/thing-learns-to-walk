# thing-learns-to-walk

Reinforcement learning for **WujiHand 2** locomotion with
[mjlab](https://github.com/mujocolab/mjlab), inspired by
[Fingers as Legs](https://arxiv.org/abs/2609.17172).
The published crawling protocol forms Baseline; Flat extends it with bidirectional
commands, a larger privileged critic and experiments in finger support and quiet stopping.
Both support training, interactive playback and evaluation.

## Install and run

```bash
uv sync --locked
uv run --locked walk-list
uv run --locked walk-train WujiHand2-Flat --env.scene.num-envs 4096
uv run --locked walk-play WujiHand2-Flat --checkpoint path/to/model.pt --heading-hold
```

Train on the right hand; add `--hand left` to `walk-play` to use the same frozen
checkpoint on the left hand through the observation/action adapter.

Task configurations and rewards are detailed in [Tasks and rewards](docs/tasks.md).
The [workflow guide](docs/workflows.md) covers setup, training, playback and evaluation.

## Development

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

[Architecture](docs/tasks.md#implementation) · [Policy interface](docs/policy-interface.md)

## Acknowledgments

- Amirhossein Kazemipour, Hehui Zheng and Robert Katzschmann for
  [Fingers as Legs](https://arxiv.org/abs/2609.17172). This repository is not the
  paper's official code; it implements the reported crawling settings with
  explicit modeling assumptions described in the task guide.
- [mjlab](https://github.com/mujocolab/mjlab) for the simulation and training framework.
- [Wuji Technology](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702/hand2/hand2_2/body)
  for the Hand 2 description and meshes, with their original
  [MIT license and copyright](src/thing_learns_to_walk/assets/wuji_hand2/LICENSE).
- [anymal_c_velocity](https://github.com/mujocolab/anymal_c_velocity) and
  [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) for task-package
  and workflow examples.
