# thing-learns-to-walk

Reinforcement learning for **WujiHand 2** locomotion with
[mjlab](https://github.com/mujocolab/mjlab), inspired by
[Fingers as Legs](https://arxiv.org/abs/2609.17172).

| Baseline | Flat | GetUp |
| --- | --- | --- |
| ![Baseline hand moving forward in simulation](docs/media/baseline.gif) | ![Flat hand moving forward in simulation](docs/media/flat.gif) | ![GetUp hand righting itself and standing on its fingertips in simulation](docs/media/getup.gif) |

Baseline follows the paper’s crawling protocol. Flat adds backward commands,
pad-contact rewards and penalties for joint motion at rest. GetUp trains the hand
to right itself on the table and recover the Baseline stance.

## Install and run

```bash
uv sync --locked
uv run --locked walk-list
uv run --locked walk-train WujiHand2-Flat
uv run --locked walk-play WujiHand2-Flat --checkpoint path/to/model.pt
```

[Training, playback and evaluation](docs/workflows.md) · [Export and deployment](docs/workflows.md#export-and-deploy-flat) ·
[Task settings](docs/tasks.md) · [Policy interface](docs/policy-interface.md) ·
[Left-hand IMU collection](docs/imu-policy-check.md) · [Gravity EKF](docs/imu-ekf.md)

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
