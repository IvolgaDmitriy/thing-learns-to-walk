# thing-learns-to-walk

Reinforcement learning for **WujiHand 2** locomotion with
[mjlab](https://github.com/mujocolab/mjlab), inspired by
[Fingers as Legs: Learning Self-Supported Locomotion and Manipulation with an Anthropomorphic Hand](https://arxiv.org/abs/2609.17172).

**Simulation**

| GetUp | Baseline | Flat | Dance |
| --- | --- | --- | --- |
| ![GetUp hand righting itself and standing on its fingertips in simulation](docs/media/getup.gif) | ![Baseline hand moving forward in simulation](docs/media/baseline.gif) | ![Flat hand moving forward in simulation](docs/media/flat.gif) | ![Trained hand policy performing the dance in simulation](docs/media/dance.gif) |

**Real hardware**

| GetUp | Walk (work in progress) | Dance |
| --- | --- | --- |
| ![Real WujiHand 2 righting itself and standing on its fingertips](docs/media/getup-hardware.gif) | ![Real WujiHand 2 walking; gait is still being refined](docs/media/walk-hardware.gif) | ![Real WujiHand 2 performing the dance](docs/media/dance-hardware.gif) |

Baseline follows the paper’s crawling protocol. Flat adds backward commands,
pad-contact rewards and penalties for joint motion at rest. GetUp trains the hand
to right itself on the table and recover the Baseline stance. Dance tracks a
procedural peacock-spider-inspired choreography.

## Install and run

```bash
uv sync --locked
uv run --locked walk-list
uv run --locked walk-train WujiHand2-Flat
uv run --locked walk-play WujiHand2-Flat --checkpoint path/to/model.pt
```

[Training, playback and evaluation](docs/workflows.md) ·
[Task settings](docs/tasks.md) · [Dance](docs/dance.md) ·
[Policy interface](docs/policy-interface.md)

## Acknowledgments

- Amirhossein Kazemipour, Hehui Zheng and Robert Katzschmann for
  [Fingers as Legs: Learning Self-Supported Locomotion and Manipulation with an Anthropomorphic Hand](https://arxiv.org/abs/2609.17172).
  This repository is not the
  paper's official code; it implements the reported crawling settings with
  explicit modeling assumptions described in the task guide.
- David E. Hill and Jürgen C. Otto for
  [Visual courtship display by the male Coastal Peacock Spider](https://peckhamia.com/peckhamia/PECKHAMIA_119.1.pdf)
  (*Peckhamia* 119.1, 2014). Its descriptions of *Maratus speciosus* displays
  informed the procedural dance choreography.
- [mjlab](https://github.com/mujocolab/mjlab) for the simulation and training framework.
- [Wuji Technology](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702/hand2/hand2_2/body)
  for the Hand 2 description and meshes, with their original
  [MIT license and copyright](src/thing_learns_to_walk/assets/wuji_hand2/LICENSE).
- [Robotic Center](https://sber.ru/robocenter) for the inspiration and shared
  enthusiasm for robotics.
