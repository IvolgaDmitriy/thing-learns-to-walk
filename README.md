<p align="center">
  <img src="docs/media/banner.png" alt="Thing learns to walk: a robotic hand getting up, standing, walking, and dancing" width="100%">
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/dynamic/toml?url=https%3A%2F%2Fraw.githubusercontent.com%2FIvolgaDmitriy%2Fthing-learns-to-walk%2Fmain%2Fpyproject.toml&amp;query=%24.project.version&amp;label=version&amp;color=8b5cf6" alt="Project version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.13-3776ab" alt="Python 3.13"></a>
  <a href="https://github.com/mujocolab/mjlab"><img src="https://img.shields.io/badge/mjlab-1.6.0-3776ab" alt="mjlab 1.6.0"></a>
</p>

<p align="center">
  <strong>thing-learns-to-walk</strong> is a personal side project teaching a robot hand
  to get up, walk, dance and make gestures, just for the fun of it.<br>
  Policies for <strong>WujiHand 2</strong> are trained with reinforcement learning in
  <a href="https://github.com/mujocolab/mjlab">mjlab</a>. The hardware demos below show GetUp, Walk, Dance and OK. Inspired by <a href="https://arxiv.org/abs/2609.17172"><em>Fingers as Legs</em></a>.
</p>

**Simulation**

| GetUp | Baseline | Flat | Dance | OK |
| --- | --- | --- | --- | --- |
| ![GetUp hand righting itself and standing on its fingertips in simulation](docs/media/getup.gif) | ![Baseline hand moving forward in simulation](docs/media/baseline.gif) | ![Flat hand moving forward in simulation](docs/media/flat.gif) | ![Trained hand policy performing the dance in simulation](docs/media/dance.gif) | ![Hand rising onto its flange and holding an OK gesture in simulation](docs/media/ok.gif) |

**Real hardware**

| GetUp | Walk (work in progress) | Dance | OK |
| --- | --- | --- | --- |
| <img src="docs/media/getup-hardware.gif" alt="Real WujiHand 2 righting itself and standing on its fingertips" height="180"> | <img src="docs/media/walk-hardware.gif" alt="Real WujiHand 2 walking; gait is still being refined" height="180"> | <img src="docs/media/dance-hardware.gif" alt="Real WujiHand 2 performing the dance" height="180"> | <img src="docs/media/ok-hardware.gif" alt="Real WujiHand 2 rising onto its flange and holding an OK gesture" height="180"> |

Baseline follows the paper’s crawling protocol. Flat adds backward commands,
pad-contact rewards and penalties for joint motion at rest. GetUp trains the hand
to right itself on the table and recover the Baseline stance. Dance tracks a
procedural peacock-spider-inspired choreography. OK rolls the
hand onto its wrist flange, then brings the thumb and index finger together
to hold a ring.

## Install and run

Use uv on Linux x86-64 or macOS with Apple Silicon. Playback and evaluation
use CUDA when available and CPU otherwise.

```bash
# Install the project and its locked dependencies.
uv sync --locked

# List the available simulation tasks.
uv run --locked walk-list

# Run the bundled Flat policy in the interactive simulation viewer.
uv run --locked walk-play WujiHand2-Flat --checkpoint checkpoints/flat/model.pt

# Replay the recorded OK gesture with the trained policy.
uv run --locked walk-play WujiHand2-OK --checkpoint checkpoints/ok/model.pt

# Optional: train a new Flat walking policy on the right hand in simulation.
uv run --locked walk-train WujiHand2-Flat
```

Pretrained Flat, GetUp, Dance and OK policies and their training configurations are
included in [checkpoints/](checkpoints/).

[Training, playback and evaluation](docs/workflows.md) ·
[Task settings](docs/tasks.md) · [Balance on a basketball](docs/workflows.md#balance-on-a-basketball) ·
[Dance](docs/dance.md) · [OK](docs/ok.md) ·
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
