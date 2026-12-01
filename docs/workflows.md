# Train, play and evaluate

The [Dance guide](dance.md) covers reference generation and motion tracking with
the same training, playback and evaluation launchers.

## Install and train

On Linux x86-64, install uv 0.11.3 or newer and use a driver compatible with
both Torch (CUDA 12.8) and Warp (CUDA 13.4). Run from the repository root:

```bash
uv sync --locked
source .venv/bin/activate
walk-list
walk-train WujiHand2-Flat
```

Choose `WujiHand2-Baseline` for the paper task. All tasks default to seed 42.
Use `--agent.seed` to repeat a run with a different initialization and command
sequence. Use `--env.scene.num-envs` to adjust the batch size for available memory.

Runs are saved under `logs/rsl_rl/wuji_hand2_velocity_<variant>/<timestamp>/`.
Each contains `model_*.pt` checkpoints, TensorBoard events, the resolved
configuration in `params/`, and the code revision and seed in `provenance.json`.
To continue a compatible run, supply `--agent.initial-checkpoint PATH`.
On continuation, `--agent.max-iterations` counts additional updates.

## Play a checkpoint

Run one of the bundled policies from the repository root:

```bash
walk-play WujiHand2-Flat --checkpoint checkpoints/flat/model.pt
walk-play WujiHand2-GetUp --checkpoint checkpoints/getup/model.pt
walk-play WujiHand2-Dance --checkpoint checkpoints/dance/model.pt
```

Each directory contains `model.pt`, `agent.yaml` and `env.yaml`. The YAML files
record the training configuration; playback uses the registered task and validates
the checkpoint's policy interface. Diagnostic output paths are relative to the
repository, and Dance's motion path points to its bundled `motion/reference.npz`,
which playback loads automatically.

These compact checkpoints retain the actor, its learned observation normalizer,
policy interface and source provenance. They support playback and evaluation;
resuming a training run requires its full checkpoint with critic and optimizer
state. Supply another file with `--checkpoint path/to/model.pt` to play your own
compatible policy.

Open the Viser viewer on port 8080. The joysticks hold the last command after
release. Center both to stop. Forward ports 8080 and 8081 for remote playback.
Use `--hand left` to run the right-trained policy on the simulated left hand.
Add `--heading-hold` for external yaw correction during translation.
Viser requires permission to bind a local listening socket. If that is denied,
playback reports the error before starting the viewer; use `--viewer none` with
`--steps` for a finite headless rollout in a restricted environment.

For a six-second headless recording at a commanded forward speed of 0.04 m/s:

```bash
MUJOCO_GL=egl walk-play WujiHand2-Flat --checkpoint path/to/model.pt \
  --viewer none --steps 300 --command 0.04 0 0 --video logs/videos/flat
```

## Evaluate walking

```bash
walk-evaluate WujiHand2-Flat --checkpoint path/to/model.pt \
  --num-envs-per-command 8 --seconds 30 --speed 0.04 --yaw-rate 0.3 \
  --seed 43 --gait-trace --output logs/evaluation/flat
```

The evaluator tests stops, translations and turns. Each world contributes its
first episode. Use `--randomization-level 1` for the full training range. For
comparisons, keep commands, seed, duration and heading hold consistent.

- **Travel.** Inspect the world paths in `trajectories.npz`. In
  `evaluation.json`, `sustained_translation_by_env` checks whether the palm
  and successive finger landings advance in each five-second window. Use
  trials of at least 11 seconds.
- **Steering.** `max_cross_track_m_by_env` measures drift from the original line.
  `max_abs_heading_change_deg_by_env` includes turns through a full revolution.
- **Finger motion.** `clear_swing_steps_per_finger_by_env` counts transfers
  with at least 60 ms airborne, 3 mm of lift, 5 mm of horizontal travel and load
  before and after. Finger order runs from thumb to little finger. Use the
  joint-velocity traces at zero command to inspect tremor.

## Recover the standing pose

```bash
walk-train WujiHand2-GetUp
walk-play WujiHand2-GetUp --checkpoint path/to/model.pt
walk-evaluate WujiHand2-GetUp --checkpoint path/to/model.pt \
  --num-trials 64 --seconds 20 --seed 43 --output logs/evaluation/get_up
```

Playback starts from a new pose on each reset. In `evaluation.json`,
`first_held_stand_s` records when each trial first completed the required hold.
A null value means the trial never reached it. Compare `success_fraction` with
`standing_at_end_fraction` to see how often the hand retained its stance.
`inter_finger_contact_fraction_by_env` gives the fraction of physics substeps in
which any two fingers touched in each trial.
