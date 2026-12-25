# Train, play and evaluate

The [Dance](dance.md) and [OK](ok.md) guides cover motion tracking with the
same training, playback and evaluation launchers.

## Install and train

Install uv 0.11.3 or newer on Linux x86-64 or macOS with Apple Silicon.
For GPU training on Linux, use a driver compatible with both Torch (CUDA 12.8)
and Warp (CUDA 13.4). On macOS, the same lockfile selects the CPU packages
and `walk-train` uses the CPU. Use a small batch such as
`--env.scene.num-envs 8` for a quick CPU check.
Run these commands from the repository root.

```bash
uv sync --locked
source .venv/bin/activate
walk-list
walk-train WujiHand2-Flat
```

Choose `WujiHand2-Baseline` for the paper task. All tasks default to seed 42.
Use `--agent.seed` to repeat a run with a different initialization and command
sequence. Use `--env.scene.num-envs` to adjust the batch size for available memory.

Runs are saved under `logs/rsl_rl/<experiment_name>/<timestamp>[_<run_name>]/`.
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
walk-play WujiHand2-OK --checkpoint checkpoints/ok/model.pt
```

Each directory contains `model.pt`, `agent.yaml` and `env.yaml`. The YAML files
record the training configuration. Playback uses the registered task and validates
the checkpoint's policy interface. Diagnostic output paths are relative to the
repository. Dance and OK automatically load `motion/reference.npz` next to the
checkpoint. New tracking runs archive the reference in the same layout.

All bundled checkpoints retain the actor, its learned observation normalizer
and policy interface. Flat, GetUp and Dance contain compact
policies for playback and evaluation. OK includes the full training checkpoint
with critic and optimizer state. Supply `--checkpoint path/to/model.pt` to
play your own compatible policy.

Both `walk-play` and `walk-evaluate` select CUDA when available and CPU otherwise.
Use `--device cpu` to force CPU simulation. Open the Viser viewer at
`http://127.0.0.1:8080`. For walking tasks the joysticks hold the last command after
release. Center both to stop. Forward ports 8080 and 8081 for remote playback.
Use `--hand left` to run the right-trained policy on the simulated left hand.
Add `--heading-hold` for external yaw correction during translation.
Viser requires permission to bind a local listening socket. If that is denied,
playback reports the error before starting the viewer; use `--viewer none` with
`--steps` for a finite headless rollout in a restricted environment.

To record six seconds of headless playback at 0.04 m/s on Linux, use EGL.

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

## Balance on a basketball

Inspect the initial stance with zero actions, then train a new policy. The free
ball can tip the hand over in the zero-action preview. Balance has no bundled
checkpoint.

```bash
uv run --locked walk-play WujiHand2-Balance --agent zero
uv run --locked walk-train WujiHand2-Balance --agent.run-name balance-v1
```

Checkpoints appear under `logs/rsl_rl/wuji_hand2_velocity_balance/`. Start with
a zero command to assess balance. After the [command ramp](tasks.md#balance-on-a-basketball)
begins, test a slow translation and the joystick.

```bash
uv run --locked walk-play WujiHand2-Balance --checkpoint path/to/model.pt --command 0.03 0 0
uv run --locked walk-evaluate WujiHand2-Balance --checkpoint path/to/model.pt \
  --speed 0.03 --yaw-rate 0.10 --seconds 12 --num-envs-per-command 4 \
  --output logs/evaluation/balance
```

Read `episode_duration_s` and `survival_fraction` first. Compare
`ball_velocity_xy_m_s_by_env` with the command and inspect
`ball_xy_error_m_s_by_env`, `floor_slip_m_s_by_env`, `loaded_tips_by_env`
and `max_com_offset_m_by_env`. Ball metrics include the first second and
exclude the reset state. The motion check requires palm progress and ball
tracking for translations, with mean ball velocity error at most 60% of the
command speed. Stops and turns allow 0.015 m/s of mean ball drift.

### Train and evaluate Balance v2

Start a fresh run for the [868 g hand and rolling rewards](tasks.md#balance-v2).
The default run takes 8,000 updates with checkpoints every 250 updates under
`logs/rsl_rl/wuji_hand2_velocity_balance_v2/`.

```bash
uv run --locked walk-train WujiHand2-Balance-v2 --agent.run-name rolling-dr-v2
uv run --locked walk-play WujiHand2-Balance-v2 --checkpoint path/to/model.pt --command 0.02 0 0
uv run --locked walk-evaluate WujiHand2-Balance-v2 --checkpoint path/to/model.pt \
  --speed 0.02 --yaw-rate 0.05 --seconds 20 --num-envs-per-command 16 \
  --randomization-level 1 --output logs/evaluation/balance-v2-dr
```

Use `--randomization-level 0` with a separate output directory for nominal
evaluation. Inspect `randomization-samples.json` for the actual masses, local
centres of mass, friction and motor parameters. During training, compare
`Episode_Metrics/ball_progress_m_s` with `Episode_Metrics/commanded_speed_m_s`
and check `Episode_Reward/finger_transfer` for loaded returns.

### Train and evaluate Balance v3

Start from scratch to include [straight-line stepping practice](tasks.md#balance-v3).
Checkpoints appear every 250 updates under
`logs/rsl_rl/wuji_hand2_velocity_balance_v3/`.

```bash
uv run --locked walk-train WujiHand2-Balance-v3 --agent.run-name stepping-dr-v3
uv run --locked walk-play WujiHand2-Balance-v3 --checkpoint path/to/model.pt --command 0.02 0 0
uv run --locked walk-evaluate WujiHand2-Balance-v3 --checkpoint path/to/model.pt \
  --speed 0.02 --yaw-rate 0.05 --seconds 20 --num-envs-per-command 16 \
  --output logs/evaluation/balance-v3
```

In TensorBoard, `Episode_Metrics/recent_count` measures how many distinct
fingers completed a loaded return over the preceding second, averaged over
the episode. `Episode_Metrics/alternating` measures the fraction of time
with alternating support. Check both against `Episode_Metrics/ball_progress_m_s`.

The evaluator records `loaded_returns_per_finger_by_env` in thumb-to-pinky
order and `alternating_support_fraction_by_env` for the first episode,
including the first second. Compare these with survival and ball velocity.
Add `--randomization-level 1` and choose a separate output directory for
full physical randomization. Both evaluation modes disable the spring.

### Train and evaluate Balance v4

Start a new recurrent policy for the [adaptive curriculum](tasks.md#balance-v4).
The default run saves every 250 updates under
`logs/rsl_rl/wuji_hand2_velocity_balance_v4/` and ends at `model_7999.pt`.

```bash
uv run --locked walk-train WujiHand2-Balance-v4 --agent.run-name recurrent-dr-v4
uv run --locked walk-play WujiHand2-Balance-v4 --checkpoint path/to/model.pt --command 0.02 0 0
uv run --locked walk-evaluate WujiHand2-Balance-v4 --checkpoint path/to/model.pt \
  --speed 0.02 --yaw-rate 0.05 --seconds 20 --num-envs-per-command 16 \
  --output logs/evaluation/balance-v4
```

In TensorBoard, follow `Curriculum/balance/moving_fraction` for the share of
worlds practising translation and `Curriculum/balance/free_rolling_fraction`
for those that reached unassisted rolling trials. Check signed travel with
`Episode_Metrics/rolling_distance_m`. A full resume with
`--agent.initial-checkpoint path/to/model.pt` restores the stage of each world.
Use the same world count. Each resumed episode starts with fresh LSTM state.

Compare first-episode survival, ball velocity and finger returns on the free
ball. Repeat evaluation with `--randomization-level 1` and a separate output
directory to test the full physical range independently of the training stages.

### Train and evaluate Balance v5

Start a fresh run for [bidirectional practice](tasks.md#balance-v5). The
default 8,000 updates save checkpoints every 250 updates under
`logs/rsl_rl/wuji_hand2_velocity_balance_v5/`.

```bash
uv run --locked walk-train WujiHand2-Balance-v5 --agent.run-name bidirectional-dr-v5
uv run --locked walk-play WujiHand2-Balance-v5 --checkpoint path/to/model.pt --command 0.02 0 0
uv run --locked walk-play WujiHand2-Balance-v5 --checkpoint path/to/model.pt --command -0.02 0 0
uv run --locked walk-evaluate WujiHand2-Balance-v5 --checkpoint path/to/model.pt \
  --speed 0.02 --yaw-rate 0.05 --seconds 20 --num-envs-per-command 16 --seed 43 \
  --output logs/evaluation/balance-v5
```

In TensorBoard, `Curriculum/balance/forward_success` and
`Curriculum/balance/backward_success` show the share of worlds whose latest
straight trial in that direction passed. Each metric starts at zero and
counts only worlds that attempted that direction since launch or resume.
Compare these with `Curriculum/balance/free_rolling_fraction` and the
unassisted evaluation. Check `max_abs_heading_change_deg_by_env` for unwanted
turns, including full circles.

To resume, pass `--agent.initial-checkpoint path/to/model.pt` to the training
command with a v5 checkpoint and the same number of worlds. This restores
each world's stage and its completed trials. Episodes restart with fresh LSTM state.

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
