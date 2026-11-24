# Workflows

## Install

Use Linux x86-64 and uv 0.11.3 or newer. `uv sync --locked` installs the repository's
Python 3.13, mjlab, Torch, Warp, PPO and development tools. The locked Warp build
uses CUDA 13.4; Torch uses CUDA 12.8. The host driver must support both; no separate
system CUDA toolkit is required.

```bash
uv sync --locked
uv run --locked walk-list
uv run --locked python -c 'import torch, warp as wp; print(torch.__version__, torch.cuda.get_device_name(0)); wp.init(); print(wp.get_device("cuda:0"))'
```

Verify CUDA in both Torch and Warp; driver visibility alone does not establish
that the simulator uses a GPU.

## Train

`walk-train` delegates to mjlab's public CLI, task registry, managers, native
RSL-RL PPO and GPU launcher. Training always uses the right hand. Both tasks
start from scratch by default, with no implicit initial checkpoint.

```bash
uv run --locked walk-train WujiHand2-Baseline \
  --gpu-ids '[0]' --env.scene.num-envs 4096 --agent.seed 42

uv run --locked walk-train WujiHand2-Flat \
  --gpu-ids '[0]' --env.scene.num-envs 4096 --agent.seed 42
```

Each default run performs 13,000 updates: 8000 before physical DR and 5000 with
the inherited physical DR. Both tasks' mild IMU noise/bias are active from update
zero; gyro amplitudes increase after update 8000. See
[Tasks and design](tasks.md) for the settings, rewards and assumptions.
Train the rebuilt Flat from scratch; its reset behavior and critic have changed.
No root-level launcher scripts are needed.

Outputs go under
`logs/rsl_rl/wuji_hand2_velocity_<variant>/<timestamp>/`; `--log-root` changes the
root. Runs retain resolved environment/agent YAML, TensorBoard events, checkpoints,
source snapshots, lockfile and `provenance.json` with seed, revision, working-tree
status, source hashes, initialization mode and checkpoint provenance.

A bounded CPU execution check:

```bash
CUDA_VISIBLE_DEVICES='' uv run --locked walk-train WujiHand2-Flat \
  --gpu-ids '[]' --env.scene.num-envs 8 --agent.max-iterations 2 \
  --agent.save-interval 1 --agent.run-name smoke --log-root logs/smoke
```

For a controlled Flat gait-reward ablation, run both conditions from scratch
with the same seed, environment count and iteration limit. Keep the contact
sensors, critic inputs and metrics enabled; only the five additional reward
weights differ:

```bash
uv run --locked walk-train WujiHand2-Flat \
  --gpu-ids '[0]' --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.max-iterations 3000 --agent.save-interval 250 \
  --agent.run-name sigma_projected_full_s42 --log-root logs/flat_pipeline

uv run --locked walk-train WujiHand2-Flat \
  --gpu-ids '[0]' --env.scene.num-envs 2048 --agent.seed 42 \
  --agent.max-iterations 3000 --agent.save-interval 250 \
  --agent.run-name sigma_projected_no_gait_s42 --log-root logs/flat_pipeline \
  --env.rewards.stop-joint-speed.weight 0 \
  --env.rewards.stop-target-increment.weight 0 \
  --env.rewards.invalid-support.weight 0 \
  --env.rewards.unloaded-fingers.weight 0 \
  --env.rewards.soft-joint-limits.weight 0
```

Both conditions include Flat's Gaussian-scale projection. Compare policies
through matched evaluations of every command direction; training reward and
critic fit do not establish walking quality.

To test a bounded Gaussian mean in Flat, add
`--agent.actor.class-name thing_learns_to_walk.tasks.flat.actor:BoundedMeanActor`
to a fresh training launch. This applies `tanh` to the mean before native Gaussian
sampling; the 20 actions, actor inputs and incremental drive stay the same.
Playback and evaluation select the matching mean transform from the checkpoint,
so no additional playback flag is needed. The default actor is unchanged.

An optional Flat command bootstrap can start a fresh run with Baseline sampling
for 1500 updates, then blend to the complete bidirectional mixture over another
1500 updates. To test that schedule, add
`--env.commands.twist.bootstrap-steps 36000` and
`--env.commands.twist.bootstrap-ramp-steps 36000` to a fresh Flat launch. Use a
5000-update trial to evaluate behavior after the transition. To introduce both
velocity signs before pure directions and stops, insert
`--env.commands.twist.mixed-ramp-steps N`. This adds N policy steps between the
initial Baseline sampling and the ramp into the complete Flat mixture. All three
defaults are zero, retaining the immediate Flat command mixture. These options
change command sampling without loading an earlier policy.

For a full resume, use mjlab's run selection or an explicit checkpoint:

```bash
uv run --locked walk-train WujiHand2-Flat \
  --agent.resume True --agent.load-run '<previous-run-directory>' \
  --agent.load-checkpoint 'model_100.pt' --agent.max-iterations 500

uv run --locked walk-train WujiHand2-Flat \
  --agent.initial-checkpoint path/to/flat/model.pt --agent.max-iterations 500
```

Do not combine `initial-checkpoint` and `resume`. `load-run` is a run-directory
regular expression, not a checkpoint path. `max-iterations` counts additional
updates on resume; native checkpoint numbering is retained. Resume restores the
actor, critic, optimizer, observation statistics, global step and DR clock. Keep
each continuation in a new output directory.

Actor-only transfer remains available for configurations with compatible actor
interfaces, using `--agent.initial-checkpoint-mode finetune`. It creates a fresh
critic and optimizer while retaining the policy-step clock and actor statistics.
The rebuilt Flat's reset preload differs from Baseline and earlier Flat runs, so
their checkpoints fail the interface check even for actor-only loading. Use the
original code revision for those runs. Current Baseline checkpoint compatibility
is preserved.

The default logger is local TensorBoard. W&B uses mjlab's `--agent.logger wandb`
and `--agent.wandb-project <project>` after configuring your account.

## Play

```bash
uv run --locked walk-play WujiHand2-Flat \
  --checkpoint path/to/flat/model.pt --heading-hold

uv run --locked walk-play WujiHand2-Flat --hand left \
  --checkpoint path/to/flat/model.pt --heading-hold
```

Both physical hands use the same right-trained actor and frozen normalizer.
Playback disables DR, pushes and sustained wrench pulses. Baseline accepts
forward and both lateral/yaw directions; Flat additionally accepts backward.
Commands use each selected physical hand's V frame, with positive lateral to the
left and positive yaw counterclockwise. The adapter converts left-hand inputs at
the raw actor boundary.

Viser defaults to `127.0.0.1:8080`; translation and yaw joysticks hold commands
after release and reset. Reset both sticks to stop. Configure `--viser-host`,
`--viser-port` and `--joystick-port` as needed. Remote playback requires forwarding
both the viewer and joystick ports (defaults 8080/8081).

Heading hold is an optional external command controller, bounded at 0.15 rad/s;
explicit turns and stops release it. Report whether it was enabled in comparisons.

```bash
uv run --locked walk-play WujiHand2-Flat \
  --checkpoint path/to/flat/model.pt --device cpu \
  --viewer none --steps 100 --command 0.10 0 0

uv run --locked walk-play WujiHand2-Baseline --agent zero \
  --device cpu --viewer none --steps 100
```

`--viewer native` uses MuJoCo's desktop viewer. `--steps` bounds all viewer modes;
headless mode requires it. Add `--video logs/videos/flat` with `MUJOCO_GL=egl` to
save a finite rollout. Playback has no episode timeout; fall resets remain active.

## Evaluate

```bash
uv run --locked walk-evaluate WujiHand2-Flat \
  --checkpoint path/to/flat/model.pt --num-envs-per-command 8 \
  --seconds 30 --speed 0.10 --yaw-rate 0.3 --seed 43 \
  --gait-trace --output logs/evaluation/flat_nominal

uv run --locked walk-evaluate WujiHand2-Flat \
  --checkpoint path/to/flat/model.pt --num-envs-per-command 8 \
  --seconds 30 --speed 0.10 --yaw-rate 0.3 --seed 43 \
  --randomization-level 1 --output logs/evaluation/flat_dr
```

In `evaluation.json`, `command_gain_by_env` gives signed displacement along the
command divided by the displacement requested over the measured time. A value
of 1 means matching average speed, 0 means no net progress, and a negative value
means reversed motion. Stops and empty measurement windows yield null.
`actor_clipped_fraction_by_env` measures the fraction of deterministic actor
outputs outside the action bounds, averaged over the same post-settling window.
With `--gait-trace`, `policy_target_at_limit_fraction` gives the fraction of
samples each accumulated joint target spends within 1 µrad of either limit.

Evaluation runs stop, translation and both turns concurrently; Baseline omits
backward. Only each world's first episode contributes and the first second is
excluded from summary measurements. A nominal evaluation is the default. A
positive fixed DR level uses the selected task's training profile immediately,
with no nominal cohort. Timeouts are disabled for the requested evaluation length.

For Flat, contact fractions, policy-rate touchdowns and loaded-site gait metrics
use the qualified pad/tip support definition. The JSON also records invalid distal
support fractions and maximum unloaded durations per finger. The separately
reported inherited physics-rate touchdown counts retain their original whole-tip
sensor definition. Compare these contact metrics only with matching definitions.

Outputs include `evaluation.json`, `evaluation-config.json`,
`randomization-samples.json`, `trajectories.npz` and optional gait/control traces.
Velocity errors are measured in V; displacement uses world XY projected onto the
instantaneous V heading. These differ when the body tilts. Motion checks are
engineering thresholds, not paper benchmark metrics; use matched seeds,
commands, durations and heading-hold settings for comparisons.

## Checkpoint compatibility

The revised command frame and payload model use policy-interface schema 2.
Baseline retains its existing interface. The rebuilt Flat additionally records
its reset-preload setting and uses privileged schema 2 with 687 critic inputs.
It requires a new training run; previous Flat and Baseline weights are rejected
by the reset/controller contract. Use the original code revision for earlier
checkpoints. Do not relabel sidecars to bypass compatibility checks. Existing
local logs and imported artifacts are retained outside version control.

## Development

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -m 'not gpu'
uv run --locked pytest tests/test_gpu.py
uv build
```

CPU tests cover frame/reflection consistency, actor history, checkpoint contracts,
DR scheduling and value-fit diagnostics without hardware connections. CUDA tests
create native checkpoints and roll them out on both physical hands, verifying
Torch and Warp devices; they skip when CUDA is unavailable. Training validation
must also check rollouts and actual actor/critic parameter updates. Execution,
learning progress and walking quality require separate evidence.

CI runs Ruff and formatting with locked dependencies. PRs into `main` require a
conventional title; `fix`, `perf` and `refactor` select patch releases, `feat`
selects minor, and `!` selects major. Other conventional types leave the version
unchanged. After merge the version workflow updates `pyproject.toml` and `uv.lock`
when needed. Tags and GitHub releases are created manually.

For translation trials of at least 11 seconds, `--gait-trace` also reports
`sustained_translation_by_env`. It measures palm displacement and new
touchdown locations in world XY, projected along the commanded bearing at the
start of each window. A gentle change of heading between windows is allowed.
Five-second windows end at the requested episode end, excluding at least the
first second. The screen requires survival, at least 30% of requested palm
advance in every window, and first-to-last touchdown advance of at least 20%
of the requested distance for two or more fingers in each window. Inspect the
window values, lateral drift and video when judging gait quality. This is an
engineering screen for sustained travel, including failure by postural leaning.

For straight commands, inspect maximum cross-track distance from the original
line and maximum absolute unwrapped heading change, including startup.
With gait traces, median stance spans are the fore-aft and lateral extent of
the five tip sites in V. Per-finger planar offsets are measured relative to
the settled footprint. Compare these with qualified contact duty and unloaded
duration for each finger in anatomical order (thumb through little finger).

With `--gait-trace`, `clear_swing_steps_per_finger_by_env` counts complete
distal flights sampled at 50 Hz. A flight must include at least 60 ms without
distal contact, a tip-site rise of at least 3 mm above both boundary heights,
and at least 5 mm of horizontal travel between takeoff and landing. Loaded
support must occur within 120 ms on both sides. Compare the count with
`loaded_flights_per_finger_by_env`, which omits the lift and travel thresholds.
These tip-site measurements supplement observation of the actual contact surface.
