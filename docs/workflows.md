# Workflows

## Install

Use Linux x86-64, uv 0.11.3 or newer, and an NVIDIA driver compatible with CUDA
13.4 for the locked Warp 1.19 build. PyTorch uses CUDA 12.8.
`uv sync --locked` installs Python 3.13 dependencies, PyTorch from the CUDA 12.8 index, MuJoCo Warp, PPO, TensorBoard, Viser, Ruff and pytest. A separate
system CUDA toolkit is not required for this workflow. The exact versions are
recorded in `uv.lock`. Python 3.14 is excluded by the official mjlab 1.6.0 metadata.

```bash
uv sync --locked
uv run --locked python -c 'import torch, warp as wp; print(torch.__version__, torch.cuda.get_device_name(0)); wp.init(); print(wp.get_device("cuda:0"))'
uv run --locked walk-list
```

Both Torch and Warp must see CUDA. Their bundled CUDA toolkit versions differ;
the host driver must support the newer one. Checking `nvidia-smi` alone does not verify the
physics device. The default installation intentionally includes GPU dependencies;
there is no second training extra to remember.

## Train

`walk-train` delegates to mjlab's public training CLI. It uses the task registry,
manager environment, RSL-RL PPO and mjlab GPU launcher. Standard mjlab `train`
works with the same tasks and configuration overrides.

```bash
uv run --locked walk-train WujiHand2-Flat \
  --gpu-ids '[0]' --env.scene.num-envs 4096 --agent.seed 42 \
  --agent.max-iterations 8000
```

Use `WujiHand2-Baseline`, `WujiHand2-Thumb` or `WujiHand2-Raised` for the other tasks.
Training always uses the right hand, through both `walk-train` and mjlab's generic
`train` entry point. There is no training `--hand` option. Use the same right-hand
checkpoint for either physical hand during playback; no left-hand fine-tuning
or separate normalization statistics are needed.
For commands saved with an older release, replace the `WujiHand2-Velocity-` prefix
with `WujiHand2-`. The imported checkpoints use the same policy interfaces. Training from
scratch is supported, but the imported Thumb result came from staged fine-tuning,
not a fresh run of its final reward configuration.

By default outputs are written under
`logs/rsl_rl/wuji_hand2_velocity_<variant>/<timestamp>/`. `--log-root` changes the
root. Each run keeps resolved `params/env.yaml`, `params/agent.yaml`, TensorBoard
events, checkpoints, a source snapshot, lockfile when available, and
`provenance.json` with seed, revision, working-tree status and source hashes.
New checkpoints include the policy interface and parent-checkpoint hash.

A short execution check, not a walking-quality benchmark:

```bash
uv run --locked walk-train WujiHand2-Flat \
  --env.scene.num-envs 16 --agent.max-iterations 2 --agent.save-interval 1 \
  --agent.run-name smoke --log-root logs/smoke
```

For a normal resume, mjlab searches inside the selected experiment directory:

```bash
uv run --locked walk-train WujiHand2-Flat \
  --agent.resume True --agent.load-run '<previous-run-directory>' \
  --agent.load-checkpoint 'model_100.pt' --agent.max-iterations 500
```

`max-iterations` specifies additional iterations on resume. RSL-RL retains its
native checkpoint numbering. Environment curriculum state is restored by mjlab.
Always resume into a new output directory.

For an explicit local checkpoint, including an imported checkpoint outside the
experiment tree, use the project's additional runner option. It loads weights,
optimizer, iteration and curriculum state through the same validated mjlab runner:

```bash
uv run --locked walk-train WujiHand2-Thumb \
  --agent.initial-checkpoint logs/imported/thumb/model_7750.pt \
  --agent.max-iterations 500
```

Do not combine `--agent.initial-checkpoint` with `--agent.resume`. The upstream
`load-run` option is a run-directory regular expression, not a filesystem path.

Flat and Thumb share an inference interface, so weights may be used for staged
fine-tuning between them. Raised requires its own stance-compatible weights.

The default logger is local TensorBoard. For W&B use mjlab's
`--agent.logger wandb` and `--agent.wandb-project <project>` options after
configuring your own account; credentials are not stored in this repository.
Multi-GPU training uses the upstream `--gpu-ids '[0]' 1` flow.

## Play

```bash
uv run --locked walk-play WujiHand2-Thumb \
  --checkpoint logs/imported/thumb/model_7750.pt --heading-hold
```

Viser defaults to `127.0.0.1:8080`. The left joystick controls translation; the
right joystick controls yaw. Commands remain held after release and reset;
reset both sticks to stop. Use `--viser-port`, `--joystick-port` and
`--viser-host` to configure the servers. For remote playback forward both ports:
`ssh -L 8080:localhost:8080 -L 8081:localhost:8081 <host>`.

Select the physical hand with `--hand right` (default) or `--hand left`. Both
load the same right-trained checkpoint. Left playback reflects the right task's
initial stance and uses an observation/action adapter around the frozen actor,
including its original normalizer. This works with all four tasks and the imported
Flat, Thumb and Raised checkpoints. Left-trained checkpoints from the previous
workflow are incompatible. `walk-evaluate` currently uses the right hand.

```bash
uv run --locked walk-play WujiHand2-Thumb --hand left \
  --checkpoint logs/imported/thumb/model_7750.pt --heading-hold
```

Joystick and `--command` values describe the selected hand's physical heading
frame: positive lateral velocity is left and positive yaw is counterclockwise on
both hands. The adapter handles conversion to the policy's right-hand frame.

Heading hold is an optional external command controller. It captures heading on
entry into translation and adds at most 0.15 rad/s yaw correction; explicit turns
and stops release it. It does not change the policy, targets or control rates.
Report whether it was enabled when comparing policies.

```bash
# Finite headless inference and optional video (ffmpeg is installed by uv).
MUJOCO_GL=egl uv run --locked walk-play WujiHand2-Flat \
  --checkpoint logs/imported/flat/model_5000.pt \
  --viewer none --steps 500 --command 0.04 0 0 --video logs/videos/flat

# Geometry/control sanity check without a learned policy.
uv run --locked walk-play WujiHand2-Raised --agent zero --viewer none --steps 100
```

`--viewer native` selects MuJoCo's desktop viewer. `--steps` bounds either viewer
as well as headless playback. Interactive playback has no episode timeout or XY
boundary. Fall resets remain active.

## Evaluate

```bash
uv run --locked walk-evaluate WujiHand2-Thumb \
  --checkpoint logs/imported/thumb/model_7750.pt \
  --num-envs-per-command 8 --seconds 30 --seed 43 --speed 0.04 --yaw-rate 0.3 \
  --gait-trace --output logs/evaluation/thumb
```

Stop, forward/backward, left/right and both turns run concurrently. Only the first
episode of each environment contributes, and the initial second is excluded from
summary measurements. Resets cannot inflate displacement. Outputs include
`evaluation.json`, `evaluation-config.json`, `trajectories.npz`, and optional
contact/control traces. Summaries include survival, actual displacement velocity,
tracking error, posture, drift and fingertip participation. Motion checks are
engineering thresholds, not metrics from the paper, and depend on evaluation
duration. Do not compare short smoke evaluations with the 30-second reference.

## Imported runs

Each directory in `logs/imported/{flat,thumb,raised}/` contains one selected
training result: a single checkpoint, TensorBoard events, the console log when
available, configuration, source snapshot and Git diff. Its `import.json` records
original source paths and SHA-256 checksums.

| Current task suffix | Old task | Checkpoint relative to `logs/imported/` |
| --- | --- | --- |
| Flat | `WujiHand2_Velocity_ETH5_Refined` | `flat/model_5000.pt` |
| Thumb | `WujiHand2_Velocity_ETH5_ThumbV6` | `thumb/model_7750.pt` |
| Raised | `WujiHand2_Velocity_Raised` | `raised/model_1599.pt` |

Training logs retain their original duration, which can extend beyond the selected
checkpoint. Historical configuration and snapshots keep their original task IDs
and paths; use the current commands above for playback and continuation.

Legacy checkpoints are left byte-for-byte intact. Adjacent migration sidecars
bind their SHA-256 to the current policy interface. A checkpoint with neither
embedded interface metadata nor a verified sidecar is rejected.

## Development

CI runs Ruff and checks formatting using only the locked development dependencies.
Pull requests into `main` also require a conventional title: `fix`, `perf`, and
`refactor` select a patch version; `feat` selects a minor version; `docs`, `test`,
`ci`, `build`, and `chore` leave the version unchanged. An exclamation mark before
the colon, as in `feat(policy)!: change the interface`, selects a major version.
An optional scope is supported, for example `fix(train): correct a setting`.

After a pull request is merged into `main`, the version workflow updates
`pyproject.toml` and `uv.lock` in a separate commit when needed. It requires
permission to push to `main`; branch protection must allow that commit. Merge
`main` back into `dev` before preparing the next release. Tags and GitHub releases
are created manually. The first release already has version `0.1.0`: use a
`chore:` title for its PR and tag the merged commit `v0.1.0`.

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv build
```

Routine tests use CPU MuJoCo or mocked state and do not connect to hardware.
They check the hand reflection, full actor history, checkpoint compatibility and
unchanged actor/normalizer state. CUDA tests roll out the imported right-hand
checkpoints on both physical hands and verify Torch and simulator devices.
The GPU validation workflow must additionally exercise real rollouts, checkpoint
loading and actual policy parameter updates. Successful execution alone is not
evidence of convergence or walking quality.
