# Dance

`walk-dance` generates a right-hand motion reference; `WujiHand2-Dance` learns
to track it with mjlab's BeyondMimic-style motion command and PPO runner.
The thumb, middle and little finger support the palm while the index and ring
finger gesture.

The choreography draws on Hill & Otto's
[illustrated ethogram of *Maratus speciosus*](https://peckhamia.com/peckhamia/PECKHAMIA_119.1.pdf)
and Dario Trovato's [Peacock Spider Dances to YMCA](https://www.youtube.com/watch?v=xYIUFEQeh3g),
edited from [Jürgen Otto's footage](https://www.youtube.com/watch?v=d_yYC5r8xMI).
Poses and timing are authored for the robot. The procedural reference used by
the bundled policy is included; source footage and music are not bundled.

## Generate a reference

```bash
uv run --locked walk-dance --output logs/dance/stage2
# Optional two-camera preview; requires ffmpeg and MuJoCo OpenGL.
MUJOCO_GL=egl uv run --locked walk-dance --video --output logs/dance/stage2
```

- Default: stage 2, a closed 24-second loop at 50 Hz (48 beats, 120 BPM).
  Eight phrases combine semaphore gestures, waves, palm sway and maracas.
- `--duration 48` halves the speed; `--amplitude 0.5` reduces movement;
  `--amplitude 0` holds the raised pose. `--stage 1` selects the legacy sequence.
- Stage 2 fits palm translation and support joints, checks floor clearance and
  requires a 5 mm COM projection margin inside the support triangle.
  `--root-height` is a desired height in metres; the fitted height may differ.
- Generation runs on CPU. Use separate output directories to retain variants;
  existing files are replaced.

Outputs are gitignored: `reference.npz` holds trajectories and geometry checks,
`report.json` records settings, sources, diagnostics and provenance hashes, and
`--video` adds `preview.mp4`.

The schema-1 NPZ stores named joint/body poses and velocities, fingertip positions
and support masks. Units are radians, metres and seconds; quaternions are **wxyz**,
and body velocities use world coordinates. Joints run thumb to little, four per
finger; bodies follow native asset order without the world body or dorsal payload.
The final frame repeats the opening pose. The
[loader](../src/thing_learns_to_walk/tasks/dance/motion.py) validates names,
limits, timing, finite arrays, loop closure and sampled native forward kinematics.
These are geometric checks; dynamic tracking is evaluated with the trained policy.

## Train and play

Try the bundled policy and its archived reference:

```bash
uv run --locked walk-play WujiHand2-Dance --checkpoint checkpoints/dance/model.pt
```

To train a new policy and play or evaluate its checkpoint:

```bash
uv run --locked walk-train WujiHand2-Dance \
  --env.commands.motion.motion-file logs/dance/stage2/reference.npz

uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt
uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt --hand left

uv run --locked walk-evaluate WujiHand2-Dance --checkpoint path/to/model.pt \
  --seconds 48 --num-trials 24 --output logs/evaluation/dance
```

Training archives the reference beside the checkpoints. Playback and evaluation
load that copy; `--motion-file PATH` may relocate the same clip but must match
its SHA-256. Without an explicit training path, the default is
`logs/motions/wuji_hand2_dance_stage2.npz`.
The Viser viewer provides a reference ghost and paused motion scrubber.

Key settings:

- A fresh Baseline configuration with no dorsal payload: 200 Hz physics,
  50 Hz policy, bounded incremental targets, 20 ms delay and 3 Hz filtering.
  All drives use **kp = 1.0 N m/rad**, **kd = 0.03 N m s/rad**.
- Training uses adaptive reset-phase sampling, small reset perturbations and
  actor observation noise. Physical domain randomization is off.
  Episodes last 120 seconds; playback starts exactly at frame zero.
- The reference wraps without resetting physics. Reference-state resets preload
  action targets, filter and delay history from the sampled joints.
- Rewards track joints, fingertips and palm motion, with separate gesture terms,
  tripod contact, slip and COM costs. Gesture/tip tolerances tighten over the
  first 24,000 control steps; playback uses the final tolerances.
- PPO defaults to 20,000 updates. To refine a checkpoint with fixed input
  statistics, combine `--agent.initial-checkpoint PATH` with
  `--agent.freeze-actor-normalizer True`.

See the [task configuration](../src/thing_learns_to_walk/tasks/dance/env_cfg.py)
for rewards and curriculum, and the
[584-value policy interface](policy-interface.md#dance-tracking-interface)
for sensor inputs, ordering and left-hand conversion.

## Evaluate tracking

- Worlds start at evenly spaced reference phases under nominal dynamics.
  Only each world's first episode contributes; samples after failure are excluded.
- `evaluation.json` reports survival, joint/tip RMSE, palm errors, loaded-tripod
  fraction and COM margin. Its `quality` section adds gesture gain/correlation/delay,
  unwanted motion during holds, and per-phrase/per-cycle errors.
- Quality metrics exclude the first 0.3 seconds of settling; survival includes
  them. Use 48 seconds for two loops. The drift check requires a whole number of
  at least three loops (72 seconds for the default clip).
- Inspect `tracking-trace.npz` and playback for gesture amplitude and timing.
  Local FK/tilt errors separate pose tracking from world-position/yaw drift.
  Survival and PPO reward alone do not measure imitation quality.
- Velocity, gait and domain randomization evaluation options do not apply.
