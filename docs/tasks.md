# Tasks and design

This project adapts the hand-specific locomotion idea from
[Fingers as Legs](https://arxiv.org/abs/2609.17172) to the WujiHand 2 model. It
uses the paper as inspiration for a nominal fingertip footprint, a levelled
stance frame and a spectral lift objective. It does not reproduce the paper's
calibration, hardware experiments, fall recovery or manipulation tasks.

## Supported presets

| Task | Behavior/configuration | Origin |
| --- | --- | --- |
| `WujiHand2-Baseline` | Five-contact nominal stance, Gaussian tracking and lift annealing | Common configuration from which each variant is built |
| `WujiHand2-Flat` | Five-contact nominal stance, robust velocity tracking and quiet stopping | ETH5 Refined / refine-v3, selected iteration 5000 |
| `WujiHand2-Thumb` | Flat plus thumb clearance, load transfer, physics-rate step counting and stronger stop penalty | Thumb V6, selected iteration 7750 |
| `WujiHand2-Raised` | Separate nominal wrist height 12 cm / pitch 30°, attitude limits relative to that stance | Raised, selected iteration 1599 |

Flat and Thumb use the same model, nominal pose, actor observations and incremental
action mapping. Their rewards differ. Raised retains its original reward settings
and PPO configuration: it is not Flat with only the root translated upward.
No legacy milestone tasks are registered.

The environment is an unbounded flat plane. Planar command speed is capped at
0.05 m/s, including diagonals; yaw commands are bounded by 0.45 rad/s. Physics and
actuator filtering run at 200 Hz, the policy at 50 Hz. Early training first exposes
translation; stops and turns appear after 18,000 policy steps. Curriculum state is
part of the checkpoint.

The common reward uses velocity tracking, nominal fingertip footprint, spectral
lift, finger motion direction, contact penalties, vertical and angular motion,
action changes, torque and joint acceleration. Flat uses pseudo-Huber tracking,
yaw width 0.15 rad/s, a frozen lift-annealing reference at step 24,000, normalized
motor effort and a stop motion penalty. Thumb preserves those terms, with stronger
stop regularization and additional thumb objectives. Raised uses the original
Gaussian tracking and lift annealing; it intentionally remains a distinct control.
Each task directory contains its environment configuration. Every new run records
the resolved weights and parameters.

## Implementation

Each task starts from a fresh `baseline_env_cfg()`. Keep Baseline fixed when adding
experiments and apply each variant's changes in its own directory.

- `tasks/baseline/` defines the hand model, reference scene, MDP terms, and PPO configuration.
- `tasks/flat/` applies its own refined tracking, effort and stop rewards.
- `tasks/thumb/` applies its own tracking, effort and stop rewards, thumb rewards,
  and physics-rate contact sensing.
- `tasks/raised/` supplies the raised pose and its fall termination.
- `viewer/` contains the interactive viewer and joysticks.
- `diagnostics/` contains control and gait analysis.
- `tasks/__init__.py` registers the four tasks with mjlab.
- `assets/wuji_hand2/` contains the native right/left XMLs and meshes; training uses the right model.
- `hand_adapter.py` converts raw left-hand actor input and policy actions without task dependencies.
- `playback.py` builds either physical hand around the canonical right policy interface.
- `runner.py` and `policy.py` validate checkpoint compatibility and record provenance.
- `scripts/` contains the training, playback and evaluation entry points.

There is no task-specific PPO loop. The policy architecture is an ELU MLP with
512/256/128 hidden units and observation normalization, trained with RSL-RL PPO.

## Limitations

These are simulation policies inherited from one development lineage, not a
multi-seed benchmark. The selected Flat policy barely lifts its thumb. Thumb
increases thumb participation, but the source measurements report that most
clearances are below 1 mm; it also trades some tracking speed for that participation.
Raised is an exploratory posture control and has not mastered every direction.
These descriptions are historical source findings, not new measurements made by
simply copying checkpoints. Re-evaluate under matched commands, seeds, duration and
heading-hold settings before drawing conclusions.

The inherited position-controller model scales stiffness by 18.7 and damping by
its square root, then applies a 3 Hz low-pass filter, a four-physics-step delay,
and joint speed limits of 2.5/2.8 rad/s. This is an uncalibrated hypothesis for this
Hand 2, not a measured hardware response. Geometry, inertia and XML effort limits
are preserved. Domain robustness, payload adaptation and real-hand performance
are not established. No hardware I/O is included.
