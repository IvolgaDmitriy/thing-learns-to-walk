# Kinematic dance references

`walk-dance` generates a procedural dance for the **right** WujiHand 2. The thumb,
middle and little finger maintain geometric contact with the table. The index
and ring finger perform semaphore gestures and alternating waves. Palm sway and
bobbing are compensated by bounded inverse kinematics of the three supports.

The choreography is inspired by Jürgen Otto's
[Maratus speciosus video](https://www.youtube.com/watch?v=d_yYC5r8xMI) and
[Hill & Otto's illustrated ethogram](https://peckhamia.com/peckhamia/PECKHAMIA_119.1.pdf).
It is authored in robot coordinates, with slower timing and different morphology;
it is not a reconstruction of the spider's 3D motion. No source video, images or
third-party motion data are distributed with the generator.

## Generate and render

From the repository root:

```bash
uv run --locked walk-dance --output logs/dance/kinematic
MUJOCO_GL=egl uv run --locked walk-dance --video --output logs/dance/kinematic
MUJOCO_GL=egl uv run --locked walk-dance --stage 2 --video --output logs/dance/stage2
```

The default is a 24-second loop sampled at 50 Hz. The four six-second phrases are
semaphore, alternating waves, fan sway and bobbing. `--duration 48` slows the whole
sequence by two; `--amplitude 0.5` reduces movement around the raised pose.
`--root-height` is in metres. `--amplitude 0` produces the static raised pose.
Use a distinct output directory for each reference; existing output is replaced.

`--stage 1` is the original choreography and remains the default. `--stage 2`
adds continuous body rolls, deeper crouching and larger motion of the support
joints. It jointly fits palm translation and all three support fingers, with
material contact-point targets and a 2.3 rad/s per-step speed bound on the support
joints. Palm orientation follows the authored reference. The beginning and end
hold the raised pose so that the loop settles before closing.

Stage 2 requires the world-vertical COM projection to remain at least **5 mm**
inside the actual support triangle in every frame. It also checks floor contact
and clearance, and rejects a sequence that violates these constraints or cannot
close smoothly. The video shows the support polygon in cyan and COM projection
in yellow, including a top-view inset. `--root-height` specifies the desired
height; the fitted stage-2 height can differ to preserve the tripod.

Generation runs on CPU and does not need CUDA, a checkpoint, or network access.
MP4 rendering requires `ffmpeg` on PATH and a working MuJoCo OpenGL backend.
`--video-fps` defaults to 25 and must divide `--fps`. Two fixed cameras show the
same motion. Orange fingers gesture; the other three support the palm.

Outputs under the gitignored `logs/` directory:

- `reference.npz`: named joint and body trajectories, velocities, support masks
  and geometric diagnostics.
- `report.json`: resolved settings, source references, units, geometry checks,
  code revision, dirty-tree status and reference/generator SHA-256 hashes.
- `preview.mp4`: two-camera rendering when `--video` is enabled.

## Reference interface

NPZ schema version 1 contains `fps`, `time_s`, `hand_side`, `joint_names`,
`joint_limits`, `body_names`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`,
`body_lin_vel_w`, and `body_ang_vel_w`. Joint angles are radians, distances are
metres, and time is seconds. Quaternions use MuJoCo's **wxyz** convention; body
linear and angular velocities are expressed in the world frame.
Additive fields include `stage`, whole-hand `com_pos_w`, and
`support_material_point_w`, alongside the actual distal contact surface positions
in `support_surface_w`.

The 20 joints use the asset's thumb-to-little ordering. Body arrays include every
robot body in asset order, excluding MuJoCo's world body. These six trajectory
arrays can be read by mjlab 1.6's `MotionLoader`; select body indices through
`body_names`. Additional fields include full MuJoCo `qpos`, fingertip positions,
zero-based support finger indices `(0, 2, 4)`, phrase indices, floor clearance,
self-contact distances and COM projection margin. The final frame repeats the
initial pose, and velocities use periodic central differences.

This is a motion-reference format, separate from the walking checkpoint/policy
interface. `WujiHand2-Dance` consumes it through a named, validated tracking
command. Loading arrays in `MotionLoader` alone establishes data-format
compatibility only. The Dance loader additionally requires matching side,
timestep, joint/body names and ordering, joint limits, normalized wxyz
quaternions, finite arrays, three fixed support fingers and a closed-loop seam.
It also checks joint velocities against the frame spacing and samples native
forward kinematics to catch geometry, frame, quaternion-convention and unit
mismatches before using a clip.
The model uses the native hand without Baseline's additional 80 g dorsal payload;
adding that payload changes the body list and mass properties.

## Geometric checks and physical limits

`report.json` records joint-limit violations, maximum joint speed, support IK
error, minimum mesh clearance, self-penetration, fingertip movement and loop-seam
error. It also includes palm tilt, height excursion and each support joint's
angular range. In stage 1, support tip sites hold their world XY positions while
the lowest distal collision surface touches Z=0. Contact may be on the distal
shell or sensor pad.
The contact surface can migrate slightly as the finger rolls; the report measures
this migration. Exact no-slip material contact and exclusive soft-pad contact are
not enforced.

Stage 2 targets material points on the initially contacting distal geometry and
penalizes table penetration. Contact targets are soft, and the actual lowest
surface can roll slightly; the COM check uses the actual surface triangle rather
than the target points. The report distinguishes surface migration from material
point movement and records the required COM margin.

Palm rotation is prescribed; stage 2 fits root translation. `mj_forward` checks
geometry without stepping dynamics; contact forces are not evidence of support.
Positive COM projection
margin is a geometric indication only and does not account for accelerations.
Gravity compensation, friction, torque, the project's delayed/filtered actuator
response and dynamic stability still need
separate validation before using a reference for physical imitation learning.
Changing duration changes velocities and accelerations. This tool does not train
a policy, verify hardware tracking, or produce a hardware command stream.

## Experimental physical tracking task

`WujiHand2-Dance` is an experimental implementation of a BeyondMimic-style task,
using mjlab 1.6's existing motion command, adaptive failure sampling, ghost
reference visualization, managers and PPO runner. It is a hand-specific recipe,
not a reproduction of the humanoid BeyondMimic protocol. CPU and CUDA integration
checks cover reference loading, physical rollouts, checkpoint/inference round
trips and both hands. Policy learning, dance quality and hardware performance
have not been validated.

The prepared reference is `logs/motions/wuji_hand2_dance_stage2.npz`, copied from
the generated stage-2 loop; its source report is alongside it as
`wuji_hand2_dance_stage2.source.json`. These generated files are gitignored.
To prepare it again after generating stage 2:

```bash
mkdir -p logs/motions
cp logs/dance/stage2/reference.npz logs/motions/wuji_hand2_dance_stage2.npz
cp logs/dance/stage2/report.json logs/motions/wuji_hand2_dance_stage2.source.json
```

The training CLI/configuration is checked without starting PPO. Playback is
checked with untrained native checkpoints; this does not establish dance quality.
The entry points are:

```bash
uv run --locked walk-train WujiHand2-Dance \
  --env.commands.motion.motion-file logs/motions/wuji_hand2_dance_stage2.npz

uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt
uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt --hand left
```

For a short CPU smoke run without a checkpoint or policy updates:

```bash
uv run --locked walk-play WujiHand2-Dance --agent zero --viewer none --steps 35 --device cpu
```

A zero policy holds the reset target while the reference advances. This checks
execution and finite observations/rewards, not successful imitation.

Playback selects `motion/reference.npz` archived beside the checkpoint when
available. `--motion-file PATH` overrides that selection; the file must match the
checkpoint's reference SHA-256. The Viser viewer exposes the native reference
ghost and paused motion scrubber; there are no velocity joysticks for this task.
`walk-evaluate` currently rejects Dance because its locomotion/recovery protocol
does not describe motion tracking.

The task is built from a fresh Baseline configuration, then replaces its
locomotion command, rewards, observations and terminations. It uses the native
hand without the extra dorsal payload, the same 200 Hz physics / 50 Hz policy
timing, hard joint/effort limits, bounded accumulated actions, drive filtering
and delay. Physical domain randomization is off in this initial recipe; actor
observation noise and small reference-reset perturbations apply in training.

Training samples reference phases adaptively from failure statistics. Playback
starts at frame zero. The duplicate endpoint is dropped and phase wraps without
resetting simulator state. Reference-state resets seed the incremental action
target, filter and delay history from the sampled joints. Reset calls with
`dt=0` do not advance phase or other environments' reference clocks.

Imitation rewards track palm position/orientation, relative body poses, global
body velocities, joints and five fingertip positions. Contact terms favor the
thumb/middle/little tripod, discourage support-point slip, palm/inter-finger
contacts and non-distal contacts, and favor a 5 mm COM projection margin. That
margin uses the actual load-bearing contact triangle and whole-hand subtree COM;
it is a reward objective, not a guarantee about an untrained policy's balance.
Tracking loss terminates an episode after a short reset grace period.

Training metrics include joint/tip RMSE, loaded-tripod fraction, COM margin,
phase and the upstream command's tracking/sampling statistics. Checkpoints retain
adaptive-sampling history. Run provenance includes the resolved configuration,
seed, source revision and hashes, archived motion and motion hash. The new
[596-value actor interface](policy-interface.md#dance-tracking-interface) is
incompatible with existing 392-value walking checkpoints.
