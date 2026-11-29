# Kinematic dance references

`walk-dance` generates a procedural dance for the **right** WujiHand 2. The thumb,
middle and little finger maintain geometric contact with the table. The index
and ring finger perform semaphore gestures and alternating waves. Palm sway and
bobbing are compensated by bounded inverse kinematics of the three supports.

The default choreography follows the display motifs in Dario Trovato's
[Peacock Spider Dances to YMCA](https://www.youtube.com/watch?v=xYIUFEQeh3g),
edited from Jürgen Otto's
[Maratus speciosus video](https://www.youtube.com/watch?v=d_yYC5r8xMI), and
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

The default is a continuous 24-second, 48-beat loop sampled at 50 Hz (120 BPM).
Eight three-second phrases connect opening display, double semaphore, call and
response, low sweep, fan sway, rising answer, and high/low maracas. Raised
V-shaped gestures, alternating high/low arms and short display holds follow the
source's visual motifs. Palm lean, turns and crouching follow the same score as
the gestures. The main score uses quintic transitions with zero speed and
acceleration at its accents;
phrase boundaries carry the pose instead of resetting it. An additional bend
travels from the base through the middle flexion joint to the fingertip, with
small faster tip flicks in short packets. The two fingers have offset timing,
and the wave is strongest while raised. In the final six seconds the palm sway
and pulse stop. The base joints hold the fingers high while only the middle and
distal flexion joints shake, then the lift changes and the shake repeats lower.
The bursts stop during the lift change; the fingers return to the opening pose
for the loop seam. Timing is authored for
the robot and is not synchronized to the source soundtrack. No music is included.

`--duration 48` slows the whole sequence by two; `--amplitude 0.5` reduces movement
around the raised pose.
`--root-height` is in metres. `--amplitude 0` produces the static raised pose.
Use a distinct output directory for each reference; existing output is replaced.

`--stage 2` is the default, unified program. `--stage 1` retains the original four
six-second phrases (semaphore, alternating waves, fan sway, bobbing). Stage 2
jointly fits palm translation and all three support fingers, with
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
  code revision, dirty-tree status and reference/generator/choreography SHA-256 hashes.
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
zero-based support finger indices `(0, 2, 4)`, phrase indices and `phrase_names`, floor clearance,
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
trips and both hands. PPO parameter updates and nominal simulated tracking can
be checked through the training, playback and evaluation entry points below.
Hardware performance has not been validated.

The default reference path is `logs/motions/wuji_hand2_dance_stage2.npz`;
generated files are gitignored and must be prepared locally. After generating
stage 2, copy its reference and source report:

```bash
mkdir -p logs/motions
cp logs/dance/stage2/reference.npz logs/motions/wuji_hand2_dance_stage2.npz
cp logs/dance/stage2/report.json logs/motions/wuji_hand2_dance_stage2.source.json
```

The entry points are:

```bash
uv run --locked walk-train WujiHand2-Dance \
  --env.commands.motion.motion-file logs/motions/wuji_hand2_dance_stage2.npz

uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt
uv run --locked walk-play WujiHand2-Dance --checkpoint path/to/model.pt --hand left

uv run --locked walk-evaluate WujiHand2-Dance --checkpoint path/to/model.pt \
  --seconds 24 --num-trials 24 --output logs/evaluation/dance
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
`walk-evaluate` also selects the archived reference, with the same validated
`--motion-file` override. Dance evaluation starts worlds at evenly spaced phases
(the first world starts at frame zero). These are nominal phase tests, not
independent randomized trials. It reports survival, first-episode durations,
mean per-frame joint/gesture/tip RMSE, palm errors, loaded-tripod fraction and
COM margin. Samples after the first failure are excluded from error and motion
statistics; later resets never restore survival. `tracking-trace.npz` retains
the active mask and actual/reference joints for inspecting gesture amplitudes.
Survival alone does not establish imitation: check the trace and rendered motion,
especially the faster middle/distal movements. Velocity/gait and domain
randomization evaluation options do not apply to this protocol.

The `quality` section evaluates movement separately from survival and PPO reward:
joint and tip RMS error, palm orientation, unwanted base/palm motion during
authored holds, and fitted gain/correlation/delay for each gesture joint and palm
rotation axis. Positive delay means that the robot follows late. Constant target
channels have no fitted motion gain. Quality excludes 0.3 s of reset settling;
survival includes the entire episode. Per-phrase and per-cycle errors expose
local failures and accumulating drift. The reported thresholds are explicit
engineering targets, not an aesthetic grade or a hardware guarantee. Use at
least `--seconds 48` to inspect two continuous loops rather than repeated resets.
Additional local FK tip RMS and gravity-vector tilt error distinguish pose
tracking from accumulated world-position/yaw drift with the sensor-only actor.
They do not replace the global error measurements or their thresholds.
For three or more complete loops, the additional drift check limits each world's
increase in cycle-averaged tip error to 0.5 mm relative to its first cycle. A
short accurate rollout does not establish accuracy over a longer run.

The task is built from a fresh Baseline configuration, then replaces its
locomotion command, rewards, observations and terminations. It uses the native
hand without the extra dorsal payload, the same 200 Hz physics / 50 Hz policy
timing, hard joint/effort limits, bounded accumulated actions, drive filtering
and delay. Every joint uses absolute **kp = 1.0 N m/rad** and
**kd = 0.03 N m s/rad**; these override the native XML gains in both training
and playback without changing force limits. Physical domain randomization is
off in this initial recipe; actor
observation noise and small reference-reset perturbations apply in training.
The actor uses joint proprioception, palm-frame gravity/gyro, reference gravity
and fingertip tracking errors from fixed-base FK. It requires no measured global
palm position, full orientation or absolute yaw. Full global tracking errors
remain privileged critic/reward/evaluation quantities. See the
[policy interface](policy-interface.md#dance-tracking-interface) for ordering,
frames and hardware input requirements.
Training episodes span 120 seconds, allowing the policy to experience five loops
without reset. Initial XY offsets are bounded to 1 mm, and loaded-contact slip is
penalized at a 20 mm/s scale. Playback resets remain exact.

Scratch training widens gesture and fingertip imitation tolerances initially,
then tightens them through mjlab's reward curriculum. At control steps
0 / 6,000 / 12,000 / 24,000, gesture position standard deviations are
0.20 / 0.12 / 0.09 / 0.06 rad and both local/world fingertip standard deviations are
12 / 8 / 6 / 4 mm. The final stage starts after 1,000 default PPO updates
(24 steps per rollout), independent of world count. Checkpoint resume restores
the control-step clock and reapplies the corresponding stage. Playback and
evaluation use the final tolerances without a curriculum; movement-quality
thresholds do not change with training stages.

Training samples reference phases adaptively from failure statistics. Playback
starts at frame zero. The duplicate endpoint is dropped and phase wraps without
resetting simulator state. The action term prepares the next reference frame
before physics, so post-integration rewards and the returned observations use
the same phase. The command manager consumes that advance rather than advancing
again, including when some worlds reset. Relative-body rewards refresh their
palm alignment after integration. Reference-state resets seed the incremental action
target, filter and delay history from the sampled joints. Reset calls with
`dt=0` do not advance phase or other environments' reference clocks.

Imitation rewards track palm position/orientation, relative body poses, global
body velocities, joints and five fingertip positions. Fingertip tracking splits
its weight between local hand shape (2) and world placement (1). Local shape
errors are penalized even if joint compensation keeps world tips close to the
reference while the palm pose is wrong.
Local targets are fixed-base FK, consistent with the actor's available signals.
Separate, tighter
gesture position/velocity terms keep the index/ring flexion from being averaged
away by the twelve support joints. Palm position/orientation and palm-specific
velocity terms preserve body expression and quiet pauses. A base-motion cost
applies only when the authored base joints are stationary, with a guard before
and after transitions so that it does not penalize an upcoming lift.
Contact terms favor the
thumb/middle/little tripod, discourage support-point slip, palm/inter-finger
contacts and non-distal contacts, and favor a 5 mm COM projection margin. That
margin uses the actual load-bearing contact triangle and whole-hand subtree COM;
it is a reward objective, not a guarantee about an untrained policy's balance.
Tracking loss terminates an episode after a short reset grace period.

Dance PPO uses the project's existing diagnostic PPO implementation, including
critic-fit metrics and projection of Gaussian noise parameters. Exploration
starts at 0.1 with bounds [0.03, 0.1] and entropy coefficient 0.0005, allowing
precision refinement without changing the deterministic actor interface or
the physical drive delay/filter.
For refinement of an existing checkpoint, `--agent.freeze-actor-normalizer True`
keeps the learned input statistics fixed while the actor continues to train.
It requires `--agent.initial-checkpoint PATH` or a resumed run; scratch training
must learn its own normalization.

Training metrics include joint/tip RMSE, loaded-tripod fraction, COM margin,
phase and the upstream command's tracking/sampling statistics. Checkpoints retain
adaptive-sampling history. Run provenance includes the resolved configuration,
seed, source revision and hashes, archived motion and motion hash. The new
[584-value actor interface](policy-interface.md#dance-tracking-interface) is
incompatible with the previous 596-value Dance actor and 392-value walking
checkpoints. Train a new policy when switching from the old Dance observations;
the previous policy's tracking results do not validate the new actor.
