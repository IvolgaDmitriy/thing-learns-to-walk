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
interface. There is no registered dance training task. Loading the arrays in
`MotionLoader` establishes data-format compatibility only; it does not establish
compatibility with an arbitrary training configuration or checkpoint. A consumer
must match side, timestep, joint/body names and ordering, model geometry and units.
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
