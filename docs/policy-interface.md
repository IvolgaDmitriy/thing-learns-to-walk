# Policy interface

A checkpoint's tensor dimensions alone do not establish compatibility. The runner
stores and validates `policy_interface` in checkpoint `infos` before loading any
weights, including through the standard mjlab `train` and `play` entry points.
`walk-play` adds an explicit adapter for left-hand playback while retaining the
canonical right-hand checkpoint interface.
Imported checkpoints instead use an adjacent `policy-interface.json` that checks
the exact checkpoint SHA-256. Only load trusted checkpoint files.

The interface records joint order and default pose, root pose, actor terms and
history layout, normalization-related observation configuration, action mapping,
actuator settings, command frame and units, timestep, decimation, mjlab version,
and hashes of the XML and meshes. Learned observation normalizer parameters remain
inside the actor state dictionary and are loaded with the actor.

## Inputs

The actor uses 49 values per observation, with eight chronological samples **per
term**, concatenated in the following term order. The flattened input has 392
values. This is mjlab's term-major history layout, not eight interleaved 49-value
frames.

| Term | Size per sample | Convention |
| --- | ---: | --- |
| `joint_pos` | 20 | Joint position minus nominal targets, radians |
| `gravity` | 3 | Projected gravity in the robot body frame |
| `angular_velocity` | 3 | Body-frame angular velocity, rad/s |
| `last_action` | 20 | Previous action |
| `command` | 3 | vx, vy, yaw rate |

Joint order is `right_finger1_joint1` through `right_finger5_joint4`, finger-major,
four joints per finger. Finger 1 is the thumb. Actor contacts, privileged linear
velocity, and gait phase are not inputs. The critic additionally receives simulator
state, contact and force information. Baseline has 96 critic inputs without history.
Flat has 295 clean/privileged state inputs plus the exact 392-value actor history,
for 687 critic inputs. Additional information is never passed to the actor.

Commands, velocity tracking and fingertip rewards use stance-calibrated V:
`q_V = q_palm * q_offset`. The fixed offset removes the nominal palm tilt and
aligns forward toward the four non-thumb distal links. V follows body tilt;
left is positive Y and counterclockwise yaw is positive Z. Its horizontal
heading projection is used for viewer heading hold and displacement diagnostics.
Quaternions use MuJoCo's wxyz convention.

## Actions and timing

The actor outputs 20 dimensionless actions. Each policy step updates bounded joint
position targets:

```text
target = clip(target + 0.06 * tanh(clip(action, -1, 1)), joint_limits)
```

Targets accumulate and hold at zero action. Physical joint and actuator effort
limits remain active. Target processing, reset behavior, observation normalization,
nominal joint offsets and filtering are part of the trained behavior; replacing
this with absolute position offsets changes the policy interface.

Flat can optionally bound the Gaussian mean with `tanh` before sampling, while
retaining the same action processing, input layout and configured scale range.
The nonparametric transform is recorded as `actor_mean_activation: tanh` in the
checkpoint interface. Native `as_jit()` inference retains the transform.
`walk-play` and `walk-evaluate` select the matching Flat actor from this metadata;
loading these weights as an identity-mean actor is rejected. Default Flat and
Baseline actors retain the identity mean and omit this optional field.

The policy period is 20 ms. Four 5 ms physics substeps update the filtered actuator
model; its target delay is four physics steps in both tasks, including training.
Flat seeds its target filter and transport history with the nominal reset targets;
Baseline keeps its existing reset implementation. There is no observation delay.
Training envelopes are recorded separately from nominal timing.

## Compatibility boundaries

Baseline and Flat share tensor dimensions, nominal payload and stance. Flat's
explicit `preload_on_reset` actuator setting distinguishes its reset/controller
contract, so Baseline and previous Flat checkpoints cannot be loaded into the
rebuilt Flat. Actor-only transfer requires the same actor interface; full training
resume also validates critic architecture and privileged-observation schema.
Command sampling ranges are training distributions retained in the resolved configuration, not
actor-interface restrictions. Frame definitions and units remain strict.
Changes to joint order, observation terms, action scale, model assets, actuator
parameters or timing are rejected even if network dimensions happen to match.
Training uses only the right model. `walk-play --hand left` checks the selected
physical model against the reflected playback configuration, then validates the
checkpoint against the full original right-hand interface. This keeps asset,
stance, observation, action and timing checks active. A raw left environment is
still incompatible with right-hand weights in the ordinary training runner;
left-trained checkpoints are rejected by playback.

This revision uses schema 2. Old schema-1 checkpoints retain their original
meaning and must be used with the code branch that created them. Changing a
sidecar cannot convert the learned command frame or nominal physical model.

## Left-hand adapter

`hand_adapter.py` provides tensor-only `HandAdapter` and `AdaptedHandPolicy`
modules. They require PyTorch but no task configuration, simulator, runner or
hardware connection. The canonical actor input layout remains fixed; the adapter
does not infer its meaning from the active task name. `playback.py` builds the
physical scene separately from this policy boundary.

The native models reflect palm Y. For each unnormalized history sample, the
left-to-right conversion is:

| Term | Multiply by |
| --- | --- |
| Joint position relative to nominal | Twenty `+1` values |
| Projected gravity | `(1, -1, 1)` |
| Body angular velocity | `(-1, 1, -1)` |
| Previous action | Twenty `+1` values |
| Heading-frame `(vx, vy, yaw)` command | `(1, -1, -1)` |

Angular velocity is an axial vector, so its reflection differs from gravity.
Apply the conversion to all eight samples within each term, **before** the
checkpoint's learned observation normalizer. Actor outputs pass through the
action adapter unchanged: both native models already use the same anatomical
joint coordinates, signs, order and limits. Reversing abduction signs would be
incorrect for these assets. The right adapter is an identity mapping.

Playback uses evaluation mode, disables actor gradients and retains the trained
normalizer buffers. It does not optimize or rewrite the checkpoint. The left
scene mirrors the canonical right stance and reward/fall frames without settling
a new left reference. Native left/right geometry and inertia have small export
differences; the adapter does not establish identical dynamic trajectories or
real hardware performance.

Both models retain internal `right_` joint and sensor names as canonical policy
identifiers; they do not identify the physical side. For two-hand integration,
use an adapter and observation history for each hand, and keep each hand's
accumulated targets, actuator filters and reset state independent. Both may use
the same frozen actor and normalizer.

An external heading-hold controller modifies the command only and is an explicit
play/evaluation option. It is not baked into actor weights. Export and hardware
runtime implementations are not provided by this project yet. The tensor-only
adapter can wrap a future exported right-hand actor without the training runner.
