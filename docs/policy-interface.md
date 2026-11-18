# Policy interface

A checkpoint's tensor dimensions alone do not establish compatibility. The runner
stores and validates `policy_interface` in checkpoint `infos` before loading any
weights, including through the standard mjlab `train` and `play` entry points.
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
state, contact and force information; its input has 96 values without actor history.

The command uses a palm-heading frame: the hand's native -Z axis projected onto
world XY defines forward, left is positive Y, and counterclockwise yaw is positive.
The nominal footprint reward uses a separate stance-levelled frame derived by
settling the model. Quaternions use MuJoCo's wxyz convention.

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

The policy period is 20 ms. Four 5 ms physics substeps update the filtered actuator
model; its target delay is four physics steps. Thumb contact cycles are counted
at physics rate, preserving contacts between policy samples. Step accounting is
reward/evaluation state and is not fed to the actor.

## Compatibility boundaries

Flat and Thumb have identical inference interfaces. Loading between them is
allowed for explicit fine-tuning; the selected task's rewards still determine
future training. Raised uses a different settled pose and must load Raised weights.
Changes to joint order, observation terms, action scale, model assets, actuator
parameters or timing are rejected even if network dimensions happen to match.
Left and right models therefore require separate checkpoints. Their internal
joint and sensor names use the existing `right_` prefix for both sides; the
selected model and its asset hashes, rather than that prefix, identify the side.

An external heading-hold controller modifies the command only and is an explicit
play/evaluation option. It is not baked into actor weights. Export and hardware
runtime implementations are not provided by this project yet.
