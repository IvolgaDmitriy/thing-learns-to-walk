# Policy interface

Baseline, Flat and GetUp share a 392-value actor input and 20 joint commands at
50 Hz. GetUp supplies a zero velocity command for every history sample.
Dance and OK use 584-value actor interfaces, described below. Each
checkpoint contains the actor and its learned observation normalizer.

## Actor inputs

For each term, concatenate its eight samples from oldest to newest, then
concatenate the terms in the order below. Joint order is finger-major, from
`right_finger1_joint1` (thumb) to `right_finger5_joint4` (little finger).

| Term | Values per sample | Convention |
| --- | ---: | --- |
| `joint_pos` | 20 | Joint angle minus nominal target, rad |
| `gravity` | 3 | Projected gravity in palm coordinates |
| `angular_velocity` | 3 | Palm-frame angular velocity, rad/s |
| `last_action` | 20 | Previous action |
| `command` | 3 | Forward and left velocity (m/s), counterclockwise yaw rate (rad/s) |

Commands use the stance frame V, with orientation `q_palm * q_offset` in
MuJoCo's wxyz convention. The offset removes nominal palm tilt. V follows
the palm as it tilts during motion.

## Balance

`WujiHand2-Balance`, `WujiHand2-Balance-v2` and `WujiHand2-Balance-v3` append `joint_vel` after
`command` in the walking layout.
The 20 joint velocities are in rad/s in the same order as the joint angles.
The actor uses **69 values × 16 history samples = 1,104 inputs** at 50 Hz,
ordered by term and then from oldest to newest. Left playback retains the
joint velocity signs and applies the walking reflection to each IMU and
command sample. The policy runs without ball tracking or tactile input.

The critic receives the actor history plus 279 simulator values. These include
the hand centre of mass relative to the ball centre, palm and ball linear
velocities, and ball angular velocity. These four vectors use a horizontal
frame aligned with the stance heading, Z up. Contact forces, drive state,
hand dynamics, ball mass and ball-floor friction also inform the critic.

Balance commands absolute joint offsets around the preloaded stance at 50 Hz.
Each target is `clip(stance_target + 0.25 * clip(action, -1, 1), joint_limits)`
in radians. Zero action returns to the preloaded target. The filter and delay
buffer start at that target. The drive retains the shared 3 Hz filter, 20 ms
delay, slew limits and actuator effort limits.

The 868 g hand in v2 and v3 changes the root pose, nominal joint targets
and mass parameters relative to the original Balance task. Versions 2 and 3
share a policy interface. Use the task that produced the checkpoint to
preserve its training schedule and evaluation metrics.

`WujiHand2-Balance-v4` and `WujiHand2-Balance-v5` take one 69-value frame in the same term order at
50 Hz. The right-hand actor normalizes it and runs a single 256-unit LSTM
followed by a 512–256–128 MLP and the same 20 joint outputs. Left playback
reflects the raw frame before normalization. Each world keeps its own hidden
and cell states across command changes. Both states reset to zero at the
start of every episode. The feedforward critic receives the current actor
frame and 280 simulator values, including the assistance scale. Both tasks
require a recurrent checkpoint and keep ball and contact state out of the actor.
V5 also stores per-world directional results for training resume.

## Incremental joint targets for the other tasks

Every 20 ms the controller accumulates the actor output into joint targets
in radians:

```text
target = clip(target + 0.06 * tanh(clip(action, -1, 1)), joint_limits)
```

A zero action holds the previous target. GetUp, Dance and OK initialize targets at
the sampled joint angles. The simulator applies a 20 ms transport
delay and a 3 Hz target filter at 5 ms physics steps. Flat preloads the filter
and delay history with nominal targets at reset.

## Left-hand playback and checkpoint loading

`walk-play --hand left` mirrors every raw history sample before applying the
frozen right-hand normalizer. For the 392-value interface, reflection signs are `(+ − +)` for gravity,
`(− + −)` for angular velocity, and `(+ − −)` for the command. Joint angles,
previous actions and output actions use the same anatomical order and signs
on both hands. [Adapter implementation](../src/thing_learns_to_walk/hand_adapter.py)

Use the task that produced the checkpoint. Loading checks model assets, stance,
observation layout, drive configuration and timing. A full resume also checks
the critic. Native checkpoints carry the interface in `infos.policy_interface`.
Imported policies require a matching `policy-interface.json` next to the file,
with its SHA-256. [Checkpoint validation](../src/thing_learns_to_walk/policy.py)

## Dance and OK tracking interfaces

Both tasks use **146 values × four history samples = 584 actor inputs**, with the
same term-major, oldest-to-newest ordering and thumb-to-little joint order:

| Term | Values | Convention |
| --- | ---: | --- |
| `joint_pos` | 20 | Angle minus nominal target, rad |
| `joint_vel` | 20 | Joint velocity minus nominal velocity, rad/s |
| `gravity` | 3 | Projected gravity in native palm coordinates |
| `angular_velocity` | 3 | Palm-frame angular velocity, rad/s |
| `last_action` | 20 | Previous action |
| `action_target` | 20 | Accumulated target minus nominal target, rad |
| `motion` | 42 | Two phase values, then 20 absolute reference joint angles (rad) and 20 velocities (rad/s) |
| `reference_gravity` | 3 | Desired unit gravity vector in the reference palm frame, from the clip |
| `tip_position_error` | 15 | Reference minus actual fingertip FK positions, each in its own palm frame, m |

Measured inputs are joint angles/velocities, estimated palm-frame gravity and
gyro. Velocities may come from telemetry or encoder derivatives; raw acceleration
is not an input. Reference gravity comes from the clip. Local fingertip errors
are `FK_palm(q_reference) - FK_palm(q_measured)`, flattened thumb to little, XYZ
per tip. Neither feature requires measured world position, full orientation or
absolute yaw. The critic adds 367 simulator values for Dance (951 total)
or 185 for OK (769 total).

Actions use the shared mapping and timing above. Reference-state resets seed
accumulated targets, filter and delay history from the sampled joints.
All 20 drives use **kp = 1.0 N m/rad**, **kd = 0.03 N m s/rad**;
checkpoint loading validates both gains. [OK](ok.md) additionally constrains
the middle-finger targets during the rise.

For left playback, `hand_adapter.py` reflects Y for gravity/reference-gravity
and local tip-error vectors, and X/Z for gyro, before the frozen right normalizer.
Phase, joint values and actions keep their signs. The physical left reference
uses a reflected palm root and native left-hand FK with the same joint angles.

Checkpoints bind the right-reference SHA-256, tracked bodies, command semantics
and phase/reset convention. Identical relocated clips are accepted. The two
tasks encode time differently.

- Dance uses sin(2π phase) and cos(2π phase). It drops the duplicate endpoint
  and wraps without resetting physics.
- OK uses phase and 1 − phase. It stops at phase 1 and holds the last frame.
