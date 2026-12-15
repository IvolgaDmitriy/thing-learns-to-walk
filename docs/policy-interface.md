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

## Joint targets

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
