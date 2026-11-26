# Policy interface

All tasks use the same 392-value actor input and 20 joint commands at 50 Hz.
GetUp supplies a zero velocity command for every history sample. The checkpoint
contains the actor and its learned observation normalizer.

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

Hardware does not need to supply a quaternion: gyro and accelerometer data can
produce these IMU terms through a sensor-to-palm transform and a gravity estimator.
Linear acceleration is not itself the policy's `gravity` observation. Use the
[passive left-hand IMU check](imu-policy-check.md) to compare a recording with the
current preprocessing before deciding about sensor adaptation or retraining.

Commands use the stance frame V, with orientation `q_palm * q_offset` in
MuJoCo's wxyz convention. The offset removes nominal palm tilt. V follows
the palm as it tilts during motion.

## Joint targets

Every 20 ms the controller accumulates the actor output into joint targets
in radians:

```text
target = clip(target + 0.06 * tanh(clip(action, -1, 1)), joint_limits)
```

A zero action holds the previous target. GetUp initializes targets at the
sampled joint angles. The simulator applies a 20 ms transport
delay and a 3 Hz target filter at 5 ms physics steps. Flat preloads the filter
and delay history with nominal targets at reset.

## Left-hand playback and checkpoint loading

`walk-play --hand left` mirrors every raw history sample before applying the
frozen right-hand normalizer. Reflection signs are `(+ − +)` for gravity,
`(− + −)` for angular velocity, and `(+ − −)` for the command. Joint angles,
previous actions and output actions use the same anatomical order and signs
on both hands. [Adapter implementation](../src/thing_learns_to_walk/hand_adapter.py)

Use the task that produced the checkpoint. Loading checks model assets, stance,
observation layout, drive configuration and timing. A full resume also checks
the critic. Native checkpoints carry the interface in `infos.policy_interface`.
Imported policies require a matching `policy-interface.json` next to the file,
with its SHA-256. [Checkpoint validation](../src/thing_learns_to_walk/policy.py)
