# Policy interface

Baseline, Flat and GetUp share a 392-value actor input and 20 joint commands at
50 Hz. GetUp supplies a zero velocity command for every history sample. The
experimental Dance task uses a separate 596-value actor interface, described
below. Each checkpoint contains the actor and its learned observation normalizer.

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

A zero action holds the previous target. GetUp and Dance initialize targets at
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

## Dance tracking interface

Dance uses four history samples, with the same term-major, oldest-to-newest
ordering. There are 149 values per sample:

| Term | Values | Convention |
| --- | ---: | --- |
| `joint_pos` | 20 | Angle minus nominal target, rad |
| `joint_vel` | 20 | Joint velocity minus nominal velocity, rad/s |
| `gravity` | 3 | Projected gravity in native palm coordinates |
| `angular_velocity` | 3 | Palm-frame angular velocity, rad/s |
| `last_action` | 20 | Previous action |
| `action_target` | 20 | Accumulated target minus nominal target, rad |
| `motion` | 42 | Sine/cosine of phase, then reference joint positions and velocities |
| `anchor_position` | 3 | Reference palm minus actual palm position, in actual palm coordinates, m |
| `anchor_orientation` | 3 | Principal reference rotation error in actual palm coordinates, rad |
| `tip_positions` | 15 | Five reference tips relative to the actual palm, in palm coordinates, m |

The reference joint values are absolute angles/velocities. Joint order remains
thumb through little, four joints each. Actions retain the existing bounded
accumulated-tanh mapping, 20 ms transport delay and 3 Hz drive filter. On a
reference-state reset, accumulated action targets, filter state and transport
history are seeded from that reference frame rather than the nominal stance.
All 20 Dance drives use absolute kp=1.0 and kd=0.03. Both values are included in
the actuator interface; checkpoints trained with different gains are rejected.

The left actor conversion stays in `hand_adapter.py`, before the frozen right
normalizer: polar position vectors reflect Y, axial rotation/velocity vectors
reflect X and Z, and phase/joint values keep their signs. The command constructs
a physical left reference by reflecting the palm root and applying the same
joint angles to the native left model's forward kinematics. This is playback of
the right-trained policy; there is no left training configuration.

Dance checkpoints record the canonical right motion-file SHA-256, tracked body
names, reference command semantics and phase/reset convention. Relocating an
identical reference is allowed; substituting another clip is incompatible.
The actor uses simulated anchor position/orientation estimates. Hardware state
estimation and deployment for this interface have not been implemented.
