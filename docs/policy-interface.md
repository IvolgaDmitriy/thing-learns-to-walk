# Policy interface

Baseline, Flat and GetUp share a 392-value actor input and 20 joint commands at
50 Hz. GetUp supplies a zero velocity command for every history sample. The
experimental Dance task uses a separate 584-value actor interface, described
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
ordering. There are 146 values per sample (584 with history):

| Term | Values | Convention |
| --- | ---: | --- |
| `joint_pos` | 20 | Angle minus nominal target, rad |
| `joint_vel` | 20 | Joint velocity minus nominal velocity, rad/s |
| `gravity` | 3 | Projected gravity in native palm coordinates |
| `angular_velocity` | 3 | Palm-frame angular velocity, rad/s |
| `last_action` | 20 | Previous action |
| `action_target` | 20 | Accumulated target minus nominal target, rad |
| `motion` | 42 | Sine/cosine of phase, then reference joint positions and velocities |
| `reference_gravity` | 3 | Desired unit gravity vector in the reference palm frame, from the clip |
| `tip_position_error` | 15 | Reference minus actual fingertip FK positions, each in its own palm frame, m |

Measured actor inputs require joint encoders, palm-frame gravity and gyro.
Joint velocities must come from telemetry or an encoder derivative. The target
gravity vector is computed from the stored reference, without measuring a
global orientation. Together with measured gravity it describes tilt; neither
vector observes absolute yaw. Accelerometer data can be used to estimate gravity,
as in the deployment gravity/gyro path; raw acceleration is not an actor input.

For fingertip `i`, the local error is
`R_ref.T * (tip_ref[i] - palm_ref) - R_actual.T * (tip_actual[i] - palm_actual)`.
Each term is fixed-base FK from its own joint angles. Translation and yaw of
the actual hand cancel, so this feature can be reproduced from joint encoders
without a world-position or world-orientation estimate. Training adds up to
0.5 mm uniform noise per local error component.

The critic retains 367 simulator values, including the full reference palm
position/orientation errors, world-relative targets, contacts and COM margin;
with actor history its input is 951 values. Rewards and evaluation may also
use global simulation state. Those quantities never enter the actor inputs.

The reference joint values are absolute angles/velocities. Joint order remains
thumb through little, four joints each. Actions retain the existing bounded
accumulated-tanh mapping, 20 ms transport delay and 3 Hz drive filter. On a
reference-state reset, accumulated action targets, filter state and transport
history are seeded from that reference frame rather than the nominal stance.
All 20 Dance drives use absolute kp=1.0 and kd=0.03. Both values are included in
the actuator interface; checkpoints trained with different gains are rejected.

The left actor conversion stays in `hand_adapter.py`, before the frozen right
normalizer: gravity and local position-error vectors reflect Y, angular velocity
reflects X and Z, and phase/joint values keep their signs. The command constructs
a physical left reference by reflecting the palm root and applying the same
joint angles to the native left model's forward kinematics. This is playback of
the right-trained policy; there is no left training configuration.

Dance checkpoints record the canonical right motion-file SHA-256, tracked body
names, reference command semantics and phase/reset convention. Relocating an
identical reference is allowed; substituting another clip is incompatible.
The previous 596-value Dance actor depended on global palm pose and is
incompatible with this interface. Loading its weights is rejected; train a new
policy with the current observations. The standalone hardware controller/export
for Dance has not been implemented.
