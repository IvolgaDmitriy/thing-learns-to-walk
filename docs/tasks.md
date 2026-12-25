# Locomotion tasks

`WujiHand2-OK` adds a one-shot flange rise and a recorded OK gesture. See the
[OK guide](ok.md) for its bundled policy, training recipe and reference contract.

`WujiHand2-Dance` learns to track a procedural dance reference. See
[dance generation, training and evaluation](dance.md).

The walking tasks train the right WujiHand 2 to follow a planar velocity and yaw command.
Baseline implements the crawling protocol from *Fingers as Legs* in MuJoCo.
The 80 g dorsal payload, palm mass variation and IMU noise are modeled in this
repository. [Paper](https://arxiv.org/abs/2609.17172)

| | `WujiHand2-Baseline` | `WujiHand2-Flat` |
| --- | --- | --- |
| Forward velocity | 0 to 0.16 m/s | −0.16 to 0.16 m/s |
| Lateral velocity / yaw rate | ±0.16 m/s / ±0.45 rad/s | Same |
| Parallel environments | 4096 | 2048 |
| Checkpoint interval | 100 updates | 250 updates |
| Critic inputs | 96 simulator values | 295 simulator values and the 392-value actor history |

## Commands and rewards

Baseline samples forward and lateral velocity independently. Yaw starts at
update 750. Rewards track velocity, encourage fingertip lift and keep the
fingertips near the settled stance. Palm contact or excessive tilt ends an episode.
[Baseline configuration](../src/thing_learns_to_walk/tasks/baseline/env_cfg.py)

Flat starts with the same commands. From updates 1500 to 3000 it introduces
backward motion. From 3000 to 4000 it adds pure translations, turns in place and
stops. In the final distribution, 15% of commands request a stop.

Flat doubles the tracking, footprint and joint-acceleration weights. It also
penalizes support on the back of a finger, prolonged unloading and joint motion
at rest. Pad or tip contact must carry load for 60 ms to qualify as support.
After 0.6 s without support, the unloading penalty ramps up over the next 0.6 s.
[Flat configuration](../src/thing_learns_to_walk/tasks/flat/env_cfg.py) ·
[Reward terms and weights](../src/thing_learns_to_walk/tasks/flat/rewards.py)

## Balance on a basketball

`WujiHand2-Balance` starts with all five fingertips on a freely rolling size 7
basketball. The hand's centre of mass starts over the centre of the ball. A single
smooth sphere handles contact, with thin-shell inertia and visual seams. The
nominal circumference is 760 mm and mass is 600 g, the midpoints of the
[FIBA size 7 ranges, Table 1](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-official-basketball-rules-and-basketball-equipment.pdf#page=12).
The rigid model approximates rolling and omits inflation and shell deformation.

The policy commands only the hand. It earns velocity reward for tracking the
requested XY velocity with both the palm and ball and tracking yaw with the
hand. The ball velocity uses the horizontal projection of the hand's heading.
The task also rewards keeping the hand centred and sharing support across at
least three tips. Slippage against the floor and non-tip support incur penalties.
Palm or ground contact, excessive tilt, a 65 mm lateral offset, insufficient
height or 100 ms without fingertip contact ends the episode.

Training uses 2,048 right hands with 24 policy steps per PPO update.

| Updates | Command and dynamics schedule |
| --- | --- |
| 0–499 | Balance at rest with small initial hand velocity perturbations |
| 500–3,999 | Raise the maximum XY speed linearly to 0.10 m/s in any direction |
| 2,500–3,999 | Also raise the maximum yaw rate to 0.25 rad/s |
| 4,000–4,999 | Full commands, including stops, on nominal dynamics |
| 5,000–7,499 | Ramp up hand randomization, ball mass (580–620 g) and ball-floor friction (0.5–1.1) |
| 7,500–9,999 | Full command and randomization ranges |

The [actor](policy-interface.md#balance) uses 16 samples of encoder and IMU
data, prior actions and velocity commands. The critic has access to ball
motion, contacts and randomized physical parameters during training.
See the [training and evaluation commands](workflows.md#balance-on-a-basketball).

### Balance v2

`WujiHand2-Balance-v2` uses the 868 g hand from OK, including the 69 g mount.
The model omits the separate dorsal payload. Its starting joint angles and
holding torques come from a new five-contact equilibrium on the same ball.

During translation, tighter velocity rewards and a fivefold reduction in the
footprint penalty let the fingers move away from their starting positions.
The progress reward measures signed ball displacement along the command over
200 ms, discounts floor slip and requires at least two loaded tips. A transfer
earns credit when a previously loaded tip spends at least 60 ms in the air,
returns over 2 mm against the command relative to the palm and takes load
again as the ball advances. Stops retain the original stance rewards.

| PPO updates | Training schedule |
| --- | --- |
| 0–499 | Practise holding the starting pose with IMU noise and small initial velocity perturbations |
| 500–999 | Introduce translations and ramp up the progress and transfer rewards |
| 500–2,499 | Raise the upper translation speed from 0.02 to 0.10 m/s. Keep stops and a 0.02 m/s minimum for sampled translations |
| 2,000–2,999 | Raise the yaw limit to 0.25 rad/s |
| 3,000–3,999 | Increase physical randomization to full strength at reset |
| 4,000–7,999 | Use full ranges, keeping 10% of resets at nominal physical values |

The [OK randomization settings](../src/thing_learns_to_walk/tasks/ok/randomization.py)
vary total hand mass by ±20%. Individual segment weights vary by ±35% before
normalization to the sampled mass. The mount stays fixed. Local centre of mass
offsets reach ±25 mm per palm axis and ±5 mm per finger segment axis. Each
finger and the palm sample friction independently in 0.25–1.8, and the mount
uses 0.15–1.5. Contact time constants span 8–25 ms and damping ratios 0.8–1.2.
Motor gains vary by ±22% and effort limits stay within 80–100% of nominal.
The ball mass and floor friction use the original Balance ranges. The walking
IMU noise model remains active throughout training.

### Balance v3

`WujiHand2-Balance-v3` adds a straight-line stepping stage and keeps the
[v2 hand, ball and physical randomization](#balance-v2). The policy receives
the same encoder, IMU, action and command history. Contact timing and ball
motion are available to the reward terms and critic only.

| PPO updates | Training schedule |
| --- | --- |
| 0–499 | Balance at rest on the free ball |
| 500–999 | Practise forward and backward steps at 0.02 m/s, interspersed with stops |
| 1,000–1,499 | Fade out lateral assistance and shift the stepping rewards to forward rolling |
| 1,500–2,749 | Practise all planar directions on the free ball, raising the speed limit to 0.10 m/s |
| 2,250–2,999 | Raise the yaw limit to 0.25 rad/s |
| 3,000–3,999 | Ramp up the OK hand and ball randomization ranges |
| 4,000–7,999 | Use full randomization with 10% nominal physical resets |

During straight travel in the practice stage, a spring and damper act at
the ball centre across the hand's heading. The lateral force is capped at
0.75 N. It supplies zero torque and zero force along the requested direction.
Playback and evaluation always use the free ball, including randomized tests.

A finger must support at least 0.15 N for 40 ms, break contact for 60 ms,
return at least 2 mm against the command relative to the palm and sustain
load for another 40 ms. Two distinct fingers completing returns at least
60 ms apart within one second earn alternation credit. A third increases
that credit. During practice, an unloaded backward stroke also earns a
small introductory reward.

The task rewards loaded tips moving forward relative to the palm. After
practice, positive stroke and alternation rewards require forward ball motion
after discounting floor slip. Three tips remaining in contact for over 0.6 s
incur a penalty when the ball advances below half the requested speed. Stops
and pure turns are exempt. Positive progress credit fades as the hand's
centre of mass moves from 10 to 30 mm off the ball centreline.

### Balance v4

`WujiHand2-Balance-v4` uses the 868 g hand, size 7 ball and preloaded stance
from [v2](#balance-v2). It trains a [recurrent actor](policy-interface.md#balance)
in 2,048 worlds with 10 s episodes. The recurrent policy and progressively
weaker support draw on the [Microduck basketball experiments](https://github.com/Vottivott/microduck-playground/tree/aa5bd7909873a807fb9f4045f491519c443142e7/experiments/basketball).

Each world advances independently on reset. Surviving 6 s qualifies for
the next balance stage. Falling before 1.5 s moves the world back one stage.
During translation, promotion also requires at least 6 cm of requested travel,
at least half that requested distance rolled in the commanded direction,
and absolute net transverse drift within 2 cm plus 15% of requested travel.
For example, a 6 s trial at 2 cm/s requires 6 cm of progress. When the hand
falls during translation, scoring excludes its last second, including that
second of survival. Stops and pure turns alone cannot advance the rolling stages.

| Stages | Commands | Support levels |
| --- | --- | --- |
| 0–5 | Hold still | 100%, 50%, 25%, 10%, 3%, 0% |
| 6–10 | Forward or backward at 0.02 m/s, or stop | 50%, 25%, 10%, 3%, 0% |
| 11–12 | Planar translations up to 0.02 then 0.04 m/s | Free |
| 13–14 | Up to 0.06 then 0.10 m/s with yaw up to 0.12 then 0.25 rad/s | Free |
| 15–16 | Full command range with medium then full physical randomization | Free |

Training support centres the ball horizontally, damps its rotation, levels
the stance and centres the hand over the ball. During straight trials both
centring forces act only across the initial heading. The ball receives no
propulsive torque. From stage 11, commands change every 4–7 s and the palm
receives horizontal velocity perturbations up to 0.035 m/s per axis every
2–4 s. Playback and evaluation always disable assistance and pushes.

| Physical range | Stages 0–14 | Stage 15 | Stage 16 |
| --- | ---: | ---: | ---: |
| Total mass variation | ±2% | ±5% | ±20% |
| Palm CoM shift per axis | ±3 mm | ±10 mm | ±25 mm |
| PD gain variation | ±3% | ±10% | ±22% |
| Finger friction | 0.8–1.2 | 0.5–1.5 | 0.25–1.8 |

Ten percent of training resets retain nominal dynamics. Other physical
ranges, including ball mass and floor friction, use 10%, 25% and 100% of
the v2 variation respectively. The training IMU uses its full noise range.

The reward tracks palm and ball velocity separately. Signed rolling progress
includes backward motion and discounts floor slip. Positive displacement
requires two loaded tips and a hand CoM within 35 mm of the ball centreline.
Posture, height and fingertip clearance allow different stepping patterns.
Evaluation still measures the [v3 finger returns](#balance-v3).

### Balance v5

`WujiHand2-Balance-v5` keeps the [v4 hand, LSTM, stage schedule and physical
randomization](#balance-v4). Each world must now pass a forward trial **and**
a backward trial at every rolling stage. A straight trial uses the v4
survival, distance and lateral drift thresholds. The peak heading deviation
must also stay within 0.35 rad (about 20 degrees). Each stage change clears
that world's results. Once one direction passes, the other gets 80% of
straight trials.

At stages 6–10, straight commands remain at 2 cm/s. From stage 11, 40% of
nonzero initial commands become straight trials held for the episode,
at speeds from 2 cm/s to the smaller of 4 cm/s and the stage limit.
Advancing at these stages also requires a successful episode with command
resampling. Stops and turns alone cannot earn directional credit.

For translations with zero requested yaw, the rolling reward measures
displacement in the heading frame at the start of the command. A separate
cost penalizes heading drift. A requested turn releases the heading target.
Slow movement on three continuously loaded fingers incurs a penalty.
Forward commands reward the initial unloaded fingertip reach and then
[alternating finger returns](#balance-v3) during supported rolling.
These signals use simulator state during training. The actor inputs stay
the same as in v4.

## GetUp

`WujiHand2-GetUp` recovers the settled Baseline stance at any heading. Training
uses 2048 right hands. On reset, joint angles are sampled within their limits,
self-intersecting poses are rejected, and the lowest collision surface is
placed on the table. Orientations cover the full sphere. In training, 20% of
starts are near the stance to practice the final lift and hold. Evaluation uses
unrestricted starts for every trial.

The recovery critic takes 295 simulator values and the 392-value actor history.
Its hidden layers have 1024, 1024, 512 and 256 units. The privileged inputs include
drive state, physical randomization, per-finger pad loads and time under the
zero command. GetUp uses the same physical randomization schedule as Flat.

The reward first encourages leveling the palm. As it turns upright, height and
joint posture become more important. Each pair of fingers in contact incurs a
weight of −1, averaged over the four physics substeps per policy step. The
penalty covers all finger links and tip pads. Contact with the table is allowed
while turning over.
A successful recovery requires 0.5 s within 12° of level and 15 mm of nominal
height, all joints within 0.30 rad of the reference, at least three loaded
fingertips, no palm contact and low palm and joint speeds.

## Training schedule

Baseline, Flat and GetUp run 13,000 PPO updates from scratch, with 24 policy steps per update.
Mild IMU noise and bias apply throughout. At update 8000, training enables
physical randomization at episode reset, including friction, drive gains, effort
limits, palm mass and center of mass. Playback uses nominal dynamics.
