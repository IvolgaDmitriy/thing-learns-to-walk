# Locomotion tasks

Both tasks train the right WujiHand 2 to follow a planar velocity and yaw command.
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

## Training schedule

Both tasks run 13,000 PPO updates from scratch, with 24 policy steps per update.
Mild IMU noise and bias apply throughout. At update 8000, training enables
physical randomization at episode reset, including friction, drive gains, effort
limits, palm mass and center of mass. Playback uses nominal dynamics.
