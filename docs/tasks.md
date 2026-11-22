# Tasks and design

This project implements the published crawling protocol from
[Fingers as Legs](https://arxiv.org/pdf/2609.17172) for WujiHand 2 in mjlab.
Baseline follows the reported rewards and adds mild IMU/palm robustness; Flat extends it for bidirectional
locomotion and broader robustness. This is an independent implementation,
not the authors' released code or calibrated robot.

## Supported tasks

| Setting | `WujiHand2-Baseline` | `WujiHand2-Flat` |
| --- | --- | --- |
| Linear command | Independent vx [0, 0.16], vy [-0.16, 0.16] m/s | Both signs of vx/vy; planar norm capped at 0.25 m/s |
| Yaw command | ±0.45 rad/s | ±0.45 rad/s |
| Tracking kernel | Gaussian | Pseudo-Huber |
| Tracking widths | 0.10 m/s, 0.225 rad/s | Same, constant |
| Actor | ELU 512/256/128; 392 inputs, 20 outputs | Same |
| Critic | ELU 512/256/128; 96 inputs | ELU 1024/1024/512/256; 657 inputs |
| Entropy coefficient | 0.005 | 0.005 |
| DR profile | `paper` | `full` |

Baseline samples command components independently, allowing diagonal speeds up
to approximately 0.226 m/s. Flat retains a mixture of straight, lateral, mixed,
turn-in-place and stop commands. Both first expose translation; yaw commands and
yaw tracking start at policy step 18,000 (750 updates). Commands and tracking
velocities use stance-calibrated frame V, which follows the palm after removing
its nominal tilt. V does not remain horizontal as the body tilts.

Physics runs at 200 Hz and the policy at 50 Hz. The position drive, 3 Hz target
filter, nominal 20 ms command delay, joint speed limits and incremental action
scale 0.060 rad are retained. No observation delay is added. Episodes last at
most 20 seconds and terminate on palm contact, roll beyond 35 degrees or pitch
beyond 30 degrees in V.

## Rewards

Baseline uses the weights reported in Table III:

| Term | Weight |
| --- | ---: |
| Linear tracking | 1 |
| Yaw tracking, after step 18,000 | 0.5 |
| Nominal fingertip footprint | -30 |
| Spectral lift | 6.25 → 0.625 |
| Airborne finger direction | -0.5 |
| Non-tip contact | -1 |
| Vertical velocity | -2 |
| Roll/pitch angular velocity | -0.05 |
| Action change | -0.01 |
| Squared motor torque | -0.000025 |
| Squared joint acceleration | -0.00000025 |

Footprint error uses diagonal weights (0.25, 1, 1) in V. Lift rewards filtered
vertical fingertip motion at a command-dependent frequency of 1–3.5 Hz, using a
0.3 s filter, 0.15 N contact threshold and airborne/contact-history gate. Its
internal phase is never an actor input. Baseline gates lift at planar command
speed 0.02 m/s. The coefficient stays 6.25 through step 18,000, then decreases
geometrically to 0.625 at step 54,000 (2250 updates).

Flat inherits this complete lift schedule without freezing it. Its lift also
supports pure turns using equivalent linear speed 0.07 times yaw rate, and its
direction deadband is 0.002 m/s. Flat adds normalized motor effort (-0.02) and
stop motion (-0.3) penalties and uses tracking score
`2 - sqrt(1 + normalized_squared_error)`. Tracking widths never narrow.

## Training and domain randomization

Both tasks use native RSL-RL PPO: 4096 environments, 24 rollout steps per update,
5 epochs, 4 minibatches, clip 0.2, adaptive learning rate starting at 0.001,
gamma 0.99, lambda 0.95 and entropy 0.005. A default run is **13,000 updates**:
8000 before physical DR, then 5000 with physical DR. Baseline's IMU noise and
bias are active from the start. The physical switch is at policy step 192,000
(8000 × 24), independent of the number of worlds and physics substeps.

Physical DR samples and sensor biases are held per episode and change at reset.
After the switch, each world receives physical DR and the larger Baseline gyro
bias on its next reset; gyro white noise changes immediately. There is no gradual
ramp by default. Before the switch, reset pose, model parameters, transport lag
and loads remain nominal. Flat's sensor noise/bias also remain off until then.
The shared `apply_domain_randomization()` in
`common/randomization.py` applies the selected profile inside each task factory.

Baseline's `paper` profile retains the quantified published envelopes and adds
the following mild palm mass/CoM perturbations as engineering settings:

| Parameter | Range after update 8000 |
| --- | --- |
| Sliding friction | 0.3–1.3 |
| Position-drive gain multipliers | 0.78–1.22 |
| Effort-limit multiplier | 1.0–1.5 |
| Dorsal payload | Fixed 0.080 kg |
| Payload CoM perturbation in nominal V | Horizontal ±10 mm; vertical ±15 mm |
| Palm mass and inertia multiplier | Uniform 0.95–1.05 |
| Palm CoM perturbation, native palm axes | Uniform ±2.5 mm per axis |

The 80 g dorsal module is present when settling the reference and throughout
training, including the nominal phase. Only its CoM perturbation starts with DR.
Nominal fingertip friction is 0.88. Baseline adds no external pushes or wrench
pulses and retains nominal command delay.

Baseline's separate `env.imu` configuration specifies uniform half-widths:

| Actor observation error | First 8000 updates | Following 5000 updates |
| --- | --- | --- |
| Gravity white noise, per tilt axis | ±0.25 degrees | ±0.25 degrees |
| Gravity held bias, per tilt axis | ±0.25 degrees | ±0.25 degrees |
| Gyro white noise, per axis | ±0.002 rad/s | ±0.005 rad/s |
| Gyro held bias, per axis | ±0.002 rad/s | ±0.005 rad/s |

Gravity errors are roll/pitch rotations in V, transformed into the palm frame;
the projected vector remains unit length. Each rotation's total tilt can reach
approximately 0.354 degrees; independent noise and held bias compose. Bias is
sampled at reset, while white noise is resampled at every 50 Hz observation.
These errors affect actor inputs before history/normalization; critic observations
stay clean. Playback disables the IMU corruption and physical DR. These are
project settings, not sensor-error amplitudes published in the paper. The early
gyro bias range does not cover all uncorrected offsets measured on the real hand.

Flat's `full` profile retains the experimental ranges and parameter names:

| Parameter | Full-strength range |
| --- | --- |
| Reset joint position | ±0.015 rad |
| Reset root XY / height / yaw / tilt | ±0.02 m / +0.002–0.006 m / ±π / ±3 degrees |
| Palm density multiplier | 1.0–1.35, with physically valid pseudo-inertia |
| Palm CoM, native coordinates | X/Z ±10 mm; Y ±15 mm |
| Sliding friction / drive gains | 0.3–1.3 / 0.78–1.22 |
| Effort-limit multiplier | 0.8–1.0 |
| Command transport delay | 2–6 physics steps, 10–30 ms |
| Joint white noise / held bias | Uniform ±0.005 rad / ±0.005 rad |
| Gravity white noise / held bias | Uniform ±0.01 / ±0.01 per component |
| Gyro white noise / held bias | Uniform ±0.02 / ±0.005 rad/s per component |
| Short push | World XY ±0.5 N, Z 0; torque ±0.005 N·m; duration 0.06–0.16 s, cooldown 2–5 s |
| Sustained load pulse | World XY ±0.15 N, Z [-0.5, 0] N; torque ±0.01 N·m; duration 1–3 s, cooldown 1–4 s |

Sustained force/torque stays constant during a sampled active interval, then is
removed for a sampled cooldown. Pushes and load pulses are independent. Flat
keeps a 20% nominal cohort after the switch. Its dorsal payload stays nominal
while palm pseudo-inertia varies. Strength and group scales remain configurable
through `env.randomization`. Playback disables all DR, pushes and wrench pulses.

Flat's critic receives 96 clean simulator observations, 169 additional values
covering dynamics, motor/controller state, biases, delay and disturbances,
and the exact 392-value actor history through native observation groups.
Only the critic receives the additional privileged block. Value-fit diagnostics
supplement native PPO logging without changing its optimization.

## Implementation

Each variant starts from a fresh `baseline_env_cfg()`. Future experiments should
leave that reference fixed and keep changes in their own task directory.

- `tasks/baseline/` defines the reference model, stance, commands, rewards and PPO.
- `tasks/flat/` applies Flat command and reward changes.
- `common/` defines DR profiles, events, critic state and diagnostics.
- `tasks/__init__.py` registers exactly the two supported tasks.
- `assets/wuji_hand2/` retains native right/left models and their license.
- `hand_adapter.py` converts raw left-hand actor inputs and actions.
- `playback.py`, `policy.py` and `runner.py` enforce the policy interface.
- `scripts/` inside the Python package contains public entry points.
- `viewer/` and `diagnostics/` provide interaction and rollout analysis.

## Fidelity and limits

The paper does not specify the crawl critic architecture, exact tracking kernel,
complete reset/noise/bias ranges, or dorsal module CAD/inertia. Baseline therefore
uses the existing 512/256/128 critic and Gaussian kernel as explicit choices.
Additional reset DR is disabled; Baseline's IMU and palm ranges are explicit
engineering extensions. The dorsal module is a lumped 80 g
body 25 mm along the outward palm normal, with inertia equivalent to a 15 mm-radius
sphere. Nominal placement/inertia are modeling assumptions, not paper values.
Flat's broader noise, palm and event ranges are engineering settings.

The simulator is MuJoCo/mjlab with Hand 2 assets rather than the paper's calibrated
Isaac Lab model. The inherited stiffness scale 18.7, damping scaling, filter and
speed limits have not been calibrated on this physical hand. These configurations
do not establish convergence, walking quality, payload robustness or hardware
performance; those require new training and matched evaluations.
