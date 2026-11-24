# Tasks and design

This project implements the published crawling protocol from
[Fingers as Legs](https://arxiv.org/pdf/2609.17172) for WujiHand 2 in mjlab.
Baseline follows the reported rewards and adds mild IMU/palm robustness; Flat extends it for bidirectional
locomotion, useful finger support and quiet stopping. This is an independent implementation,
not the authors' released code or calibrated robot.

## Supported tasks

| Setting | `WujiHand2-Baseline` | `WujiHand2-Flat` |
| --- | --- | --- |
| Linear command | Independent vx [0, 0.16], vy [-0.16, 0.16] m/s | Independent vx/vy ±0.16 m/s; same diagonal maximum, about 0.226 m/s |
| Yaw command | ±0.45 rad/s | ±0.45 rad/s |
| Tracking kernel | Gaussian | Same |
| Tracking widths | 0.10 m/s, 0.225 rad/s | Same, constant |
| Actor | ELU 512/256/128; 392 inputs, 20 outputs | Same |
| Critic | ELU 512/256/128; 96 inputs | ELU 1024/1024/512/256; 687 inputs |
| Entropy coefficient | 0.005 | 0.005 |
| DR profile | `paper`, including the current IMU/palm extensions | Same |

Baseline samples command components independently, allowing diagonal speeds up
to approximately 0.226 m/s. Flat samples 15% exact stops; the remaining commands
are equally split between mixed, pure longitudinal, pure lateral and pure yaw
motions. Before yaw is enabled, the pure-yaw share becomes mixed translation.
Both first expose translation; yaw commands and
yaw tracking start at policy step 18,000 (750 updates). Commands and tracking
velocities use stance-calibrated frame V, which follows the palm after removing
its nominal tilt. V does not remain horizontal as the body tilts.

Flat also provides an optional command bootstrap, disabled by default. Set
`env.commands.twist.bootstrap_steps` to sample Baseline's forward-biased
component distribution first, with no pure-axis/turn modes or exact stops.
An optional `mixed_ramp_steps` first blends this distribution into mixed
bidirectional commands, introducing negative vx before pure modes and stops.
`bootstrap_ramp_steps` then blends into the full Flat mixture at command
resampling. All counters use policy steps; the limits and inherited yaw warmup
stay fixed. All defaults are zero. Held commands and playback bypass sampling.
Native restoration of the global step counter restores the blend; no previous
policy is required. `Metrics/twist/bidirectional_fraction` reports the share of
bidirectional sampling, while `Metrics/twist/full_mixture_fraction` reports the
share that includes pure modes and stops.

Physics runs at 200 Hz and the policy at 50 Hz. The position drive, 3 Hz target
filter, nominal 20 ms command delay, joint speed limits and incremental action
scale 0.060 rad are retained. No observation delay is added. Episodes last at
most 20 seconds and terminate on palm contact, roll beyond 35 degrees or pitch
beyond 30 degrees in V.

Flat preloads its target filter and transport-delay history with the nominal
joint targets on reset. This preserves servo preload in the settled stance,
avoiding an initial zero-target transient. Its filter, speed limits, gains and
delay otherwise remain inherited. Baseline retains its existing reset behavior.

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

Flat inherits every Baseline reward function and parameter, including the Gaussian
tracking widths and lift schedule. Its linear and yaw tracking weights are doubled
to **2** and **1**, increasing the benefit of following commands relative to the
gait costs. Other inherited weights remain unchanged. Pure yaw does not activate
the inherited translation-gated lift. Tracking widths never narrow. Flat adds
the following experimental costs:

| Term | Weight | Definition |
| --- | ---: | --- |
| Stop joint speed | -0.10 | Mean squared joint velocity, gated after braking |
| Stop target increment | -0.05 | Mean squared `tanh(clipped action)`, before target saturation |
| Invalid distal support | -0.10 | Sum of per-finger invalid normal-load fractions |
| Long-unloaded fingers | -0.10 | Mean per-finger unloaded-time cost during commanded motion |
| Soft joint limits | -0.02 | Mean squared penetration into the outer 5% of each joint range |

Stop costs apply only to an exact zero command. They wait 0.4 s, ramp over 0.3 s,
and are multiplied by `exp(-speed_xy²/0.03² - yaw_rate²/0.15²)` so that braking
is not penalized as standing. They penalize motion rather than deviation from a
fixed pose. The increment cost also catches persistent commands against a joint
limit; the inherited action-change cost alone cannot detect constant increments.

The additional `pad_contact` sensor classifies native MuJoCo contacts in each
distal link's local frame. It accepts the pad-facing region beyond 55% of the
DIP-to-tip length or the rounded tip beyond 85%, using contact-normal alignment
with the CAD-derived pad direction or tip axis. Contacts near the DIP, on the
midsegment nail side or with a purely lateral normal do not count as valid
support. The default outer bounds are 130% of tip length and 12 mm radial
distance. All collision geometry and the inherited contact penalties stay active.

Load qualification runs at 200 Hz: 0.15 N switches loading on, 0.10 N switches
it off, and a continuous 60 ms load qualifies support. A brief tap does not reset
the unloaded timer. During commanded motion, a finger unloaded for 1.5 s begins
accumulating cost, reaching its cap after another 1 s. The cost is disabled at
stop; it does not require all five fingers to touch simultaneously or carry
equal loads. Geometry, load and timing thresholds live in the sensor configuration
and `env.gait`; each added reward can be disabled with its native weight setting.
Two opt-in Flat costs have zero weight by default. `unsupported_tip_height`
measures each tip's world height above its own settled contact height in units
of 20 mm. The same unloaded timer gates the cost, including at stop. The worst
overdue finger contributes, giving a raised tip a progressively smaller cost
as it approaches the table. The pad sensor still determines actual support.
`joint_motion` measures mean squared joint speed. Following an exact stop, the
existing grace period and ramp raise its multiplier from one to six. The term
uses the commanded stop duration even when the palm or fingers are vibrating.
These settings require training and gait evaluation.

## Training and domain randomization

Both tasks use native RSL-RL PPO: 4096 environments, 24 rollout steps per update,
5 epochs, 4 minibatches, clip 0.2, adaptive learning rate starting at 0.001,
gamma 0.99, lambda 0.95 and entropy 0.005. A default run is **13,000 updates**:
8000 before physical DR, then 5000 with physical DR. Both tasks' IMU noise and
bias are active from the start. The physical switch is at policy step 192,000
(8000 × 24), independent of the number of worlds and physics substeps.

Physical DR samples and sensor biases are held per episode and change at reset.
After the switch, each world receives physical DR and the larger Baseline gyro
bias on its next reset; gyro white noise changes immediately. There is no gradual
ramp by default. Before the switch, reset pose, model parameters, transport lag
and loads remain nominal.
The shared `apply_domain_randomization()` in
`common/randomization.py` applies the selected profile inside each task factory.

The inherited `paper` profile retains the quantified published envelopes and adds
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

The inherited `env.imu` configuration specifies uniform half-widths:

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

Flat uses exactly these inherited physical and sensor settings, with no pushes,
wrench pulses, reset-pose DR, joint sensor corruption or transport-delay DR.

Flat's critic receives 96 clean simulator observations and a 199-value privileged
block. This retains the existing 169 dynamics/controller values and adds the held
gravity-bias quaternion (4), five qualified-support flags, five contact durations,
five unloaded durations, five valid loads, five invalid loads and stop duration
(1). Native observation groups append the exact 392-value actor history, giving
687 critic inputs. No additional information reaches the actor. Value-fit
diagnostics supplement native PPO logging.

Flat retains native PPO's loss and minibatch loop. Its optimizer projects the
Gaussian scale parameters into their configured interval after each minibatch.
This prevents a parameter outside the interval from losing its gradient through
the distribution's forward clamp. The scale range remains 0.03–0.5, the initial
scale is 0.5 and entropy stays 0.005. The first training update also projects
parameters restored from an older checkpoint; loading and inference preserve
checkpoint tensors. TensorBoard reports `Loss/actor_std_min`,
`Loss/actor_std_max` and `Loss/actor_std_gradient_norm`. Baseline keeps its
existing native PPO behavior.

## Implementation

Each variant starts from a fresh `baseline_env_cfg()`. Future experiments should
leave that reference fixed and keep changes in their own task directory.

- `tasks/baseline/` defines the reference model, stance, commands, rewards and PPO.
- `tasks/flat/` contains Flat's commands, startup preload, support sensor, rewards and critic extensions.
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
Flat's support classification and added reward settings are engineering choices.

The simulator is MuJoCo/mjlab with Hand 2 assets rather than the paper's calibrated
Isaac Lab model. The inherited stiffness scale 18.7, damping scaling, filter and
speed limits have not been calibrated on this physical hand. These configurations
do not establish convergence, walking quality, payload robustness or hardware
performance; those require new training and matched evaluations.
