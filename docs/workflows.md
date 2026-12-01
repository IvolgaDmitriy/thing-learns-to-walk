# Train, play and evaluate

## Install and train

On Linux x86-64, install uv 0.11.3 or newer and use a driver compatible with
both Torch (CUDA 12.8) and Warp (CUDA 13.4). Run from the repository root:

```bash
uv sync --locked
source .venv/bin/activate
walk-list
walk-train WujiHand2-Flat
```

Choose `WujiHand2-Baseline` for the paper task. All tasks default to seed 42.
Use `--agent.seed` to repeat a run with a different initialization and command
sequence. Use `--env.scene.num-envs` to adjust the batch size for available memory.

Runs are saved under `logs/rsl_rl/wuji_hand2_velocity_<variant>/<timestamp>/`.
Each contains `model_*.pt` checkpoints, TensorBoard events, the resolved
configuration in `params/`, and the code revision and seed in `provenance.json`.
To continue a compatible run, supply `--agent.initial-checkpoint PATH`.
On continuation, `--agent.max-iterations` counts additional updates.

## Play a checkpoint

```bash
walk-play WujiHand2-Flat --checkpoint path/to/model.pt
```

Open the Viser viewer on port 8080. The joysticks hold the last command after
release. Center both to stop. Forward ports 8080 and 8081 for remote playback.
Use `--hand left` to run the right-trained policy on the simulated left hand.
Add `--heading-hold` for external yaw correction during translation.

For a six-second headless recording at a commanded forward speed of 0.04 m/s:

```bash
MUJOCO_GL=egl walk-play WujiHand2-Flat --checkpoint path/to/model.pt \
  --viewer none --steps 300 --command 0.04 0 0 --video logs/videos/flat
```

## Evaluate walking

```bash
walk-evaluate WujiHand2-Flat --checkpoint path/to/model.pt \
  --num-envs-per-command 8 --seconds 30 --speed 0.04 --yaw-rate 0.3 \
  --seed 43 --gait-trace --output logs/evaluation/flat
```

The evaluator tests stops, translations and turns. Each world contributes its
first episode. Use `--randomization-level 1` for the full training range. For
comparisons, keep commands, seed, duration and heading hold consistent.

- **Travel.** Inspect the world paths in `trajectories.npz`. In
  `evaluation.json`, `sustained_translation_by_env` checks whether the palm
  and successive finger landings advance in each five-second window. Use
  trials of at least 11 seconds.
- **Steering.** `max_cross_track_m_by_env` measures drift from the original line.
  `max_abs_heading_change_deg_by_env` includes turns through a full revolution.
- **Finger motion.** `clear_swing_steps_per_finger_by_env` counts transfers
  with at least 60 ms airborne, 3 mm of lift, 5 mm of horizontal travel and load
  before and after. Finger order runs from thumb to little finger. Use the
  joint-velocity traces at zero command to inspect tremor.

## Recover the standing pose

```bash
walk-train WujiHand2-GetUp
walk-play WujiHand2-GetUp --checkpoint path/to/model.pt
walk-evaluate WujiHand2-GetUp --checkpoint path/to/model.pt \
  --num-trials 64 --seconds 20 --seed 43 --output logs/evaluation/get_up
```

Playback starts from a new pose on each reset. In `evaluation.json`,
`first_held_stand_s` records when each trial first completed the required hold.
A null value means the trial never reached it. Compare `success_fraction` with
`standing_at_end_fraction` to see how often the hand retained its stance.
`inter_finger_contact_fraction_by_env` gives the fraction of physics substeps in
which any two fingers touched in each trial.

<a id="export-and-deploy-flat"></a>

## Export and deploy Flat and GetUp

Training and deployment share the root lockfile. The default training and
development groups install into `.venv`. On a Linux x86-64 deployment laptop,
install the CPU runner and Wuji SDK into their own environment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-deploy uv sync --locked --no-default-groups --group deploy
```

On the training machine, export a Flat or GetUp checkpoint to a new directory. Keep
the run's `params/` next to the checkpoint to use its resolved actor and
command settings. A standalone checkpoint uses the task defaults and must
pass the same interface check as playback.

```bash
uv run --locked walk-export WujiHand2-Flat --checkpoint path/to/model.pt --output logs/deploy/flat
uv run --locked walk-export WujiHand2-GetUp --checkpoint path/to/getup.pt --output logs/deploy/getup
uv run --locked walk-export WujiHand2-Dance --checkpoint path/to/dance.pt --output logs/deploy/dance --hand left
.venv-deploy/bin/walk-deploy logs/deploy/flat/config.yaml --dry-run --steps 250
```

Copy `policy.onnx` and `config.yaml` together to the deployment laptop. The
ONNX takes the native raw history, applies side conversion and frozen
normalization, and returns the deterministic actor output. For a physical
left hand, export the **right-trained** checkpoint with `--hand left`.
Export compares ONNX Runtime and PyTorch outputs before publishing the pair.
The manifest also binds per-joint nominal PD gains from the compiled checkpoint
model: `policy_kp_nm_per_rad` and `policy_kd_nm_s_per_rad`. These include model
stiffness/damping scaling once, before episode randomization. Re-export older
bundles that do not contain these gains.

Dance bundles additionally contain checksum-bound `motion.npz` and
`kinematics.npz`; copy the entire directory. The export uses the run's archived
`motion/reference.npz` and validates it against the checkpoint. Dance consumes
584 raw values (nine terms, four history samples), including measured joint
velocity and palm-local fingertip errors. Its NumPy FK uses hinge transforms
exported from the selected physical MJCF; runtime needs no simulator or global
palm position. The 24-second reference wraps without resetting the controller.

The scripted dry run walks through zero_torque, prepare, ready and policy states.
Its mock hand follows sent targets immediately. To exercise the same controls
with a real DualShock 4 and a mock hand, connect the gamepad by USB or Bluetooth:

```bash
.venv-deploy/bin/walk-deploy logs/deploy/flat/config.yaml --dry-run --joystick /dev/input/js0
```

For a physical left hand, pass its calibrated [gravity EKF bundle](imu-ekf.md)
with `--imu-config`. Its hand, serial (when recorded), SDK convention, sensor rate
and manufacturer sensor-to-palm rotation must match every exported policy slot.
The CLI checks this before acquiring the joystick or SDK. A dry run with this
option validates the contract while continuing to use mock telemetry; it does
not replay IMU measurements.

For live control, connect the powered Wuji Hand 2 over Ethernet. The SDK
requires firmware supporting MIT V2 (3.1.0+). Start with a stationary palm
and commissioned physical-unit gains and effort limits. Use the serial
number of the physical hand matching the export:

```bash
.venv-deploy/bin/walk-deploy logs/deploy/flat/config.yaml logs/deploy/getup/config.yaml \
  --imu-config logs/imu/session/ekf/config.yaml --serial DEVICE_SN --joystick /dev/input/js0
```

| Input | Effect |
| --- | --- |
| D-pad left / right / down | Select GetUp / Flat / Dance; active policies switch while preserving holding torque |
| Hold L1 and press Triangle | Use preparation gains; Flat approaches nominal pose, GetUp holds measured pose |
| Hold R1 and press Cross in ready | Start the selected policy with fresh history and targets |
| Left stick up / left, right stick left | Forward / left translation, counterclockwise yaw in the stance frame |
| Circle | Stop the policy and return to zero_torque |
| Ctrl-C | Disable joints, clear gains, close SDK resources and exit |

Pass the GetUp, Flat and optional Dance YAML paths for the same hand. In
zero_torque the arrows only select a policy; use the preparation/run chords to
start. During active control, arrows switch to the requested loaded policy at
an inference boundary. The terminal prints the active slot and state. The policy integrates one
action every 20 ms. The 200 Hz publisher filters targets at the exported
cutoff and bounds joint speed and position. Physical transport supplies its
own delay. MIT V2 caps each device effort limit at the exported model limit.
The runner checks gain and effort-limit readback.
Known joint codes classified as `Warning` by the installed SDK do not interrupt
control. Error codes and unrecognized codes stop execution; diagnostics identify
the affected NID and code. Missing joints, loss of the enabled state and stale
telemetry also stop execution.

Startup enters **zero_torque**: motors are enabled with `kp=kd=0`, and zero
position/velocity/effort commands stream at 200 Hz. Constant, velocity-table
and position-table feed-forward are disabled. This differs from disabled motors.
The transition first disables the motors, confirms MIT V2 and zero gain readback,
then publishes zeros and enables. A gain/FF setup failure leaves the motors off.

Preparation and ready use `--prepare-kp 1.0 --prepare-kd 0.05` by default
(N·m/rad and N·m·s/rad). Starting policy control seeds the current measured pose,
loads the selected policy's exported training gains and checks readback. The
output filter starts from that measured pose to avoid a stiffness-switch jump.
Circle clears gains before any zero-position command and returns to zero_torque.
Shutdown disables the motors and clears gains. Feed-forward remains disabled in
all three gain profiles. Run one process that publishes joint commands; stop
other bench controllers before live deployment.

GetUp starts its accumulated position targets from measured joints, matching
`RecoveryAction.reset`, and supplies zero commands regardless of joystick sticks.
Flat starts from its nominal stance; standalone Dance prepares the first reference
pose. Each start clears observation history and last actions. Active transitions
retain the 200 Hz output filter and existing holding target. If gains differ,
the runner enters `switch`, keeps publishing that target, and verifies the new
profile in a worker before starting the destination actor. Circle first disables
motors, drains any pending gain write, clears gains and enters zero_torque.
Transitions require matching physical frames, timing, filter and joint limits.
No automatic recovery handoff is implemented. Zero_torque does not hold a standing pose.

The left SDK path processes every IMU callback through the same calibrated EKF
used by replay and viewing. Startup requires at least one second of stationary
data. Gravity and unbiased omega stay in native left palm coordinates until the
ONNX applies `HandAdapter` before its frozen normalizer. Enabling/disabling joints
does not reinitialize the estimator during motion. The manufacturer rotation
is fixed; the initial table pose is not forced to an ideal gravity direction.
The existing right-hand path without an EKF bundle retains its complementary filter.
Check your hand revision with the [passive MCAP check](imu-policy-check.md).
Telemetry older than 50 ms, timestamp/rate errors, joint faults or a disconnected
joystick end the live loop, disable the hand and clear gains.
[Wuji Hand 2 SDK examples](https://github.com/wuji-technology/wuji-sdk/tree/v2026.11.23/examples/python/wuji_hand_2)
and the [IMU reference](https://docs.wuji.tech/docs/en/wuji-hand/latest/sdk-reference/imu)
describe the device interfaces used here.
