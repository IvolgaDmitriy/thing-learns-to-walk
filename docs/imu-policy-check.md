# Compare the left-hand IMU with policy observations

This is a passive observation compatibility check. Use the existing driver and
recording tools; the analyzer only reads a ROS 2 MCAP bag. It never connects to
the hand or sends joint commands. Start with the left hand fully resting on the
table, fingers extended and no control commands.

The policy requires **palm-frame angular velocity in rad/s** and a **unit vector
pointing down in palm coordinates**. It does not require linear velocity,
position, height, a full orientation quaternion, or absolute yaw. The raw
accelerometer measures specific force: at rest it points opposite gravity, so
stationary gravity is `-normalize(accel_in_palm)`. During movement, gyro integration
and accelerometer correction estimate gravity. Translation/contact acceleration
can corrupt that estimate.

[Wuji's IMU reference](https://docs.wuji.tech/docs/en/wuji-hand/latest/sdk-reference/imu)
describes raw sensor-frame acceleration and angular velocity without onboard
orientation fusion. [ROS IMU conventions](https://www.ros.org/reps/rep-0145.html)
define specific force and angular velocity signs. Verify the actual driver with
the recording rather than relying on its topic or frame name.

## What you need

A table, a book or box to support the casing, a ruler, and a stopwatch are
enough. Hold and move the rigid palm/wrist casing, keeping the fingers extended.
Approximate quarter turns are sufficient to find axis/sign/unit mistakes.
Default reference uncertainties are **10 degrees for a held pose** and **15
degrees for a turn**. These are declared reference uncertainties, not measured
sensor errors. Adjust them honestly; a manual test cannot establish sub-degree
accuracy.

Use one continuous bag containing `sensor_msgs/msg/Imu` at the native rate,
ideally 100 Hz. Preserve `header.stamp`, `frame_id`, `angular_velocity` and
`linear_acceleration`. Orientation is ignored. Other topics can stay in the bag.
Split MCAP bags and MCAP chunk compression are supported. Analysis needs no
installed ROS runtime, SDK, training runner, or GPU.

## Physical axes for this repository's left palm

These are native `l_wrist` axes, called `right_palm_link` internally in the walking
model. They precede conversion to the right-trained actor. Use these physical
directions, rather than the unknown IMU axes or the walking command frame.

| Native axis | Physical direction with extended fingers |
| --- | --- |
| `+X` | Toward the thumb side |
| `-X` | Toward the little-finger side |
| `+Y` | Out of the back of the hand |
| `-Y` | Out of the palm surface |
| `-Z` | Along the fingers, away from the wrist |
| `+Z` | Toward the wrist |

The template assumes **palm surface against the table**, back of hand upward:
`up_axis: +y`, so stationary gravity is approximately `[0, -1, 0]` in native
left coordinates. If your initial hand rests on its back, use `-y` for the
initial/final table holds and level translations, and reverse the vertical
displacement signs. Label all six poses by the axis actually pointing upward.
The casing can tilt the palm frame even on a flat table; include that in the
pose uncertainty.

## Recording sequence for calibration and initial EKF tuning

Keep a short time log of starts/ends relative to the **first IMU sample**. Your
recorder's existing markers or a spoken/video log can help but are optional.
The analyzer does not guess which motion happened from the sensor itself.

Use the `--ekf` template below: **37 windows**, all `fit` trials first and all
`check` trials afterward. Only the fit prefix determines calibration and EKF
settings; check data is reserved for evaluation.

1. **Initial rest, 180 seconds.** Fully rest the hand on the table with extended
   fingers and no commands. Do not touch it. Select the final 60–120 seconds as
   `table_start` (`+y`, `use: fit`). This estimates gyro zero and records a
   stationary baseline; it does not guarantee thermal equilibrium. At least
   30 seconds of selected supported rest is required by the tuner.
2. **Five more static poses, 10–15 seconds each.** Turn the hand over (`-y`
   upward), then hold the thumb side upward (`+x`), little-finger side upward
   (`-x`), wrist end upward (`+z`), and finger direction upward (`-z`). Support
   the casing with a book/box or hold it steadily. Wait 2–3 seconds after
   repositioning and select only the central 5–8 seconds. These are `pose_*`,
   `use: fit`.
3. **Six turns, one movement per window.** Start each pair palm down, back
   upward. Include two seconds stationary before and three after each movement.
   Turn smoothly over roughly 2–3 seconds, stopping at approximately a quarter
   turn. Hold, then reverse as a **separate** window starting at that endpoint.
   These are `turn_fit_*`.

   | Pair | Positive quarter turn | Negative quarter turn |
   | --- | --- | --- |
   | `x` | Lift the finger direction toward the ceiling about the thumbward axis | Return to the original flat orientation |
   | `y` | Turn left/counterclockwise as seen from above, keeping the hand flat | Turn back clockwise |
   | `z` | Raise the thumb edge about the wristward axis | Lower that edge back to flat |

4. **Six fit translations.** Lift/lower the hand about 10 cm (`fit_lift`,
   `fit_lower`). Place it on a rigid book or board supported by the table.
   Slide the platform about 10 cm toward the fingers and back
   (`fit_slide_fingers`, `fit_slide_back`), then toward the thumb and little-finger
   sides (`fit_slide_thumb`, `fit_slide_little`). Keep it flat on the table,
   without yawing or tilting. Include two seconds of rest before and three after
   each one-way movement; use about 1–3 seconds for the movement itself.

   The four tabletop trials have `fixed_orientation: true`: the true gravity
   direction stays constant during acceleration. Their reference comes from
   the initial stationary margin, so the exact absolute pose is unnecessary.
   Keep `relative_tilt_uncertainty_deg` realistic (default 1 degree), including
   rocking/slipping. Freehand lifting is not a precise fixed-orientation
   reference. Distance is supplementary and is not used to fit the EKF.
5. **Repeat all six static poses independently** as `check_*`, `use: check`.
   Put the hand down and reposition it again. Do not reuse fit windows.
6. **Repeat the six turns** as `turn_check_*`, a little faster or slower (about
   1–2 or 4–5 seconds). These independently check direction, scale and timing.
   A nominal 90-degree turn might actually be 75–105 degrees. The analyzer
   retains the documented rad/s gyro scale and reports apparent scale separately.
   Never put outward and return motions in one turn window: they cancel.
7. **Repeat the six translations** as `check_lift`, `check_lower` and the four
   `check_slide_*` windows. Use different acceleration/speed from the fit trials,
   keeping the same pauses and supported tabletop orientation.
8. **Final rest, 60 seconds.** Return to the initial position and record
   `table_end`, `use: check`. Its residual gyro mean exposes bias changes across
   the session.

This is 37 annotated windows, usually about 12–18 minutes including repositioning.
More repetitions are useful if a result changes with how you hold the casing.

## Run the analyzer

Install the small offline environment, independently of training/deployment:

```bash
UV_PROJECT_ENVIRONMENT=.venv-imu uv sync --locked --no-default-groups --group imu
.venv-imu/bin/walk-imu template logs/imu/session/protocol.yaml --ekf
.venv-imu/bin/walk-imu inspect logs/imu/session/bag --topic /hand/imu
```

Replace `/hand/imu` with the actual topic. `bag` can be a rosbag2 directory or
one `.mcap` file. `inspect` reports sample count, rate, gaps, duration and frame.
Time zero is the first sample on the selected topic. By default, time comes
from `header.stamp`. Invalid or nonincreasing sensor time must be fixed; explicit
`--clock log` permits diagnosis with recorder time but includes delivery jitter.

Fill `start_s` and `end_s` in the generated YAML. Use nonoverlapping windows:
static windows exclude positioning; turn windows include the complete one-way
motion and stationary margins. Update nominal angles/displacements if needed.
The six fit poses and signed fit turns about all three axes are required.
Remove unrecorded check windows; incomplete validation produces `inconclusive`.
For EKF tuning all fit windows must precede all checks. The old template without
`--ekf` remains available for the original sensor/interface comparison.
Set `device_serial` if live viewing should require that physical hand.
`raw_imu_convention: wuji_sdk_native` declares that the ROS recording preserves
SDK axes, signs and SI units. Driver-side rotation/filtering/scaling must be
accounted for before using its calibration with the direct SDK viewer. A matching
frame name alone does not establish compatibility.

```yaml
- name: table_start
  kind: static
  use: fit
  start_s: 60.0
  end_s: 175.0
  up_axis: +y
  resting: true
```

```bash
.venv-imu/bin/walk-imu analyze logs/imu/session/bag --topic /hand/imu \
  --protocol logs/imu/session/protocol.yaml --output logs/imu/session/result
```

For filtering and parameter selection, continue with
[EKF tuning, replay and direct SDK visualization](imu-ekf.md). ROS 2 supplies the
bench recording; live visualization uses the Python SDK and plotting packages.

The original comparison's output directory must be new. It contains:

- `report.md`: conclusion, current/corrected comparison and limitations.
- `report.json`: per-segment errors, timing, correction candidates, training
  bounds, the complete protocol and input MCAP hashes.
- `imu.csv`: original accelerometer/gyro values at the recorded sensor rate,
  with the same elapsed-time origin as the observation file.
- `imu.csv`: the original six sensor channels and relative timestamps at the
  recorded rate, for inspecting the annotated windows.
- `observations.csv`: 50 Hz gravity/gyro values in native left palm coordinates
  and at the raw right-trained actor boundary before normalization, for both
  current and candidate paths. Joint/action/command histories are not reconstructed.

## Comparison and conclusions

The **current** path uses the native left MJCF `l_wrist_imu_frame` rotation,
SI units and the gravity filter in `thing_deploy/hand.py`. The **candidate** path
fits an accelerometer affine correction from static means, gyro bias from the
initial supported rest, and a proper gyro rotation from signed turn directions. It keeps gyro
scale at 1: approximate turns cannot precisely calibrate gain. Neither path
modifies deployment settings. Both replay the same filter on recorded samples
and select the latest value at 50 Hz. This does not reproduce live callback
losses, controller scheduling or absolute sensor latency.

Held-out poses and level translations test gravity error; held-out turns test
angular-velocity direction and gross scale. Only fully supported holds marked
`resting: true` determine gyro bias/noise acceptance: hand tremor while holding
the other poses is actual motion, not sensor noise. The default supported holds
are `table_start` and `table_end`. Translation results also show integration of
`accel - g * known_up`. Displacement and final velocity are sensitive to hand
tilt and bias; they are diagnostics, never odometry or approval criteria.

| Verdict | Interpretation |
| --- | --- |
| `usable_in_tested_conditions` | No IMU interface reason to retrain was found in these passive tests |
| `sensor_adapter_required` | Current preprocessing fails, while the candidate passes the manual checks; validate a sensor correction before considering retraining |
| `improve_estimator_or_training` | Residuals exceed the declared envelope even with reference uncertainty; improve gravity estimation and retest before considering IMU domain adaptation |
| `check_recording_and_units` | Resolve direction, scale, clock or rate problems before drawing conclusions about the policy |
| `inconclusive` | Independent check coverage is incomplete |

The template's reference envelope is the repository's **full adaptation** default:
gravity tilt about `sqrt(2) * (0.25 + 0.25) = 0.71` degrees, and gyro error up to
`0.005 + 0.005 = 0.010 rad/s` per component. Gravity's bound sums two roll/pitch
perturbations; it is an approximate total-angle envelope. The nominal gyro stage
uses `0.002 + 0.002 = 0.004 rad/s`. Replace these values with the checkpoint's
resolved corruption settings **and reached stage**, then set
`verified_for_checkpoint: true`. Tensor shape/interface metadata alone does not
establish the checkpoint's training corruption. Noise distribution, temporal
correlation and impacts also matter; these bounds are a screening reference.

With 10-degree manual pose uncertainty, a passing test cannot certify a
0.71-degree training envelope. It establishes coarse observation compatibility.
A failed test also does not prove that retraining is necessary: constant
coordinate/bias corrections or improved fusion may resolve it. Persistent
dynamic gravity errors after correction are the relevant reason to consider
training changes. Walking and contact acceleration require representative policy
tests; passive manual motion does not establish walking performance.
