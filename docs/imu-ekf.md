# Gravity EKF: initial tuning and live SDK visualization

Collect the [left-hand protocol](imu-policy-check.md#recording-sequence-for-calibration-and-initial-ekf-tuning)
through your existing ROS 2 bench driver and MCAP recorder. The online mini-tool
subscribes directly through **wuji-sdk**, without ROS. MCAP tuning/replay and live
viewing use the same causal `GravityEkf` implementation. No joint commands,
enable/disable, gains, limits, policy loading or training runner are involved.

## Install

```bash
UV_PROJECT_ENVIRONMENT=.venv-imu uv sync --locked --no-default-groups --group imu-view
.venv-imu/bin/walk-imu template logs/imu/session/protocol.yaml --ekf
```

The `imu` group alone supports tuning and CSV replay. `imu-view` adds the SDK,
Matplotlib and its browser backend. Add `--group dev` for tests. No ROS Python
packages are installed. The default backend serves Matplotlib at
`http://127.0.0.1:8989`; Ctrl-C stops the viewer. An existing desktop backend can
be selected, for example `--backend TkAgg` when available.

## Tune from MCAP

Fill the protocol time windows, device identity and native raw IMU convention.
Keep all `fit` actions before all `check` actions. A single `.mcap` file or a
rosbag2 directory containing split MCAP files is accepted. Header timestamps must
increase continuously without gaps above 100 ms. Record the native output rate,
normally 100 Hz, so SDK viewing uses matching sample statistics.

```bash
.venv-imu/bin/walk-imu-tune logs/imu/session/bag --topic /hand/imu \
  --protocol logs/imu/session/protocol.yaml --output logs/imu/session/ekf
```

The new output directory contains:

- `config.yaml`: sensor-to-native-left-palm calibration, sample noise estimates,
  EKF settings, device/frame/rate contract and provenance.
- `tuning.json`: four candidate scores on fit trials and independent check results.
- `report.md`: readable status and per-window errors.
- `gravity.csv`: chosen causal filter results from the first fit-rest sample
  onward. Initial stationary bootstrap rows are NaN.

The tuner uses the manufacturer's **left** `l_wrist_imu_frame` quaternion in
`assets/wuji_hand2/mjcf/left.xml` for the fixed sensor-to-native-left-palm rotation.
The walking model makes `l_wrist` the palm root, preserving this site transform.
Both accel and gyro use that rotation; manual poses and turns never replace it.
The bundle records the source model hash, body/site, position and quaternion.
The site position defines the sensor lever arm; it does not translate a gravity
or angular-velocity vector. Acceleration caused by that lever arm remains part
of the disturbance handled by the filter.

The tuner fits accelerometer bias and one isotropic gain from the gravity
magnitude across six fit poses, retaining the documented gyro rad/s scale.
Manual pose errors therefore cannot become axis-dependent accelerometer gains
or incompatible sensor frames. Signed turns check gyro units and provide a
mounting-direction diagnostic. This assumes both raw channels share sensor axes.
The original `walk-imu analyze` affine candidate remains a diagnostic comparison,
not the EKF calibration. The tuner estimates noise
covariances from initial supported rest. One-second rest block means provide a
conservative initial bias random-walk coefficient; this is a short-run estimate,
not a complete thermal or long-term instability model.

Four combinations of accelerometer disturbance noise and innovation rejection
threshold are compared. Supported constant-orientation slides constrain false
tilt during translation; static jitter and disagreement with stationary accel
(including rotation endpoint pauses) also enter scoring. Approximate cardinal
poses and requested turn angles remain diagnostics; candidate selection does
not reward filter bias that compensates a manually mis-set angle.
Only the **fit prefix** enters candidate selection. Check sensor samples
are processed after parameter selection. References use the first and last
one-second stationary margins, so annotate those pauses accurately. If an actual
pause is shorter, set `reference_margin_s` on that motion window (at least 0.1 s,
with at least five samples per margin). Both margins must contain only stationary
data; a shorter margin does not compensate for a missing pause.

`manual_checks_passed` means the declared manual references were respected.
`needs_investigation` means held-out checks failed. `inconclusive` means independent
coverage or usable constant-orientation references were missing. The configuration
is written with this status for inspection; it is not installed into `walk-deploy`
automatically. Pass it explicitly with `--imu-config` as described below.
Passing is not certification of walking performance or sub-degree accuracy.

## Replay

```bash
.venv-imu/bin/walk-imu-ekf logs/imu/session/ekf/config.yaml logs/imu/session/bag \
  --topic /hand/imu --output logs/imu/session/replay.csv
```

The CSV contains timestamps, native left gravity, raw right-actor gravity,
unbiased native angular rate, predicted tilt standard deviation, accelerometer
correction acceptance and normalized innovation squared (NIS). Processing uses
the recorded sensor rate. The deployment policy consumes its own 50 Hz history;
joint/action/command terms and observation normalization are not reconstructed.

Replay with the viewer, or save a static result without opening a GUI:

```bash
.venv-imu/bin/walk-imu-view logs/imu/session/ekf/config.yaml \
  --bag logs/imu/session/bag --topic /hand/imu
.venv-imu/bin/walk-imu-view logs/imu/session/ekf/config.yaml \
  --bag logs/imu/session/bag --topic /hand/imu --headless --output logs/imu/session/gravity.png
```

Replay is paced at real time; `--speed 2` changes display speed without changing
sensor-time integration. Headless replay runs without wall-clock delays. Outputs
must be new paths.

## Use the same EKF in deployment

The physical left-hand deployment path requires the calibrated bundle:

```bash
.venv-deploy/bin/walk-deploy logs/deploy/left/config.yaml \
  --imu-config logs/imu/session/ekf/config.yaml --serial DEVICE_SN
```

The runner validates the calibration against the exported policy before SDK
acquisition. Gyro mounting must equal the exported manufacturer rotation, and
accel may add only a positive isotropic gain in that same frame. Hand, native SDK
convention, optional serial and sensor rate are checked. Every incoming IMU packet
enters the EKF, independently of the 200 Hz command loop. Startup waits for its
stationary initialization; joint enable/disable does not reset the gravity state.
The result stays in native left palm coordinates until the ONNX actor boundary.

`--dry-run --imu-config PATH` validates this contract using mock telemetry. It
does not replay the bag or establish hardware timing or motor behavior.

## Live visualization through wuji-sdk

After bench collection, use the calibrated physical left hand with native SDK
telemetry. Rest it completely still for the initial one-second bootstrap.

```bash
.venv-imu/bin/walk-imu-view logs/imu/session/ekf/config.yaml --serial DEVICE_SN
```

The equivalent mini-script invocation is
`.venv-imu/bin/python -m thing_deploy.imu_view CONFIG.yaml --serial DEVICE_SN`.

This path has no ROS node, topic subscription, bridge or ROS runtime. The SDK
verifies device type, serial and left handedness, then subscribes only to
`hand.imu()`. Subscription errors, wrong side, stale data, processing overflow
and discontinuous timestamps are reported. Closing the viewer/Ctrl-C closes the
subscription and disconnects this process's SDK manager. It never enables or
disables joints or publishes targets.

The physical IMU must have the same units/axes as the recorded raw ROS topic;
ROS frame labels do not exist in the SDK path. `raw_imu_convention` records that
assumption. A `device_serial` supplied during tuning is enforced in live mode.
Replay and live processing check sample rate against calibration (within 20%).
Keep a configuration per physical hand/mounting/driver convention.

The blue vector is EKF gravity in **native left palm coordinates**. The dashed
orange vector is `-normalize(accel)`, showing apparent tilt induced by motion.
The right plot shows gravity components over 15 seconds. The caption reports
accelerometer correction acceptance and predicted tilt sigma. Sigma is internal
model uncertainty, not measured accuracy. Rendering can drop old display snapshots;
EKF inputs are never silently discarded. Stale input is displayed explicitly.

## Filter model and limits

The six-state EKF estimates unit downward gravity and residual gyro bias in the
same right-handed native palm frame. The sensor calibration runs before it:

```text
g_next = Exp(-(omega - bias) * dt) @ g
bias_next = bias + random_walk
specific_force = -9.80665 * g + translational_disturbance + measurement_noise
```

The implementation uses the SO(3) exponential/right Jacobian, sample-variance
gyro noise propagation, first-order bias random-walk discretization, Joseph
covariance updates and covariance projection when normalizing gravity. Initial
bias uses the explicit stationary start. Full-vector accelerometer innovation
and predicted covariance control correction: a soft NIS threshold inflates noise,
and a hard threshold rejects the update. Magnitude alone is not the rejection
test, so horizontal acceleration near a 9.81 m/s² norm can still be rejected.

Long unknown acceleration remains ambiguous with tilt. Rejecting corrections can
increase gyro drift; accepting them can cause false tilt. This is a six-state
adaptive-noise EKF, not a reproduction of Lee's external-acceleration model.
Bias components unobservable from gravity alone depend on initialization and
excitation. Representative gait/contact acceleration needs separate validation.

[Lee et al. (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3439501/) discusses
gravity-vector estimation and external acceleration;
[Kok et al. (2017)](https://arxiv.org/abs/1704.06053) covers inertial models,
initialization, noise and observability.
