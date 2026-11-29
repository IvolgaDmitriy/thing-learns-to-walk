# thing-learns-to-walk

## Project scope

This project explores learning to walk with a WujiHand 2 using mjlab,
from reinforcement learning in simulation to deployment on the real hand.

## Working conventions

- Read relevant code and documentation before changing behavior. Prefer focused
  changes and avoid unrelated refactoring or dependency updates.
- Use English for code, identifiers, comments, maintained documentation, and
  agent instructions. Preserve upstream names and terminology.
- Use the tooling and dependency versions declared by this repository. Do not
  assume an environment or commands from another project are available here.
- When importing code or assets, preserve required licenses and attribution.
  Review project-specific paths, integrations, and configuration before reuse.
- Add concrete setup and validation commands here when they exist and have been
  verified. Keep these instructions aligned with the actual repository.

## Simulation, training, and deployment

- Keep `tasks/baseline/` fixed when adding experiments. Build each variant from
  a fresh `baseline_env_cfg()` and keep its changes in its own task directory.
- Prefer mjlab's existing task, configuration, manager, and runner mechanisms
  over parallel infrastructure or task-specific training loops.
- Once introduced, use the project's supported training and playback entry
  points and configuration flow. Keep task configuration reusable across them.
- Train policies only on the right hand. Select the physical side in playback;
  keep left-hand conversion at the raw actor boundary in `hand_adapter.py`, before
  the frozen normalizer. Do not introduce separate left-training task configs.
- Keep hardware I/O separate from simulation and training. Deployment should
  consume a policy without requiring the training runner.
- Treat joint ordering, coordinate frames, units, observation and action
  ordering, normalization, action scaling, and control timing as the policy
  interface. Keep this interface consistent across training, playback, export,
  and deployment; validate compatibility when loading policies.
- Keep hardware connections and actuation out of module imports and automated
  tests. Use simulation or mocks for routine validation, and preserve configured
  motion and effort limits in hardware-facing code.
- Keep runs reproducible: retain the resolved configuration, seed, code
  revision, and checkpoint provenance with experiment outputs.

## Validation

- Run the relevant tests and checks provided by the repository. Report what was
  checked and any checks that could not be run; do not imply unperformed checks
  passed.
- For training changes, verify rollouts and actual model parameter updates.
  Successful execution, learning progress, and walking quality are separate
  outcomes and require separate evidence.
- For changes to launchers or configuration, validate through the supported
  public entry points, including affected output paths, checkpoint loading,
  enabled integrations, and cleanup.
- For GPU claims, verify the devices used by both the learning framework and
  the physics simulator. Driver visibility inside a sandbox alone does not
  establish host GPU availability. Respect the current execution permissions.
- For policy export or deployment changes, check interface compatibility and
  inference behavior in simulation or a dry run before hardware execution.
  Simulation results do not establish real hardware performance.

Verified development commands:

```bash
uv run --locked walk-list
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -m 'not gpu'
uv run --locked pytest tests/test_gpu.py
```

For deployment on Linux x86-64, keep the default training environment in
`.venv/` and install the standalone runner with
`UV_PROJECT_ENVIRONMENT=.venv-deploy uv sync --locked --no-default-groups --group deploy`.
Use `walk-export` in the training environment and `.venv-deploy/bin/walk-deploy`
for dry runs and live execution. Keep hardware acquisition out of the dry-run path.
Flat and GetUp exports support `--hand left` from right-trained checkpoints.
Live left-hand execution requires a matching `--imu-config` EKF bundle. Verify
the standalone controller with `UV_PROJECT_ENVIRONMENT=.venv-deploy uv run
--locked --no-default-groups --group deploy walk-deploy BUNDLE/config.yaml
--imu-config IMU/config.yaml --dry-run --steps 250`. Dry-run telemetry is mocked;
it does not validate physical motion or timing. GetUp starts targets from measured
joints and zero commands; Flat prepares its nominal stance. See `docs/workflows.md`.
The deployment state machine starts in `zero_torque`; D-pad selection is allowed
there and Circle returns there. Zero torque means enabled MIT V2 with zero gains,
disabled feed-forward and a zero command stream. Preparation uses separately
configured gains; active policy gains come from the compiled checkpoint model
and are bound into the export. Faults and process exit disable motors and clear gains.

For passive left-hand IMU comparison from ROS 2 MCAP recordings, use
`UV_PROJECT_ENVIRONMENT=.venv-imu uv sync --locked --no-default-groups --group imu`.
Run `.venv-imu/bin/walk-imu template logs/imu/session/protocol.yaml`, then use
`walk-imu inspect` and `walk-imu analyze` as described in `docs/imu-policy-check.md`.
The offline numerical tests run with
`.venv/bin/pytest tests/test_imu_calibration.py`; add `--group dev` to the isolated
IMU environment to run the MCAP decoding tests there as well.

For initial gravity EKF tuning, collect `walk-imu template PATH --ekf` with all
fit trials before independent checks. Use `walk-imu-tune BAG --topic TOPIC
--protocol PATH --output NEW_DIRECTORY` and `walk-imu-ekf CONFIG BAG --topic TOPIC
--output NEW.csv`. Install `--group imu-view` for `walk-imu-view CONFIG --serial
DEVICE_SN` (direct read-only SDK IMU) or `--bag BAG --topic TOPIC` replay. No ROS
runtime is needed for SDK viewing. See `docs/imu-ekf.md`; validate with
`.venv-imu/bin/pytest tests/test_imu_calibration.py tests/test_imu_ekf.py` after
installing `--group dev`. Headless figure export uses `--bag`, `--headless` and
`--output NEW.png` and never acquires hardware.

GPU tests require CUDA in both Torch and Warp and the local imported checkpoints;
they skip when those prerequisites are missing. Use `walk-train` for right-hand
training and `walk-play --hand right` or `walk-play --hand left` for playback of
the same right-trained checkpoint.

## Documentation

- Keep README.md a short entry point: purpose, essential setup and usage, and
  links to maintained documentation.
- Use `./docs/` for durable information about supported workflows, architecture,
  configuration, and interfaces. Update existing sections when behavior changes;
  do not document unimplemented features as available.
- Do not use README.md or `./docs/` for plans, task reports, investigation logs, or
  session notes. Documentation changes are needed only when reader-facing
  information changes.

## Local working materials and generated artifacts

- Use the gitignored `./.local-agent/` directory for useful plans, investigations,
  and handoffs. Keep related notes together and skip persistent notes for small
  tasks. Treat these materials as disposable, not authoritative documentation.
- Do not reference `./.local-agent/` from public documentation or copy raw working
  notes into `./docs/`.
- Keep generated runs, logs, checkpoints, datasets, and videos out of version
  control unless explicitly intended as versioned project assets. Add ignore
  rules for output locations when introducing them.
- Never commit credentials, tokens, private device settings, or machine-specific
  absolute paths. Use portable configuration and sanitized examples.
