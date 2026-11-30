"""Regression checks at the exported actor, hardware and operator boundaries."""

import io
import time
from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from mjlab.tasks.registry import load_rl_cfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from thing_deploy import cli
from thing_deploy.cli import Controller, State
from thing_deploy.gamepad import CIRCLE, EVENT, L1, TRIANGLE, Gamepad, Input
from thing_deploy.hand import DryHand, WujiHand, joint_fault_details
from thing_deploy.imu_calibration import G, Recording
from thing_deploy.imu_ekf import CalibratedEkf, EkfConfig, replay, validate_deployment_imu
from thing_deploy.policy import load_policy
from thing_learns_to_walk.policy import policy_interface
from thing_learns_to_walk.scripts.export import export, load_export_settings
from thing_learns_to_walk.tasks import TASKS


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("export")
    name = "WujiHand2-Flat"
    env = TASKS[name](num_envs=1, play=True)
    agent = load_rl_cfg(name)
    actor = MLPModel(
        TensorDict({"actor": torch.zeros(1, 392)}, batch_size=[1]),
        agent.obs_groups,
        "actor",
        20,
        hidden_dims=agent.actor.hidden_dims,
        activation=agent.actor.activation,
        obs_normalization=True,
        distribution_cfg=agent.actor.distribution_cfg.copy(),
    )
    path = root / "model.pt"
    torch.save(
        {"infos": {"policy_interface": policy_interface(env, actor)}, "actor_state_dict": actor.state_dict()}, path
    )
    export(name, path, root / "flat", "right")
    return root / "flat" / "config.yaml"


def test_policy_selection_cadence_and_restart(bundle):
    policies = [load_policy(bundle), load_policy(bundle)]
    hand = DryHand(policies[0])
    controller = Controller(policies, hand)
    controller.tick(Input("run"))
    assert hand.sent == 0
    controller.tick(Input("next"))
    assert controller.policy is policies[1]
    controller.tick(Input("prepare"))
    assert controller.state == State.PREPARE
    for _ in range(200):
        controller.tick(Input())
    assert controller.state == State.READY
    controller.tick(Input("run"))
    for _ in range(7):
        controller.tick(Input("next"))
    assert controller.steps == 2 and controller.index == 1
    assert len(policies[1].history) == 8
    previous_target = policies[1].target.copy()
    controller.tick(Input("stop"))
    assert hand.enabled and hand.zero_torque_active
    controller.tick(Input("previous"))
    controller.tick(Input("prepare"))
    for _ in range(200):
        controller.tick(Input())
    controller.tick(Input("run"))
    assert controller.state == State.POLICY and controller.index == 0
    np.testing.assert_array_equal(policies[1].target, previous_target)


def test_zero_torque_main_loop_uses_absolute_200hz_deadlines(bundle, tmp_path, monkeypatch):
    policy = load_policy(bundle)
    hand = DryHand(policy)
    clock = [0.0]
    tick_times = []
    original_tick = Controller.tick

    def tick(controller, controls):
        tick_times.append(clock[0])
        original_tick(controller, controls)
        clock[0] += 0.001  # Model processing time inside every drive tick.

    def sleep(duration):
        clock[0] += duration

    def poll():
        if len(tick_times) == 10:
            raise KeyboardInterrupt
        return Input()

    joystick = tmp_path / "joystick"
    joystick.touch()
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(cli, "load_policy", lambda _: policy)
    monkeypatch.setattr(cli, "DryHand", lambda *_: hand)
    monkeypatch.setattr(cli, "Gamepad", lambda _: SimpleNamespace(poll=poll))
    monkeypatch.setattr(Controller, "tick", tick)
    monkeypatch.setattr("sys.argv", ["walk-deploy", str(bundle), "--dry-run", "--joystick", str(joystick)])
    with pytest.raises(KeyboardInterrupt):
        cli.main()
    np.testing.assert_allclose(tick_times, np.arange(10) * 0.005, atol=1e-12)
    assert hand.zero_sent == 10 and not hand.enabled


def test_config_cannot_be_swapped_or_edited(bundle, tmp_path):
    config = yaml.safe_load(bundle.read_text())
    config["action_scale"] *= 2
    (tmp_path / "policy.onnx").symlink_to(bundle.with_name("policy.onnx"))
    manifest = tmp_path / "config.yaml"
    manifest.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="do not match"):
        load_policy(manifest)


def test_history_order_and_applied_action(bundle):
    policy = load_policy(bundle)
    observations = []

    def infer(_, feed):
        observations.append(feed["observation"][0].copy())
        return [np.full((1, 20), 5, dtype=np.float32)]

    policy.session = SimpleNamespace(run=infer)
    q = policy.nominal.copy()
    for index in range(2):
        policy.step(q + index * 0.01, [0, 0, -1], [index, 0, 0], [0, 0, 0])
    h = observations[-1]
    np.testing.assert_allclose(h[:160].reshape(8, 20)[-1], 0.01, atol=1e-6)
    assert np.all(h[:140] == 0)
    np.testing.assert_array_equal(h[184:208].reshape(8, 3)[:, 0], [0] * 7 + [1])
    assert np.all(h[208:348] == 0) and np.all(h[348:368] == 1)
    np.testing.assert_allclose(policy.target, (q + 2 * 0.06 * np.tanh(1)).clip(policy.lower, policy.upper), atol=1e-6)


@pytest.mark.parametrize("task", ["WujiHand2-Flat", "WujiHand2-GetUp"])
def test_export_restores_uniform_pd_and_flat_holding_target(task, tmp_path):
    from thing_learns_to_walk.playback import play_env_cfg

    cfg = TASKS[task](num_envs=1, play=True)
    robot = cfg.scene.entities["robot"]
    original = robot.spec_fn().compile()
    nominal = np.array(list(robot.init_state.joint_pos.values()))
    settled = np.array(cfg.events["reset"].params["reference"]["joint_pos"])
    expected = settled + original.actuator_gainprm[:, 0] * (nominal - settled) if task == "WujiHand2-Flat" else nominal
    saved = {
        "policy_variant": cfg.policy_variant,
        "hand_side": "right",
        "scene": {"entities": {"robot": {"spec_fn": {"state": [None, [], {"kp": 1.0, "kd": 0.02}, None]}}}},
        "commands": {
            name: {"limits": list(command.limits), "max_linear_speed": command.max_linear_speed}
            for name, command in cfg.commands.items()
        },
    }
    (tmp_path / "params").mkdir()
    (tmp_path / "params/env.yaml").write_text(yaml.safe_dump(saved))
    load_export_settings(tmp_path / "model.pt", cfg, load_rl_cfg(task))
    np.testing.assert_allclose(list(robot.init_state.joint_pos.values()), expected, atol=1e-12)
    for side in ("right", "left"):
        model = play_env_cfg(cfg, side).scene.entities["robot"].spec_fn().compile()
        np.testing.assert_array_equal(model.actuator_gainprm[:, 0], np.ones(20))
        np.testing.assert_array_equal(model.actuator_biasprm[:, 1], -np.ones(20))
        np.testing.assert_array_equal(model.actuator_biasprm[:, 2], np.full(20, -0.02))
        np.testing.assert_array_equal(model.actuator_forcerange, original.actuator_forcerange)


class Events(io.BytesIO):
    def read(self, size):
        return super().read(size) or None


def test_controller_initial_events_stop_priority_and_disconnect():
    pad = Gamepad.__new__(Gamepad)
    pad.buttons = [L1, TRIANGLE, CIRCLE]
    pad.axes, pad.values, pad.held = [0, 1, 3, 16], {}, set()
    pad.file = Events(EVENT.pack(0, 1, 0x81, 0) + EVENT.pack(0, 1, 0x81, 1))
    assert pad.poll() == Input()
    pad.file = Events(EVENT.pack(0, 0, 1, 1) + EVENT.pack(0, 1, 1, 1) + EVENT.pack(0, -32767, 2, 1))
    assert pad.poll() == Input("prepare", (1, 0, 0))
    pad.file = Events(EVENT.pack(0, 1, 1, 2) + EVENT.pack(0, 32767, 2, 3))
    assert pad.poll().event == "stop"
    pad.file = io.BytesIO()
    with pytest.raises(ConnectionError):
        pad.poll()


@pytest.mark.parametrize("severity", ["Warning", "Error", None])
def test_joint_warning_continues_but_errors_and_unknown_codes_stop(monkeypatch, severity):
    info = {"name": "Example", "severity": severity} if severity else None
    monkeypatch.setattr("thing_deploy.hand.joint_code_info", lambda _: info)
    details = joint_fault_details([SimpleNamespace(nid=4, error_code_current=3)])
    assert (details == "") == (severity == "Warning")
    if severity != "Warning":
        assert "nid=4 code=0x0003" in details


def test_sdk_frame_reordering_imu_and_stale_data(monkeypatch):
    h = WujiHand.__new__(WujiHand)
    h.rotation, h.gravity, h.last_imu = np.eye(3), None, None
    h.imu_filter, h.filtered_imu = None, None
    h.hand = SimpleNamespace(nid_to_joint_index=lambda nid: nid - 1)
    h.lock, h.error, h.enabled = Lock(), None, False
    now = time.monotonic()
    joints = [SimpleNamespace(nid=i + 1, position=i * 0.01) for i in reversed(range(20))]
    imu = SimpleNamespace(
        header=SimpleNamespace(timestamp_us=1000),
        linear_acceleration=SimpleNamespace(x=0, y=0, z=9.81),
        angular_velocity=SimpleNamespace(x=1.0, y=0, z=0),
    )
    diagnostics = [
        SimpleNamespace(nid=i + 1, status_word=SimpleNamespace(ext_state=2), error_code_current=0) for i in range(20)
    ]
    h.samples = {
        "imu": (now, imu),
        "joint": (now, SimpleNamespace(joints=joints)),
        "diagnostics": (now, SimpleNamespace(joints=diagnostics)),
    }
    q, gravity, gyro = h.read()
    np.testing.assert_allclose(q, np.arange(20) * 0.01)
    np.testing.assert_allclose(gravity, [0, 0, -1])
    np.testing.assert_allclose(gyro, [1, 0, 0])
    monkeypatch.setattr("thing_deploy.hand.joint_code_info", lambda _: {"name": "Example", "severity": "Error"})
    diagnostics[4].error_code_current = 0x1234
    with pytest.raises(RuntimeError, match="nid=5 code=0x1234"):
        h.read()
    monkeypatch.setattr("thing_deploy.hand.joint_code_info", lambda _: {"name": "Example", "severity": "Warning"})
    h.read()  # A known warning must allow the complete control read to continue.
    diagnostics[4].error_code_current = 0
    missing = diagnostics.pop()
    with pytest.raises(RuntimeError, match="19/20 joints"):
        h.read()
    diagnostics.append(missing)
    h.enabled = True
    diagnostics[4].status_word.ext_state = 1
    with pytest.raises(RuntimeError, match=r"NID, state\)=\[\(5, 1\)\]"):
        h.read()
    h.enabled = False
    h.samples["imu"] = (now - 2, imu)
    with pytest.raises(TimeoutError, match="Stale"):
        h.read()


def test_live_session_effort_caps_and_cleanup_on_publish_failure(left_bundle, monkeypatch):
    import sys
    from contextlib import ExitStack
    from unittest.mock import Mock

    policy = load_policy(left_bundle)
    side = policy.config["hand"]
    serial = "test-left"
    imu_bundle = deployment_imu(policy)
    rotation = np.array(policy.config["imu_to_palm"])
    acceleration = rotation.T @ [0, G, 0] + imu_bundle["calibration"]["accel_bias_raw"]
    rate = imu_bundle["calibration"]["gyro_bias_raw"]
    enabled_states = [
        SimpleNamespace(status_word=SimpleNamespace(ext_state=2), error_code_current=0) for _ in range(20)
    ]
    positions = [SimpleNamespace(nid=i, position=float(q)) for i, q in enumerate(policy.nominal)]
    imu = SimpleNamespace(
        header=SimpleNamespace(timestamp_us=20_000),
        linear_acceleration=SimpleNamespace(**dict(zip("xyz", acceleration, strict=True))),
        angular_velocity=SimpleNamespace(**dict(zip("xyz", rate, strict=True))),
    )

    def topic(frame):
        resource = Mock()
        subscription = Mock()

        def subscribe(callback, on_error):
            if frame is imu:
                for n in range(201):
                    frame.header.timestamp_us = 20_000 + n * 10_000
                    callback(frame)
            else:
                callback(frame)
            return subscription

        resource.subscribe_with_callback.side_effect = subscribe
        return resource, subscription

    class TestDevice(Mock):
        pass

    device = TestDevice()
    device.serial_number = serial
    device.handedness.return_value.get.return_value = side
    device.nid_to_joint_index.side_effect = int
    device.online_joints_count.return_value.get.return_value = 20
    device.control_mode.return_value.get.return_value = "mit_v2"
    stored_gains = np.zeros((20, 2))

    def set_gains(values):
        stored_gains[:] = values

    device.mit_params.return_value.set.side_effect = set_gains
    device.mit_params.return_value.get.side_effect = lambda: [SimpleNamespace(kp=kp, kd=kd) for kp, kd in stored_gains]
    initial_caps = np.linspace(0.08, 0.8, 20)
    caps = np.minimum(initial_caps, policy.effort)
    stored_caps = initial_caps.copy()
    device.effort_limit.return_value.get.side_effect = lambda: stored_caps.copy()

    def set_caps(values):
        stored_caps[:] = values

    device.effort_limit.return_value.set.side_effect = set_caps
    subscriptions = []
    for resource, frame in (
        (device.joint_states, SimpleNamespace(joints=positions)),
        (device.joint_diagnostics, SimpleNamespace(joints=enabled_states)),
        (device.imu, imu),
    ):
        resource.return_value, sub = topic(frame)
        subscriptions.append(sub)
    manager = Mock()
    manager.connect.return_value = device
    publisher = device.joint_command.return_value.publish.return_value

    def fail_position_publish(commands):
        if any(abs(command[0]) > 1e-8 for command in commands):
            raise ConnectionError("publish failure")

    publisher.send.side_effect = fail_position_publish
    monkeypatch.setitem(
        sys.modules,
        "wuji_sdk",
        SimpleNamespace(
            SdkManager=SimpleNamespace(instance=lambda: manager),
            JointCommand=lambda *args: args,
            WujiHand2=TestDevice,
            ControlMode=SimpleNamespace(MitV2="mit_v2"),
            FeedForwardMode=SimpleNamespace(Off=0),
        ),
    )
    monkeypatch.setattr(time, "monotonic", lambda: 0.0)
    with pytest.raises(ConnectionError, match="publish failure"), ExitStack() as stack:
        robot = WujiHand(stack, policy, serial, imu_bundle)
        assert robot.enabled and robot.zero_torque_active
        np.testing.assert_array_equal(stored_gains, np.zeros((20, 2)))
        Controller([policy], robot).tick(Input("prepare"))
    np.testing.assert_allclose(device.effort_limit.return_value.set.call_args.args[0], caps)
    device.enable.assert_called_once()
    assert device.disable.call_count == 4
    publisher.close.assert_called_once()
    for sub in subscriptions:
        sub.close.assert_called_once()
    manager.disconnect_all.assert_called_once()


@pytest.fixture(scope="module")
def left_bundles(tmp_path_factory):
    paths = {}
    for task in ("WujiHand2-Flat", "WujiHand2-GetUp"):
        root = tmp_path_factory.mktemp(task)
        cfg = TASKS[task](num_envs=1, play=True)
        agent = load_rl_cfg(task)
        actor = MLPModel(
            TensorDict({"actor": torch.zeros(1, 392)}, batch_size=[1]),
            agent.obs_groups,
            "actor",
            20,
            hidden_dims=agent.actor.hidden_dims,
            activation=agent.actor.activation,
            obs_normalization=True,
            distribution_cfg=agent.actor.distribution_cfg.copy(),
        )
        checkpoint = root / "model.pt"
        torch.save(
            {"infos": {"policy_interface": policy_interface(cfg, actor)}, "actor_state_dict": actor.state_dict()},
            checkpoint,
        )
        export(task, checkpoint, root / "bundle", "left")
        paths[task] = root / "bundle/config.yaml"
    return paths


@pytest.fixture(scope="module", params=["WujiHand2-Flat", "WujiHand2-GetUp"])
def left_bundle(request, left_bundles):
    return left_bundles[request.param]


def test_getup_to_flat_preserves_hold_filter_and_inference_phase(left_bundles, monkeypatch):
    getup, flat = (load_policy(left_bundles[name]) for name in ("WujiHand2-GetUp", "WujiHand2-Flat"))
    getup.session = SimpleNamespace(run=lambda *_: [np.full((1, 20), 0.2, dtype=np.float32)])
    observations = []

    def infer(_, feed):
        observations.append(feed["observation"].copy())
        return [np.zeros((1, 20), dtype=np.float32)]

    flat.session = SimpleNamespace(run=infer)
    hand = DryHand(getup)
    hand.q = (getup.nominal - 0.1).clip(getup.lower, getup.upper)
    controller = Controller([getup, flat], hand)
    controller.tick(Input("prepare"))
    controller.tick(Input("run"))
    gains, zero_sent = hand.gains.copy(), hand.zero_sent
    with monkeypatch.context() as patch:
        for name in ("disable", "enable", "zero_torque", "activate_policy"):
            patch.setattr(hand, name, lambda *_: pytest.fail("Handoff changed motor enable or gain state"))
        for controls in (Input("next"), Input(), Input()):
            controller.tick(controls)
            assert controller.index == 0 and controller.steps == 1
        assert controller.phase == 0 and controller.pending_index == 1
        previous = controller.output.copy()
        hand.q = (previous - 0.04).clip(flat.lower, flat.upper)
        controller.tick(Input())
        assert controller.index == 1 and controller.state == State.POLICY and controller.steps == 2
        assert hand.enabled and not hand.zero_torque_active and hand.zero_sent == zero_sent
        np.testing.assert_array_equal(hand.gains, gains)
        alpha = 1 - np.exp(-2 * np.pi * flat.config["cutoff_hz"] * flat.config["drive_period_s"])
        limit = flat.speed * flat.config["drive_period_s"]
        np.testing.assert_allclose(
            controller.output, previous + np.clip(alpha * (flat.nominal - previous), -limit, limit)
        )
        np.testing.assert_array_equal(observations[0][0, 208:368], np.zeros(160))
        np.testing.assert_array_equal(flat.target, flat.nominal)
    controller.tick(Input("stop"))
    assert controller.state == State.ZERO_TORQUE


def test_circle_cancels_pending_getup_to_flat(left_bundles):
    getup, flat = (load_policy(left_bundles[name]) for name in ("WujiHand2-GetUp", "WujiHand2-Flat"))
    hand = DryHand(getup)
    controller = Controller([getup, flat], hand)
    controller.tick(Input("prepare"))
    controller.tick(Input("run"))
    controller.tick(Input("next"))
    assert controller.pending_index == 1
    controller.tick(Input("stop"))
    assert controller.pending_index is None and controller.index == 0
    assert controller.state == State.ZERO_TORQUE and len(flat.history) == 0


def deployment_imu(policy):
    from dataclasses import asdict

    rotation = policy.config["imu_to_palm"]
    return {
        "schema_version": 1,
        "hand": "left",
        "frame": "native_left_palm",
        "sensor_frame_id": "l_wrist_imu_frame",
        "sensor_convention": "wuji_sdk_native",
        "sample_rate_hz": 100.0,
        "device_serial": "test-left",
        "calibration": {
            "accel_matrix": rotation,
            "gyro_rotation": rotation,
            "accel_bias_raw": [0.1, -0.05, 0.03],
            "gyro_bias_raw": [0.01, -0.02, 0.005],
        },
        "ekf": asdict(EkfConfig((np.eye(3) * 0.001**2).tolist(), (np.eye(3) * 0.01**2).tolist())),
    }


def test_left_deployment_filter_processes_every_packet_like_replay(left_bundle):
    from collections import deque

    policy = load_policy(left_bundle)
    bundle = deployment_imu(policy)
    validate_deployment_imu(bundle, policy.config, "test-left")
    rotation = np.array(policy.config["imu_to_palm"])
    time_s = np.arange(301) * 0.01
    accel = np.tile([0, G, 0], (len(time_s), 1))
    accel[(time_s > 1.5) & (time_s < 2.5), 0] = 2
    accel = accel @ rotation + bundle["calibration"]["accel_bias_raw"]
    gyro = np.tile(bundle["calibration"]["gyro_bias_raw"], (len(time_s), 1))
    recording = Recording(
        time_s,
        accel,
        gyro,
        {
            "clock": "header",
            "frame_id": "l_wrist_imu_frame",
            "nonincreasing_timestamps": 0,
            "max_gap_s": 0.01,
            "median_rate_hz": 100.0,
        },
    )
    expected = replay(recording, bundle)
    hand = WujiHand.__new__(WujiHand)
    hand.lock, hand.error, hand.enabled = Lock(), None, False
    hand.imu_filter, hand.filtered_imu = CalibratedEkf(bundle), None
    hand.imu_origin_us = hand.previous_imu_us = None
    hand.imu_periods, hand.samples = deque(maxlen=100), {}
    hand.hand = SimpleNamespace(nid_to_joint_index=lambda nid: nid - 1, disable=lambda: None)
    for n, timestamp in enumerate(time_s):
        hand.receive(
            "imu",
            SimpleNamespace(
                header=SimpleNamespace(timestamp_us=round(timestamp * 1e6) + 1),
                linear_acceleration=SimpleNamespace(**dict(zip("xyz", accel[n], strict=True))),
                angular_velocity=SimpleNamespace(**dict(zip("xyz", gyro[n], strict=True))),
            ),
        )
    hand.receive(
        "joint",
        SimpleNamespace(
            joints=[SimpleNamespace(nid=i + 1, position=float(q)) for i, q in reversed(list(enumerate(policy.nominal)))]
        ),
    )
    hand.receive("diagnostics", SimpleNamespace(joints=[SimpleNamespace(error_code_current=0)] * 20))
    positions, gravity, omega = hand.read()
    np.testing.assert_allclose(positions, policy.nominal)
    np.testing.assert_allclose(gravity, expected[-1, 1:4], atol=1e-12)
    np.testing.assert_allclose(omega, expected[-1, 7:10], atol=1e-12)
    before = hand.imu_filter.ekf.gravity.copy()
    hand.disable()
    np.testing.assert_array_equal(hand.imu_filter.ekf.gravity, before)
    hand.receive(
        "imu",
        SimpleNamespace(
            header=SimpleNamespace(timestamp_us=3_200_001),
            linear_acceleration=SimpleNamespace(x=0, y=G, z=0),
            angular_velocity=SimpleNamespace(x=0, y=0, z=0),
        ),
    )
    with pytest.raises(ConnectionError, match="Discontinuous"):
        hand.read()


def test_getup_starts_and_restarts_from_measured_pose(left_bundle):
    policy = load_policy(left_bundle)
    if policy.requires_nominal_start:
        return
    hand = DryHand(policy)
    start = hand.q.copy()
    assert np.max(abs(start - policy.nominal)) > 0.12
    controller = Controller([policy], hand)
    controller.tick(Input("prepare"))
    assert controller.state == State.READY
    np.testing.assert_array_equal(hand.q, start)
    seen = []

    def infer(_, feed):
        seen.append(feed["observation"])
        return [np.zeros((1, 20), dtype=np.float32)]

    policy.session = SimpleNamespace(run=infer)
    controller.tick(Input("run", (1, 1, 1)))
    np.testing.assert_array_equal(policy.target, start)
    np.testing.assert_array_equal(seen[-1][0, 368:], np.zeros(24))
    controller.tick(Input("stop"))
    hand.q = (start + 0.02).clip(policy.lower, policy.upper)
    controller.tick(Input("prepare"))
    controller.tick(Input("run"))
    np.testing.assert_array_equal(policy.target, hand.q)
    assert len(policy.history) == 8


@pytest.mark.parametrize("failure", ["mount", "accel_frame", "side", "serial", "convention", "rate"])
def test_imu_contract_is_checked_before_sdk_connection(left_bundle, failure):
    policy = load_policy(left_bundle)
    bundle = deployment_imu(policy)
    if failure == "mount":
        bundle["calibration"]["gyro_rotation"] = np.eye(3).tolist()
    elif failure == "accel_frame":
        bundle["calibration"]["accel_matrix"] = np.eye(3).tolist()
    elif failure == "side":
        policy.config["hand"] = "right"
    elif failure == "serial":
        bundle["device_serial"] = "different"
    elif failure == "convention":
        bundle["sensor_convention"] = "rotated_ros"
    else:
        bundle["sample_rate_hz"] = 25
    with pytest.raises(ValueError):
        validate_deployment_imu(bundle, policy.config, "test-left")


def test_zero_torque_prepare_policy_and_circle_use_distinct_gains(left_bundle):
    policy = load_policy(left_bundle)
    hand = DryHand(policy, (1.0, 0.05))
    controller = Controller([policy, policy], hand)
    assert controller.state == State.ZERO_TORQUE
    np.testing.assert_array_equal(hand.gains, np.zeros((20, 2)))
    initial = hand.q.copy()
    controller.tick(Input("next"))
    assert controller.index == 1 and hand.sent == 0
    np.testing.assert_array_equal(hand.q, initial)
    controller.tick(Input("prepare"))
    np.testing.assert_allclose(hand.gains, np.tile([1.0, 0.05], (20, 1)))
    for _ in range(1000):
        if controller.state == State.READY:
            break
        controller.tick(Input())
    assert controller.state == State.READY
    controller.tick(Input("run"))
    np.testing.assert_array_equal(hand.gains, policy.gains)
    assert controller.state == State.POLICY
    selected = controller.index
    controller.tick(Input("next"))
    assert controller.index == selected
    steps = controller.steps
    controller.tick(Input("stop"))
    assert controller.state == State.ZERO_TORQUE and hand.enabled and hand.zero_torque_active
    np.testing.assert_array_equal(hand.gains, np.zeros((20, 2)))
    controller.tick(Input("stop"))
    assert controller.steps == steps


def mock_gain_transport(policy, monkeypatch):
    import sys
    from unittest.mock import Mock

    monkeypatch.setitem(
        sys.modules,
        "wuji_sdk",
        SimpleNamespace(ControlMode=SimpleNamespace(MitV2=5), FeedForwardMode=SimpleNamespace(Off=0)),
    )
    h = WujiHand.__new__(WujiHand)
    h.hand, h.publisher = Mock(), Mock()
    h.command = lambda *values: values
    h.enabled, h.zero_torque_active = True, False
    h.imu_filter = object()
    h.prepare_gains = np.tile([1.0, 0.05], (20, 1))
    h.lock = Lock()
    h.samples = {
        "diagnostics": (
            time.monotonic(),
            SimpleNamespace(
                joints=[SimpleNamespace(status_word=SimpleNamespace(ext_state=2), error_code_current=0)] * 20
            ),
        )
    }
    h.read = lambda: (policy.nominal.copy(), np.array([0, -1, 0]), np.zeros(3))
    h.hand.enable.side_effect = lambda: h.samples.__setitem__(
        "diagnostics", (time.monotonic(), h.samples["diagnostics"][1])
    )
    h.hand.online_joints_count.return_value.get.return_value = 20
    h.hand.control_mode.return_value.get.return_value = 5
    actual_gains = policy.gains.copy()
    h.hand.mit_params.return_value.set.side_effect = lambda values: actual_gains.__setitem__(slice(None), values)
    h.hand.mit_params.return_value.get.side_effect = lambda: [SimpleNamespace(kp=kp, kd=kd) for kp, kd in actual_gains]
    h.hand.effort_limit.return_value.get.return_value = policy.effort.copy()
    commands = []

    def send(values):
        commands.append((np.array(values), actual_gains.copy()))
        if np.all(np.array(values)[:, 0] == 0):
            np.testing.assert_array_equal(actual_gains, np.zeros((20, 2)))

    h.publisher.send.side_effect = send
    return h, commands


def test_sdk_clears_gains_before_zero_and_restores_exported_gains(left_bundle, monkeypatch):
    policy = load_policy(left_bundle)
    h, commands = mock_gain_transport(policy, monkeypatch)
    h.zero_torque()
    assert h.enabled and h.zero_torque_active
    np.testing.assert_array_equal(commands[-1][0], np.zeros((20, 3)))
    h.hand.set_constant.assert_called_with(0)
    h.hand.set_position_table.assert_called_with(False)
    h.enable(policy)
    np.testing.assert_allclose(commands[-1][1], np.tile([1, 0.05], (20, 1)))
    h.activate_policy(policy, policy.nominal)
    # The measured-pose seed is still sent with preparation gains.
    np.testing.assert_allclose(commands[-1][1], np.tile([1, 0.05], (20, 1)))
    h.send(policy.nominal)
    np.testing.assert_array_equal(commands[-1][1], policy.gains)
    h.zero_torque()
    np.testing.assert_array_equal(commands[-1][0], np.zeros((20, 3)))
    assert h.enabled and h.zero_torque_active


def test_failed_zero_gain_readback_never_publishes_or_enables(left_bundle, monkeypatch):
    policy = load_policy(left_bundle)
    h, _ = mock_gain_transport(policy, monkeypatch)
    h.hand.mit_params.return_value.get.side_effect = None
    h.hand.mit_params.return_value.get.return_value = [SimpleNamespace(kp=1, kd=0.05)] * 20
    with pytest.raises(RuntimeError, match="readback differs"):
        h.zero_torque()
    assert not h.enabled and not h.zero_torque_active
    h.publisher.send.assert_not_called()
    h.hand.enable.assert_not_called()
