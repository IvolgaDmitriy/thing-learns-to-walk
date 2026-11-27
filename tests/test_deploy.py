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

from thing_deploy.cli import Controller, State
from thing_deploy.gamepad import CIRCLE, EVENT, L1, TRIANGLE, Gamepad, Input
from thing_deploy.hand import DryHand, WujiHand
from thing_deploy.imu_calibration import G, Recording
from thing_deploy.imu_ekf import CalibratedEkf, EkfConfig, replay, validate_deployment_imu
from thing_deploy.policy import load_policy
from thing_learns_to_walk.policy import policy_interface
from thing_learns_to_walk.scripts.export import export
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
    assert not hand.enabled
    controller.tick(Input("previous"))
    controller.tick(Input("prepare"))
    for _ in range(200):
        controller.tick(Input())
    controller.tick(Input("run"))
    assert controller.state == State.POLICY and controller.index == 0
    np.testing.assert_array_equal(policies[1].target, previous_target)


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


def test_sdk_frame_reordering_imu_and_stale_data():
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
    diagnostics = [SimpleNamespace(error_code_current=0)] * 20
    h.samples = {
        "imu": (now, imu),
        "joint": (now, SimpleNamespace(joints=joints)),
        "diagnostics": (now, SimpleNamespace(joints=diagnostics)),
    }
    q, gravity, gyro = h.read()
    np.testing.assert_allclose(q, np.arange(20) * 0.01)
    np.testing.assert_allclose(gravity, [0, 0, -1])
    np.testing.assert_allclose(gyro, [1, 0, 0])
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
    device.mit_params.return_value.get.return_value = [SimpleNamespace(kp=1.0, kd=0.02)] * 20
    initial_caps = np.linspace(0.08, 0.8, 20)
    caps = np.minimum(initial_caps, policy.effort)
    device.effort_limit.return_value.get.side_effect = [initial_caps, caps]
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
    publisher.send.side_effect = ConnectionError("publish failure")
    monkeypatch.setitem(
        sys.modules,
        "wuji_sdk",
        SimpleNamespace(
            SdkManager=SimpleNamespace(instance=lambda: manager),
            JointCommand=lambda *args: args,
            WujiHand2=TestDevice,
            ControlMode=SimpleNamespace(MitV2="mit_v2"),
        ),
    )
    monkeypatch.setattr(time, "monotonic", lambda: 0.0)
    with pytest.raises(ConnectionError, match="publish failure"), ExitStack() as stack:
        robot = WujiHand(stack, policy, serial, imu_bundle)
        assert not device.enable.called
        Controller([policy], robot).tick(Input("prepare"))
    np.testing.assert_allclose(device.effort_limit.return_value.set.call_args.args[0], caps)
    device.enable.assert_called_once()
    assert device.disable.call_count == 2
    publisher.close.assert_called_once()
    for sub in subscriptions:
        sub.close.assert_called_once()
    manager.disconnect_all.assert_called_once()


@pytest.fixture(scope="module", params=["WujiHand2-Flat", "WujiHand2-GetUp"])
def left_bundle(request, tmp_path_factory):
    root = tmp_path_factory.mktemp(request.param)
    cfg = TASKS[request.param](num_envs=1, play=True)
    agent = load_rl_cfg(request.param)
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
    export(request.param, checkpoint, root / "bundle", "left")
    return root / "bundle/config.yaml"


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
