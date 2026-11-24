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


def test_live_session_effort_caps_and_cleanup_on_publish_failure(bundle, monkeypatch):
    import sys
    from contextlib import ExitStack
    from unittest.mock import Mock

    policy = load_policy(bundle)
    side = policy.config["hand"]
    serial = "test-serial"
    enabled_states = [
        SimpleNamespace(status_word=SimpleNamespace(ext_state=2), error_code_current=0) for _ in range(20)
    ]
    positions = [SimpleNamespace(nid=i, position=float(q)) for i, q in enumerate(policy.nominal)]
    imu = SimpleNamespace(
        header=SimpleNamespace(timestamp_us=20_000),
        linear_acceleration=SimpleNamespace(x=0, y=0, z=9.81),
        angular_velocity=SimpleNamespace(x=0, y=0, z=0),
    )

    def topic(frame):
        resource = Mock()
        subscription = Mock()

        def subscribe(callback, on_error):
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
    with pytest.raises(ConnectionError, match="publish failure"), ExitStack() as stack:
        robot = WujiHand(stack, policy, serial)
        assert not device.enable.called
        Controller([policy], robot).tick(Input("prepare"))
    np.testing.assert_allclose(device.effort_limit.return_value.set.call_args.args[0], caps)
    device.enable.assert_called_once()
    assert device.disable.call_count == 2
    publisher.close.assert_called_once()
    for sub in subscriptions:
        sub.close.assert_called_once()
    manager.disconnect_all.assert_called_once()
