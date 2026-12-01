"""Dance observation, controller transition and asynchronous profile boundaries."""

import io
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
import yaml
from mjlab.tasks.registry import load_rl_cfg
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from thing_deploy.cli import Controller, State
from thing_deploy.gamepad import CIRCLE, EVENT, HAT_X, HAT_Y, Gamepad, Input
from thing_deploy.hand import DryHand, WujiHand
from thing_deploy.policy import JOINTS, load_policy
from thing_learns_to_walk.hand_adapter import HandAdapter
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import policy_interface
from thing_learns_to_walk.scripts.export import export
from thing_learns_to_walk.tasks import TASKS


@pytest.fixture(scope="module")
def dance_bundle(tmp_path_factory, dance_reference):
    root = tmp_path_factory.mktemp("dance-export")
    (root / "motion").mkdir()
    shutil.copyfile(dance_reference, root / "motion/reference.npz")
    cfg = TASKS["WujiHand2-Dance"](num_envs=1, play=True)
    cfg.commands["motion"].motion_file = str(root / "motion/reference.npz")
    agent = load_rl_cfg("WujiHand2-Dance")
    actor = MLPModel(
        TensorDict({"actor": torch.zeros(1, 584)}, batch_size=[1]),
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
    (root / "params").mkdir()
    saved = {
        "policy_variant": "dance",
        "hand_side": "right",
        "scene": {
            "entities": {
                "robot": {
                    "spec_fn": {"state": [None, [], {"stiffness_scale": 1.0}, None]},
                    "articulation": {"actuators": [{"kp": 1.0, "kd": 0.03, "cutoff_hz": 3.0}]},
                }
            }
        },
        "commands": {"motion": {"motion_file": str(dance_reference)}},
    }
    (root / "params/env.yaml").write_text(yaml.safe_dump(saved))
    export("WujiHand2-Dance", checkpoint, root / "bundle", "left")
    return root / "bundle/config.yaml"


def test_dance_observation_history_phase_target_and_velocity(dance_bundle):
    policy = load_policy(dance_bundle)
    observations = []

    def infer(_, feed):
        observations.append(feed["observation"].copy())
        return [np.zeros((1, 20), dtype=np.float32)]

    policy.session = SimpleNamespace(run=infer)
    q = policy.prepare_target.copy()
    seed = q + 0.02
    policy.reset(seed)
    velocity = np.linspace(-0.1, 0.1, 20)
    for frame in range(policy.frames + 1):
        policy.step(q, [0, -1, 0], [0.1, 0.2, 0.3], [1, 1, 1], joint_velocities=velocity)
        assert policy.frame == (frame + 1) % policy.frames
    first = observations[0][0]
    assert first.shape == (584,)
    np.testing.assert_allclose(first[:80].reshape(4, 20), np.tile(q - policy.nominal, (4, 1)))
    np.testing.assert_allclose(first[80:160].reshape(4, 20), np.tile(velocity, (4, 1)), atol=1e-8)
    np.testing.assert_array_equal(first[184:264], np.zeros(80))
    np.testing.assert_allclose(first[264:344].reshape(4, 20), np.tile(seed - policy.nominal, (4, 1)))
    np.testing.assert_array_equal(first[344:512].reshape(4, 42)[:, :2], np.tile([0, 1], (4, 1)))
    np.testing.assert_allclose(first[524:], 0, atol=1e-8)
    np.testing.assert_array_equal(observations[-1][0, 344:512].reshape(4, 42)[-1, :2], [0, 1])
    with pytest.raises(ValueError, match="20 finite"):
        policy.step(q, [0, -1, 0], [0, 0, 0], [0, 0, 0])


def test_dance_fk_matches_actual_left_model(dance_bundle):
    policy = load_policy(dance_bundle)
    model = (
        play_env_cfg(TASKS["WujiHand2-Dance"](num_envs=1, play=True), "left")
        .scene.entities["robot"]
        .spec_fn()
        .compile()
    )
    data = mujoco.MjData(model)
    joints = [int(model.joint(name).qposadr[0]) for name in JOINTS]
    tips = [model.site(f"right_finger{finger}_tip").id for finger in range(1, 6)]
    palm = model.body("right_palm_link").id
    generator = np.random.default_rng(17)
    for _ in range(20):
        q = generator.uniform(policy.lower, policy.upper).astype(np.float32)
        data.qpos[joints] = q
        mujoco.mj_kinematics(model, data)
        actual = (data.site_xpos[tips] - data.xpos[palm]) @ data.xmat[palm].reshape(3, 3)
        np.testing.assert_allclose(policy.kinematics.positions(q), actual, atol=1e-8, rtol=0)


def test_dance_samples_match_training_functions_without_global_pose(dance_bundle):
    from thing_learns_to_walk.tasks.dance.command import DanceMotionCommand

    policy = load_policy(dance_bundle)
    cfg = play_env_cfg(TASKS["WujiHand2-Dance"](num_envs=1, play=True), "left")
    model = cfg.scene.entities["robot"].spec_fn().compile()
    actual, reference = mujoco.MjData(model), mujoco.MjData(model)
    qadr = [int(model.joint(name).qposadr[0]) for name in JOINTS]
    tips = [model.site(f"right_finger{i}_tip").id for i in range(1, 6)]
    palm = model.body("right_palm_link").id
    frame = 3
    q = policy.reference["joint_pos"][frame] + np.linspace(-0.005, 0.005, 20, dtype=np.float32)
    dq = np.linspace(-0.2, 0.2, 20, dtype=np.float32)
    actual.qpos[:3] = [0.3, -0.2, 0.4]
    actual.qpos[3:7] = np.array([0.7, 0.2, -0.3, 0.6]) / np.linalg.norm([0.7, 0.2, -0.3, 0.6])
    actual.qpos[qadr] = q
    reference.qpos[:3] = cfg.scene.entities["robot"].init_state.pos
    reference.qpos[3:7] = cfg.scene.entities["robot"].init_state.rot
    reference.qpos[qadr] = policy.reference["joint_pos"][frame]
    mujoco.mj_kinematics(model, actual)
    mujoco.mj_kinematics(model, reference)

    def tensor(value):
        return torch.as_tensor(np.array(value), dtype=torch.float32).unsqueeze(0)

    g = actual.xmat[palm].reshape(3, 3).T @ [0, 0, -1]
    omega, seed = np.array([0.1, -0.2, 0.3]), q + 0.02
    robot = SimpleNamespace(
        data=SimpleNamespace(
            joint_pos=tensor(q),
            joint_vel=tensor(dq),
            default_joint_pos=tensor(policy.nominal),
            default_joint_vel=torch.zeros(1, 20),
            projected_gravity_b=tensor(g),
            root_link_ang_vel_b=tensor(omega),
            gravity_vec_w=tensor([0, 0, -1]),
        )
    )
    command = SimpleNamespace(
        robot=robot,
        phase=torch.tensor([frame / policy.frames], dtype=torch.float32),
        joint_pos=tensor(policy.reference["joint_pos"][frame]),
        joint_vel=tensor(policy.reference["joint_vel"][frame]),
        anchor_quat_w=tensor(reference.xquat[palm]),
        anchor_pos_w=tensor(reference.xpos[palm]),
        robot_anchor_quat_w=tensor(actual.xquat[palm]),
        robot_anchor_pos_w=tensor(actual.xpos[palm]),
        robot_tip_pos_w=tensor(actual.site_xpos[tips]),
        tip_pos_w=tensor(reference.site_xpos[tips]),
    )
    # The synthetic reference's root is fixed at the baseline orientation.
    reference_gravity = reference.xmat[palm].reshape(3, 3).T @ [0, 0, -1]
    np.testing.assert_allclose(policy.reference["gravity"][frame], reference_gravity, atol=1e-7)
    env = SimpleNamespace(
        scene={"robot": robot},
        action_manager=SimpleNamespace(
            action=torch.zeros(1, 20), get_term=lambda _: SimpleNamespace(target=tensor(seed))
        ),
        command_manager=SimpleNamespace(
            get_term=lambda _: command, get_command=lambda _: DanceMotionCommand.command.fget(command)
        ),
    )
    terms = [term.func(env, **term.params) for term in cfg.observations["actor"].terms.values()]
    expected = torch.cat([term.repeat(1, 4) for term in terms], dim=-1).numpy()
    observations = []

    def infer(_, feed):
        observations.append(feed["observation"].copy())
        return [np.zeros((1, 20), dtype=np.float32)]

    policy.session = SimpleNamespace(run=infer)
    policy.reset(seed)
    policy.frame = frame
    policy.step(q, g, omega, [0, 0, 0], joint_velocities=dq)
    np.testing.assert_allclose(observations[0], expected, atol=5e-7, rtol=0)


def test_dance_raw_left_adapter_converts_all_four_history_samples():
    raw = torch.arange(584, dtype=torch.float64)[None] + 1
    converted = HandAdapter("left", 4, "dance").observations_to_policy(raw)
    for begin, end, width, signs in (
        (160, 172, 3, [1, -1, 1]),
        (172, 184, 3, [-1, 1, -1]),
        (512, 524, 3, [1, -1, 1]),
        (524, 584, 15, [1, -1, 1] * 5),
    ):
        torch.testing.assert_close(
            converted[:, begin:end].reshape(4, width), raw[:, begin:end].reshape(4, width) * torch.tensor(signs)
        )
    torch.testing.assert_close(converted[:, :160], raw[:, :160])
    torch.testing.assert_close(converted[:, 184:512], raw[:, 184:512])


@pytest.mark.parametrize("asset", ["motion.npz", "kinematics.npz"])
def test_dance_rejects_mismatched_assets_before_hardware(dance_bundle, tmp_path, asset):
    shutil.copytree(dance_bundle.parent, tmp_path / "bundle")
    with (tmp_path / "bundle" / asset).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_policy(tmp_path / "bundle/config.yaml")


def test_dpad_down_and_circle_priority():
    class Events(io.BytesIO):
        def read(self, size):
            return super().read(size) or None

    pad = Gamepad.__new__(Gamepad)
    pad.axes, pad.buttons, pad.values, pad.held = [HAT_X, HAT_Y], [CIRCLE], {}, set()
    pad.file = Events(EVENT.pack(0, 32767, 2, 1))
    assert pad.poll().event == "dance"
    pad.file = Events(EVENT.pack(0, 0, 2, 1) + EVENT.pack(0, 1, 1, 0) + EVENT.pack(0, 32767, 2, 1))
    assert pad.poll().event == "stop"


def test_three_policy_directions_preserve_hold_and_circle(dance_bundle, monkeypatch):
    from copy import copy

    dance = load_policy(dance_bundle)
    dance.session = SimpleNamespace(run=lambda *_: [np.zeros((1, 20), dtype=np.float32)])
    getup, flat = copy(dance), copy(dance)
    getup.task, flat.task = "WujiHand2-GetUp", "WujiHand2-Flat"
    getup.needs_joint_velocity = flat.needs_joint_velocity = False
    getup.requires_nominal_start = False
    for policy in (getup, flat):
        policy.gains = np.tile([1, 0.02], (20, 1))
        policy.step = lambda *_: None
    hand = DryHand(getup)
    controller = Controller([getup, flat, dance], hand)
    controller.tick(Input("prepare"))
    controller.tick(Input("run"))
    zero = hand.zero_sent
    for event, expected in (("dance", 2), ("next", 1), ("previous", 0)):
        previous = controller.output.copy()
        controller.tick(Input(event))
        for _ in range(30):
            if controller.index == expected and controller.state == State.POLICY:
                break
            controller.tick(Input())
        assert controller.index == expected and controller.state == State.POLICY
        assert hand.enabled and not hand.zero_torque_active and hand.zero_sent == zero
        assert np.max(abs(controller.output - previous)) <= 0.014001
        np.testing.assert_array_equal(hand.gains, controller.policy.gains)
    controller.tick(Input("dance"))
    controller.tick(Input("stop"))
    assert controller.state == State.ZERO_TORQUE and controller.pending_index is None


@pytest.mark.parametrize("fail_write", [False, True])
def test_profile_worker_finishes_before_shutdown_clears_gains(fail_write):
    hand = WujiHand.__new__(WujiHand)
    hand.enabled, hand.zero_torque_active, hand.imu_filter = True, False, object()
    hand.profile_future, hand.active_effort_caps = None, np.ones(20)
    entered, release, disabled = Event(), Event(), Event()
    writes = []
    hand.hand = SimpleNamespace(disable=lambda: disabled.set())
    hand.send = lambda _: None

    def set_gains(gains):
        if np.any(gains):
            entered.set()
            assert release.wait(3)
            if fail_write:
                raise RuntimeError("gain write failed")
        writes.append(np.asarray(gains).copy())

    hand._set_gains = set_gains
    policy = SimpleNamespace(gains=np.tile([1, 0.03], (20, 1)), effort=np.ones(20))
    with ThreadPoolExecutor(max_workers=1) as pool:
        hand.profile_pool = pool
        hand.begin_policy_transition(policy, np.ones(20))
        try:
            assert entered.wait(1) and not hand.policy_transition_done()
            stop = Thread(target=hand.shutdown)
            stop.start()
            assert disabled.wait(1)
        finally:
            release.set()
        stop.join(3)
        assert not stop.is_alive()
    assert not hand.enabled
    np.testing.assert_array_equal(writes[-1], np.zeros((20, 2)))
