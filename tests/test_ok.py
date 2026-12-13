"""The bundled OK policy and reference work without local training artifacts."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_rl_cfg
from tensordict import TensorDict

from thing_learns_to_walk.hand_adapter import HandAdapter
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import checkpoint_interface, policy_interface, validate_interface
from thing_learns_to_walk.tasks.dance.motion import validate_reference_kinematics
from thing_learns_to_walk.tasks.ok.env_cfg import ok_env_cfg
from thing_learns_to_walk.tasks.ok.motion import read_reference

ROOT = Path(__file__).resolve().parents[1]


def test_motion_reference_matches_bundled_checkpoint():
    cfg = ok_env_cfg(1, play=True)
    path = Path(cfg.commands["motion"].motion_file)
    checkpoint = ROOT / "checkpoints/ok/model.pt"
    assert path.samefile(checkpoint.parent / "motion/reference.npz")
    stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    validate_interface(checkpoint_interface(checkpoint, stored), policy_interface(cfg))
    robot = cfg.scene.entities["robot"]
    model = robot.spec_fn().compile()
    with np.load(path, allow_pickle=False) as archive:
        arrays = read_reference(path, archive["joint_names"], archive["body_names"], archive["joint_limits"], 0.02)
        assert len(arrays["joint_pos"]) == 501
        np.testing.assert_allclose(archive["time_s"][[0, -1]], [0, 10])
        np.testing.assert_allclose(arrays["joint_vel"][-1], 0, atol=1e-5)
        assert not bool(archive["loop"])
        assert str(archive["terminal_behavior"]) == "hold_last_frame"
        # The final thumb/index posture is the recorded ring, with relaxed
        # remaining fingers; the initial posture stays a closed support fist.
        assert arrays["joint_pos"][-1, 0] < 0.2
        assert arrays["joint_pos"][-1, 4] > 1.0
        assert (arrays["joint_pos"][-1, [8, 12, 16]] > 0.15).all()
    indexing = SimpleNamespace(
        free_joint_q_adr=torch.arange(7),
        joint_q_adr=torch.arange(7, 27),
        body_ids=torch.arange(1, model.nbody),
        site_ids=torch.arange(model.nsite),
    )
    entity = SimpleNamespace(
        indexing=indexing,
        find_sites=lambda names, preserve_order: ([model.site(name).id for name in names], list(names)),
    )
    validate_reference_kinematics(arrays, entity, model)


def test_public_ok_task_preserves_the_training_recipe_and_existing_drive_limits():
    train, play = ok_env_cfg(1), ok_env_cfg(1, play=True)
    validate_interface(policy_interface(train), policy_interface(play))
    assert load_rl_cfg("WujiHand2-OK").experiment_name == "wuji_hand2_ok"
    assert load_rl_cfg("WujiHand2-OK").max_iterations == 8000
    assert train.commands["motion"].start_fraction == 0.8
    assert train.randomization.warmup_steps == 3000 * 24
    assert train.randomization.ramp_steps == 1000 * 24
    assert train.randomization.palm_com_half_width_m == 0.025
    assert train.randomization.total_mass_range == (0.8, 1.2)
    assert train.rewards["finger_contact"].weight == -0.5
    assert train.scene.entities["robot"].spec_fn().compile().body_mass.sum() == pytest.approx(0.868)
    assert play.randomization.mode == "off"
    assert play.commands["motion"].reset_mode == "start"
    assert play_env_cfg(play, "left").hand_side == "left"


def test_bundled_actor_has_finite_cpu_inference_for_both_physical_hands():
    from rsl_rl.models import MLPModel

    checkpoint = torch.load(ROOT / "checkpoints/ok/model.pt", map_location="cpu", weights_only=False)
    cfg = load_rl_cfg("WujiHand2-OK").actor
    observations = TensorDict({"actor": torch.zeros(1, 584)}, batch_size=[1])
    actor = MLPModel(
        observations,
        {"actor": ["actor"]},
        "actor",
        20,
        hidden_dims=cfg.hidden_dims,
        activation=cfg.activation,
        obs_normalization=cfg.obs_normalization,
        distribution_cfg=cfg.distribution_cfg,
    )
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    before = {name: value.clone() for name, value in actor.state_dict().items()}
    for hand in ("right", "left"):
        adapter = HandAdapter(hand, 4, "ok")
        with torch.inference_mode():
            raw = adapter.observations_to_policy(observations["actor"])
            actions = actor(TensorDict({"actor": raw}, batch_size=[1]))
            assert actions.shape == (1, 20) and torch.isfinite(actions).all()
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
