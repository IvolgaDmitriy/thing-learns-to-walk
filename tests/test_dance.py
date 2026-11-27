"""Check geometry, loop continuity and the motion-tracking dataset interface."""

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.tracking.mdp.commands import MotionLoader

from thing_learns_to_walk.assets.wuji_hand2.model import load_spec
from thing_learns_to_walk.dance import kinematics
from thing_learns_to_walk.dance.kinematics import GESTURE_FINGERS, SUPPORT_FINGERS, DanceConfig, generate_reference


@pytest.fixture(scope="module")
def dance():
    return generate_reference()


@pytest.fixture(scope="module")
def stage_two():
    return generate_reference(DanceConfig(stage=2))


def test_dance_retains_asset_limits_and_only_uses_kinematics(monkeypatch):
    def forbid_step(*args, **kwargs):
        raise AssertionError("Reference generation must not advance dynamics")

    monkeypatch.setattr(mujoco, "mj_step", forbid_step)
    model, reference, _ = generate_reference(DanceConfig(duration=4, fps=10, amplitude=0))
    native = load_spec("right").compile()
    for field in ("jnt_range", "jnt_actfrcrange"):
        np.testing.assert_array_equal(getattr(model, field)[1:], getattr(native, field))
    for field in ("actuator_ctrlrange", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(model, field), getattr(native, field))
    np.testing.assert_allclose(reference["joint_vel"], 0, atol=1e-8)
    np.testing.assert_allclose(reference["body_ang_vel_w"], 0, atol=1e-8)


def test_tripod_is_geometrically_supported_and_gestures_move(dance):
    _, reference, report = dance
    assert tuple(reference["support_finger_indices"]) == SUPPORT_FINGERS == (0, 2, 4)
    assert GESTURE_FINGERS == (1, 3)
    assert report["joint_limit_violation_rad"] == 0
    assert report["max_support_error_m"] < 1e-5
    assert report["min_floor_clearance_m"] > -1e-5
    assert report["max_self_penetration_m"] < 1e-5
    assert report["min_com_support_margin_m"] > 0
    assert report["max_joint_speed_rad_s"] < 2.5
    assert min(report["gesture_tip_z_range_m"]) > 0.09
    assert max(report["support_surface_xy_range_m"]) < 0.002
    np.testing.assert_allclose(reference["qpos"][0], reference["qpos"][-1], atol=1e-6)
    np.testing.assert_allclose(reference["joint_vel"][0], reference["joint_vel"][-1], atol=1e-10)
    np.testing.assert_allclose(reference["body_ang_vel_w"][0], reference["body_ang_vel_w"][-1], atol=1e-10)


def test_reference_matches_fk_and_mjlab_motion_loader(dance, tmp_path):
    model, reference, _ = dance
    path = tmp_path / "reference.npz"
    np.savez_compressed(path, **reference)
    names = ["right_palm_link", "right_finger2_link4", "right_finger4_link4"]
    indexes = torch.tensor([list(reference["body_names"]).index(name) for name in names])
    motion = MotionLoader(str(path), indexes, device="cpu")
    assert motion.joint_pos.shape == (1201, 20)
    assert motion.body_pos_w.shape == (1201, 3, 3)
    np.testing.assert_allclose(motion.body_pos_w.numpy(), reference["body_pos_w"][:, indexes], atol=1e-7)
    np.testing.assert_allclose(motion.body_quat_w.numpy(), reference["body_quat_w"][:, indexes], atol=1e-7)
    data = mujoco.MjData(model)
    frame = 790  # A moving frame in the fan-sway phrase.
    data.qpos[:] = reference["qpos"][frame]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(reference["body_pos_w"][frame], data.xpos[1:], atol=1e-12)
    dt = 1 / int(reference["fps"])
    np.testing.assert_allclose(
        reference["body_lin_vel_w"][frame],
        (reference["body_pos_w"][frame + 1] - reference["body_pos_w"][frame - 1]) / (2 * dt),
        atol=1e-12,
    )
    for field in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        assert np.isfinite(reference[field]).all()


def test_stage_two_moves_the_body_and_supports_more_while_retaining_contacts(dance, stage_two):
    _, _, first = dance
    _, reference, second = stage_two
    assert second["max_palm_tilt_deg"] > 4 * first["max_palm_tilt_deg"]
    assert second["root_height_range_m"] > 3 * first["root_height_range_m"]
    assert np.mean(second["support_joint_range_rad"]) > 3 * np.mean(first["support_joint_range_rad"])
    assert second["joint_limit_violation_rad"] == 0
    assert second["max_joint_speed_rad_s"] < 2.5
    assert second["max_support_error_m"] < 2e-4
    assert second["max_self_penetration_m"] < 1e-5
    assert second["min_floor_clearance_m"] > -2e-5
    assert np.abs(reference["support_surface_w"][:, :, 2]).max() < 1e-5
    np.testing.assert_array_equal(reference["qpos"][-1], reference["qpos"][0])
    np.testing.assert_allclose(reference["qpos"][-2], reference["qpos"][0], atol=1e-4)
    assert np.abs(np.diff(reference["joint_pos"], axis=0) * int(reference["fps"])).max() < 2.5


def test_stage_two_com_stays_inside_the_actual_contact_polygon(stage_two):
    model, reference, report = stage_two
    triangle = reference["support_surface_w"][:, :, :2]
    com = reference["com_pos_w"][:, :2]
    edges = np.roll(triangle, -1, axis=1) - triangle
    relative = com[:, None] - triangle
    crosses = edges[:, :, 0] * relative[:, :, 1] - edges[:, :, 1] * relative[:, :, 0]
    assert ((crosses > 0).all(axis=1) | (crosses < 0).all(axis=1)).all()
    distance = np.abs(crosses) / np.linalg.norm(edges, axis=-1)
    assert distance.min() >= report["required_com_support_margin_m"] == 0.005
    np.testing.assert_allclose(distance.min(axis=1), reference["com_support_margin_m"], atol=1e-12)
    frame = int(reference["com_support_margin_m"].argmin())
    data = mujoco.MjData(model)
    data.qpos[:] = reference["qpos"][frame]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.subtree_com[1], reference["com_pos_w"][frame], atol=1e-12)


def test_stage_two_rejects_a_com_projection_outside_the_tripod(monkeypatch):
    model = kinematics.build_model()
    model.body_ipos[model.body("right_palm_link").id, 0] += 0.5
    monkeypatch.setattr(kinematics, "build_model", lambda: model)
    # Preserve valid floor geometry to isolate the final COM check from IK.
    monkeypatch.setattr(kinematics.SupportIK, "solve_tripod", lambda *args: np.zeros(3))
    with pytest.raises(RuntimeError, match="COM support margin"):
        generate_reference(DanceConfig(stage=2, duration=4, fps=10, amplitude=0))


@pytest.mark.parametrize(
    "values",
    [{"duration": float("nan")}, {"duration": 3}, {"fps": 0}, {"amplitude": 1.1}, {"root_height": 1}, {"stage": 3}],
)
def test_invalid_dance_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        DanceConfig(**values).validate()
