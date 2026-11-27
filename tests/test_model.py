"""Check the walking loader against the original MIT-licensed robot description."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from thing_deploy.imu_calibration import model_mounting, model_rotation
from thing_learns_to_walk.assets.wuji_hand2 import model as hand_model
from thing_learns_to_walk.tasks.baseline.locomotion import mirror_root
from thing_learns_to_walk.tasks.baseline.mdp import palm_alignment
from thing_learns_to_walk.tasks.baseline.robot import JOINT_NAMES, PALM_DOWN


@pytest.mark.parametrize("hand_side", ["right", "left"])
def test_loader_preserves_native_geometry_in_the_palm_frame(hand_side):
    native = mujoco.MjModel.from_xml_path(str(Path(hand_model.__file__).parent / f"mjcf/{hand_side}.xml"))
    walking = hand_model.load_spec(hand_side).compile()
    source, result = mujoco.MjData(native), mujoco.MjData(walking)
    mujoco.mj_forward(native, source)
    mujoco.mj_forward(walking, result)
    wrist = native.body(f"{hand_side[0]}_wrist").id
    origin, rotation = source.xpos[wrist], source.xmat[wrist].reshape(3, 3)

    def geoms(model):
        return {(model.mesh(model.geom_dataid[i]).name, int(model.geom_group[i])): i for i in range(model.ngeom)}

    original_geoms, walking_geoms = geoms(native), geoms(walking)
    assert original_geoms.keys() == walking_geoms.keys()
    assert len(original_geoms) == native.ngeom == walking.ngeom
    for key, original_id in original_geoms.items():
        current_id = walking_geoms[key]
        np.testing.assert_allclose(
            result.geom_xpos[current_id],
            (source.geom_xpos[original_id] - origin) @ rotation,
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            result.geom_xmat[current_id].reshape(3, 3),
            rotation.T @ source.geom_xmat[original_id].reshape(3, 3),
            atol=1e-12,
            rtol=0,
        )
    for field in ("mesh_vert", "jnt_range", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(walking, field), getattr(native, field))
    assert walking.body("right_mount").parentid == walking.body("right_palm_link").id
    assert walking.body("right_palm_link").parentid == 0


@pytest.mark.parametrize("hand_side", ["right", "left"])
def test_loader_keeps_policy_joint_and_sensor_names(hand_side):
    model = hand_model.load_spec(hand_side).compile()
    assert tuple(model.joint(index).name for index in range(model.njnt)) == JOINT_NAMES
    assert tuple(model.actuator(index).name for index in range(model.nu)) == tuple(
        f"{name}_actuator" for name in JOINT_NAMES
    )
    assert model.nsensordata == 0  # The floating walking model adds the IMU.
    assert model.nsite == 6
    for finger in range(1, 6):
        assert model.site(f"right_finger{finger}_tip").id >= 0


def test_left_and_right_have_equal_joint_and_motor_limits():
    left, right = (hand_model.load_spec(side).compile() for side in ("left", "right"))
    for field in (
        "body_mass",
        "jnt_range",
        "jnt_actfrcrange",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "actuator_gainprm",
        "actuator_biasprm",
        "dof_armature",
        "dof_damping",
    ):
        np.testing.assert_array_equal(getattr(left, field), getattr(right, field))


def test_left_imu_calibration_uses_the_exported_palm_frame():
    spec = hand_model.load_spec("left")
    # The relative transform must not depend on the palm pose in the world.
    spec.body("right_palm_link").quat = np.array([0.7, 0.1, -0.2, 0.4])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    palm = data.body("right_palm_link")
    imu = data.site("right_wrist_imu_frame")
    rotation = palm.xmat.reshape(3, 3)
    np.testing.assert_allclose(model_rotation(), rotation.T @ imu.xmat.reshape(3, 3), atol=1e-12)
    np.testing.assert_allclose(model_mounting()["position_m"], rotation.T @ (imu.xpos - palm.xpos), atol=1e-12)


def test_mirrored_palm_down_poses_are_both_upright():
    for side, quat in (("right", PALM_DOWN), ("left", mirror_root((0, 0, 0, *PALM_DOWN))[3:])):
        robot = SimpleNamespace(data=SimpleNamespace(root_link_quat_w=torch.tensor([quat])))
        env = SimpleNamespace(num_envs=1, device="cpu", cfg=SimpleNamespace(hand_side=side), scene={"robot": robot})
        torch.testing.assert_close(palm_alignment(env), torch.ones(1))
