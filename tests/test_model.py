"""Check the walking loader against the original MIT-licensed robot description."""

from pathlib import Path

import mujoco
import numpy as np

from thing_learns_to_walk.assets.wuji_hand2 import model as hand_model
from thing_learns_to_walk.tasks.velocity.robot import JOINT_NAMES


def test_loader_preserves_native_geometry_in_the_palm_frame():
    native = mujoco.MjModel.from_xml_path(str(Path(hand_model.__file__).parent / "mjcf/right.xml"))
    walking = hand_model.load_spec().compile()
    source, result = mujoco.MjData(native), mujoco.MjData(walking)
    mujoco.mj_forward(native, source)
    mujoco.mj_forward(walking, result)
    wrist = native.body("r_wrist").id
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


def test_loader_keeps_policy_joint_and_sensor_names():
    model = hand_model.load_spec().compile()
    assert tuple(model.joint(index).name for index in range(model.njnt)) == JOINT_NAMES
    assert tuple(model.actuator(index).name for index in range(model.nu)) == tuple(
        f"{name}_actuator" for name in JOINT_NAMES
    )
    assert model.nsensordata == 0  # The floating walking model adds the IMU.
    assert model.nsite == 6
    for finger in range(1, 6):
        assert model.site(f"right_finger{finger}_tip").id >= 0
