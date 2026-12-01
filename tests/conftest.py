"""Small generated reference assets for dance interface tests."""

import mujoco
import numpy as np
import pytest


@pytest.fixture(scope="session")
def dance_reference(tmp_path_factory):
    from thing_deploy.policy import JOINTS
    from thing_learns_to_walk.tasks import TASKS

    cfg = TASKS["WujiHand2-Dance"](num_envs=1, play=True)
    robot = cfg.scene.entities["robot"]
    model = robot.spec_fn().compile()
    data = mujoco.MjData(model)
    joints = [model.joint(name).id for name in JOINTS]
    qadr = model.jnt_qposadr[joints]
    tips = [model.site(f"right_finger{finger}_tip").id for finger in range(1, 6)]
    unique = 8
    q = np.tile(list(robot.init_state.joint_pos.values()), (unique + 1, 1))
    q[:, 6] += 0.01 * np.sin(np.arange(unique + 1) * 2 * np.pi / unique)
    q[-1] = q[0]
    dq = (np.roll(q[:-1], -1, axis=0) - np.roll(q[:-1], 1, axis=0)) / 0.04
    dq = np.vstack((dq, dq[0]))
    body_positions, body_quaternions, tip_positions = [], [], []
    data.qpos[:3], data.qpos[3:7] = robot.init_state.pos, robot.init_state.rot
    for pose in q:
        data.qpos[qadr] = pose
        mujoco.mj_kinematics(model, data)
        body_positions.append(data.xpos[1:].copy())
        body_quaternions.append(data.xquat[1:].copy())
        tip_positions.append(data.site_xpos[tips].copy())
    path = tmp_path_factory.mktemp("dance-reference") / "reference.npz"
    np.savez_compressed(
        path,
        schema_version=1,
        hand_side="right",
        fps=50,
        time_s=np.arange(unique + 1) * 0.02,
        joint_names=JOINTS,
        body_names=[model.body(i).name for i in range(1, model.nbody)],
        joint_limits=model.jnt_range[joints],
        joint_pos=q,
        joint_vel=dq,
        body_pos_w=np.asarray(body_positions),
        body_quat_w=np.asarray(body_quaternions),
        body_lin_vel_w=np.zeros_like(body_positions),
        body_ang_vel_w=np.zeros_like(body_positions),
        tip_pos_w=np.asarray(tip_positions),
        support_finger_indices=[0, 2, 4],
        support_mask=np.tile([True, False, True, False, True], (unique + 1, 1)),
    )
    return path
