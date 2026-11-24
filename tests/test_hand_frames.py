"""Check mirrored hand frames with MuJoCo kinematics, without advancing physics."""

import copy
import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from thing_learns_to_walk.tasks.baseline.locomotion import (
    FIVE_CONTACT_Q,
    LiftReward,
    direction_cost,
    floating_hand_spec,
    footprint_cost,
    mirror_root,
    settled_reference,
    tip_kinematics,
    tracking,
)
from thing_learns_to_walk.tasks.baseline.mdp import walking_heading


@pytest.fixture(scope="module")
def references():
    right = settled_reference(joint_targets=FIVE_CONTACT_Q)
    left = copy.deepcopy(right)
    left["root"] = mirror_root(right["root"])
    left["frame_offset"] = mirror_root((0, 0, 0, *right["frame_offset"]))[3:]
    left["footprint"] = [[x, -y, z] for x, y, z in right["footprint"]]
    return {"right": right, "left": left}


def _environment(side, root, joints, joint_velocity, command):
    """Use actual site Jacobians to construct instantaneous world-frame state."""
    model = floating_hand_spec(hand_side=side).compile()
    data = mujoco.MjData(model)
    data.qpos[:7] = root
    data.qpos[7:] = joints
    reflection = np.array([1, -1, 1]) if side == "left" else np.ones(3)
    data.qvel[:3] = np.array([0.04, -0.02, 0.01]) * reflection
    data.qvel[3:6] = np.array([0.4, -0.2, 0.3]) * (reflection if side == "right" else -reflection)
    data.qvel[6:] = joint_velocity
    mujoco.mj_forward(model, data)

    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    root_id = model.body("right_palm_link").id
    mujoco.mj_jacBody(model, data, jac_pos, jac_rot, root_id)
    root_velocity, root_omega = jac_pos @ data.qvel, jac_rot @ data.qvel
    site_ids = [model.site(f"right_finger{i}_tip").id for i in range(1, 6)]
    site_velocity = []
    for site_id in site_ids:
        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
        site_velocity.append(jac_pos @ data.qvel)

    def tensor(value):
        return torch.tensor(np.asarray(value), dtype=torch.float32)[None]

    robot = SimpleNamespace(
        data=SimpleNamespace(
            site_pos_w=tensor(data.site_xpos[site_ids]),
            site_lin_vel_w=tensor(site_velocity),
            root_link_pos_w=tensor(data.xpos[root_id]),
            root_link_quat_w=tensor(data.qpos[3:7]),
            root_link_lin_vel_w=tensor(root_velocity),
            root_link_ang_vel_w=tensor(root_omega),
        )
    )
    sensor = SimpleNamespace(data=SimpleNamespace(force=torch.zeros(1, 5, 3)))
    offset = settled_reference(joint_targets=FIVE_CONTACT_Q)["frame_offset"]
    if side == "left":
        offset = mirror_root((0, 0, 0, *offset))[3:]
    return SimpleNamespace(
        cfg=SimpleNamespace(stance_frame_offset=offset, hand_side=side),
        scene={"robot": robot, "finger_contact": sensor},
        device="cpu",
        num_envs=1,
        step_dt=0.02,
        common_step_counter=20000,
        command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([command])),
    )


@pytest.mark.parametrize("side", ["right", "left"])
def test_settled_reference_footprint_matches_its_own_model(side, references):
    reference = references[side]
    env = _environment(side, reference["root"], reference["joint_pos"], np.zeros(20), (0, 0, 0))
    sites = SimpleNamespace(site_ids=slice(None))
    positions, _ = tip_kinematics(env, sites, reference["frame_offset"])
    torch.testing.assert_close(positions[0], torch.tensor(reference["footprint"]), atol=5e-6, rtol=0)


@pytest.mark.parametrize("yaw", [0.0, 0.8])
def test_mirrored_hand_positions_velocities_and_rewards(yaw, references):
    root = np.array(references["right"]["root"])
    rotated = np.empty(4)
    mujoco.mju_mulQuat(rotated, np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]), root[3:])
    root[3:] = rotated
    root[:2] = (0.17, -0.12)
    joints = np.array(FIVE_CONTACT_Q) + np.linspace(-0.04, 0.04, 20)
    joint_velocity = np.linspace(-0.8, 0.8, 20)
    commands = {"right": (0.04, 0.02, 0.2), "left": (0.04, -0.02, -0.2)}
    envs = {
        side: _environment(side, root if side == "right" else mirror_root(root), joints, joint_velocity, commands[side])
        for side in ("right", "left")
    }
    sites = SimpleNamespace(site_ids=slice(None))
    values = {}
    for side, env in envs.items():
        reference = references[side]
        offset = reference["frame_offset"]
        position, velocity = tip_kinematics(env, sites, offset)
        lift = LiftReward(None, env)
        lift.command[:] = torch.tensor([commands[side]])
        lift.contact_seen[:] = True
        lift.z[:] = 0.1
        values[side] = {
            "position": position,
            "velocity": velocity,
            "footprint": footprint_cost(env, sites, offset, reference["footprint"]),
            "direction": direction_cost(env, sites, offset),
            "lift": lift(env, sites, offset),
            "tracking": tracking(env, linear_width=0.03, kernel="pseudo_huber"),
            "yaw": tracking(env, angular=True, kernel="pseudo_huber"),
        }
    reflection = torch.tensor([1, -1, 1])
    for key in ("position", "velocity"):
        torch.testing.assert_close(values["left"][key], values["right"][key] * reflection, atol=1e-5, rtol=0)
    for key in ("footprint", "direction", "lift", "tracking", "yaw"):
        torch.testing.assert_close(values["left"][key], values["right"][key], atol=1e-5, rtol=0)


@pytest.mark.parametrize("side", ["right", "left"])
def test_direction_cost_uses_command_heading_frame(side, references):
    reference = references[side]
    env = _environment(side, reference["root"], reference["joint_pos"], np.zeros(20), (0.04, 0, 0))
    data = env.scene["robot"].data
    heading = walking_heading(env).item()
    speed = 0.01
    # Every tip moves exactly opposite to the commanded forward direction.
    data.site_lin_vel_w[:] = torch.tensor([-speed * math.cos(heading), -speed * math.sin(heading), 0])
    data.root_link_lin_vel_w.zero_()
    data.root_link_ang_vel_w.zero_()
    cost = direction_cost(env, SimpleNamespace(site_ids=slice(None)), reference["frame_offset"])
    torch.testing.assert_close(cost, torch.tensor([5 * speed]), atol=1e-5, rtol=0)


@pytest.mark.parametrize("side", ["right", "left"])
def test_direction_cost_does_not_penalize_perpendicular_motion(side, references):
    reference = references[side]
    env = _environment(side, reference["root"], reference["joint_pos"], np.zeros(20), (0.04, 0, 0))
    data = env.scene["robot"].data
    heading = walking_heading(env).item()
    speed = 0.01 if side == "right" else -0.01
    data.site_lin_vel_w[:] = torch.tensor([-speed * math.sin(heading), speed * math.cos(heading), 0])
    data.root_link_lin_vel_w.zero_()
    data.root_link_ang_vel_w.zero_()
    cost = direction_cost(env, SimpleNamespace(site_ids=slice(None)), reference["frame_offset"])
    torch.testing.assert_close(cost, torch.zeros(1), atol=1e-5, rtol=0)
