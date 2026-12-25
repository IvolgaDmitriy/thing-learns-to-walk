# SPDX-License-Identifier: MIT
"""Five-finger start on the upper hemisphere, in Baseline's settled palm orientation."""

import mujoco
import numpy as np
import torch

from thing_learns_to_walk.tasks.baseline.locomotion import reset_stance
from thing_learns_to_walk.tasks.baseline.robot import JOINT_NAMES

# Mesh-contact IK for a 760 mm circumference. Each distal link touches the
# sphere and the hand subtree CoM is directly above the ball centre.
ROOT = (-0.04228275, -0.00335102, 0.30829744)
JOINTS = (
    0.04172032,
    -1.36227670,
    0.26119405,
    1.32168601,
    0.71499495,
    -0.45229908,
    1.36512990,
    0.68384016,
    0.78452331,
    -0.23250732,
    1.02225942,
    0.61809544,
    0.83559705,
    0.24297061,
    1.23790518,
    0.57344543,
    1.26278228,
    0.48934669,
    0.51809180,
    0.71203540,
)
# Holding torques from inverse statics, tau = gravity - J.T @ normal_forces.
# The normal loads (2.92, 0.88, 0.86, 1.34, 2.69 N) sum to the hand weight in Z.
# With kp = 1 Nm/rad these torques are also the target offsets in radians.
PRELOAD = (
    0.20514998,
    -0.01468885,
    0.08516660,
    0.01109739,
    0.00498566,
    0.00315094,
    -0.01372447,
    -0.01224956,
    0.02682340,
    0.00115444,
    0.00517488,
    -0.00199033,
    0.01657855,
    -0.01837811,
    -0.01688426,
    -0.01405172,
    0.01520276,
    -0.13385343,
    0.00008067,
    -0.01014448,
)


def configure_stance(cfg, play, *, root_pos=ROOT, joints=JOINTS, preload=PRELOAD):
    robot = cfg.scene.entities["robot"]
    robot.init_state.pos = root_pos
    robot.init_state.joint_pos = {name: q + u for name, q, u in zip(JOINT_NAMES, joints, preload, strict=True)}
    model = robot.spec_fn().compile()
    data = mujoco.MjData(model)
    root = [*root_pos, *robot.init_state.rot]
    data.qpos[:] = [*root, *joints]
    mujoco.mj_forward(model, data)
    tips = np.array([data.site(f"right_finger{i}_tip").xpos for i in range(1, 6)])
    frame = np.empty(4)
    mujoco.mju_mulQuat(frame, data.qpos[3:7], np.array(cfg.stance_frame_offset))
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, frame)
    footprint = ((tips - root_pos) @ rotation.reshape(3, 3)).tolist()
    cfg.rewards["footprint"].params["reference"] = footprint
    cfg.events["reset"].func = reset_balance
    cfg.events["reset"].params = {
        "reference": {
            "root": root,
            "joint_pos": list(joints),
            "frame_offset": list(cfg.stance_frame_offset),
            "footprint": footprint,
        },
        "velocity_noise": 0.0 if play else 0.008,
    }


def reset_balance(env, env_ids, reference, velocity_noise):
    ball = env.scene["ball"]
    state = ball.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    ball.write_root_state_to_sim(state, env_ids=env_ids)
    reset_stance(env, env_ids, joint_noise=0, yaw_range=0, reference=reference)
    if velocity_noise:
        velocity = torch.zeros(len(env_ids), 6, device=env.device)
        velocity[:, :2].uniform_(-velocity_noise, velocity_noise)
        env.scene["robot"].write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
