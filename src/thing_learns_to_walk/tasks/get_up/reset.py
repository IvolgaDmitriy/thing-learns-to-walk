"""Sample reachable joint angles and a uniform rotation, then place the hand on the table."""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from thing_learns_to_walk.tasks.baseline.locomotion import IncrementalPositionAction, IncrementalPositionActionCfg


class RecoveryAction(IncrementalPositionAction):
    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.target[ids] = self._entity.data.joint_pos[ids][:, self._target_ids]
        self._processed_actions[ids] = self.target[ids]
        self._entity.set_joint_position_target(self.target[ids], joint_ids=self._target_ids, env_ids=ids)


@dataclass(kw_only=True)
class RecoveryActionCfg(IncrementalPositionActionCfg):
    def build(self, env):
        return RecoveryAction(self, env)


class TabletopReset:
    def __init__(self, cfg, env):
        # Isolated kinematics avoids advancing other worlds during a partial reset.
        self.model = env.cfg.scene.entities["robot"].spec_fn().compile()
        self.data = mujoco.MjData(self.model)
        self.meshes = []
        for geom in np.flatnonzero(self.model.geom_contype | self.model.geom_conaffinity):
            mesh = self.model.geom_dataid[geom]
            start = self.model.mesh_vertadr[mesh]
            self.meshes.append((geom, self.model.mesh_vert[start : start + self.model.mesh_vertnum[mesh]]))

    def __call__(self, env, env_ids, reference, near_stance_fraction):
        count = len(env_ids)
        rng = np.random.default_rng(torch.randint(2**32, (), device="cpu").item())
        rotations = rng.normal(size=(count, 4))
        rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
        joint_pos = np.empty((count, self.model.nq - 7))
        heights = np.empty(count)
        lower, upper = self.model.jnt_range[1:].T
        near_stance = rng.random(count) < near_stance_fraction
        nominal = np.asarray(reference["joint_pos"])
        for i, rotation in enumerate(rotations):
            if near_stance[i]:
                # Practice the last phase at arbitrary headings and moderate tilt.
                yaw = rng.uniform(-np.pi, np.pi)
                angles = np.array([yaw, *rng.uniform(-0.5, 0.5, 2)])
                mujoco.mju_euler2Quat(rotation, angles, "zyx")
                mujoco.mju_mulQuat(rotation, rotation.copy(), np.asarray(reference["root"][3:]))

            self.data.qpos[3:7] = rotation
            for _ in range(128):
                if near_stance[i]:
                    self.data.qpos[7:] = rng.uniform(
                        np.maximum(lower, nominal - 0.25), np.minimum(upper, nominal + 0.25)
                    )
                else:
                    self.data.qpos[7:] = rng.uniform(lower, upper)
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_collision(self.model, self.data)
                if not (self.data.contact.dist < -1e-5).any():
                    break
            else:
                raise RuntimeError("Could not sample a collision-free hand pose")
            joint_pos[i] = self.data.qpos[7:]
            # Rotate collision vertices into world Z. The lowest vertex touches the plane.
            lowest = min(
                self.data.geom_xpos[g, 2] + (vertices @ self.data.geom_xmat[g, 6:9]).min()
                for g, vertices in self.meshes
            )
            heights[i] = self.data.qpos[2] - lowest
        robot = env.scene["robot"]
        state = robot.data.default_root_state[env_ids].clone()
        state[:, :3] = env.scene.env_origins[env_ids]
        state[:, 2] += state.new_tensor(heights)
        state[:, 3:7] = state.new_tensor(rotations)
        state[:, 7:] = 0
        robot.write_root_state_to_sim(state, env_ids=env_ids)
        q = state.new_tensor(joint_pos)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
