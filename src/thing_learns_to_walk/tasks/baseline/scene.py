# SPDX-License-Identifier: MIT
"""Shared flat scene and reset configuration for the supported walking tasks."""

from dataclasses import dataclass
from typing import Literal

import mujoco
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base
from mjlab.managers import EventTermCfg, TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from . import mdp
from .robot import get_walking_hand_cfg


@dataclass(kw_only=True)
class HandVelocityEnvCfg(ManagerBasedRlEnvCfg):
    policy_variant: str = "baseline"
    stance_frame_offset: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    """Quaternion mapping stance-frame V vectors into the native palm frame."""
    hand_side: tyro.conf.Suppress[Literal["right", "left"]] = "right"


def add_table(spec):
    # A MuJoCo plane has no collision boundary. Keep the grid at hand scale.
    spec.add_texture(
        name="walking_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=(0.4, 0.44, 0.49),
        rgb2=(0.3, 0.34, 0.39),
        markrgb=(0.7, 0.7, 0.7),
        width=256,
        height=256,
    )
    material = spec.add_material(name="walking_grid", texrepeat=(10, 10), texuniform=True)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "walking_grid"
    spec.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=(0, 0, 0),
        size=(0, 0, 0.05),
        material="walking_grid",
        friction=(0.8, 0.005, 0.0001),
    )


def base_env_cfg(num_envs=4096, play=False):
    return HandVelocityEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=0.0,
            extent=0.7,
            entities={"robot": get_walking_hand_cfg()},
            spec_fn=add_table,
            sensors=(
                ContactSensorCfg(
                    name="finger_contact",
                    primary=ContactMatch(mode="subtree", entity="robot", pattern="right_finger[1-5]_link4"),
                    secondary=ContactMatch(mode="geom", pattern="table"),
                    fields=("found", "force"),
                    track_air_time=True,
                ),
                ContactSensorCfg(
                    name="palm_contact",
                    primary=ContactMatch(
                        mode="geom", entity="robot", pattern=("right_palm_collision", "right_mount_collision")
                    ),
                    secondary=ContactMatch(mode="geom", pattern="table"),
                    fields=("found", "force"),
                ),
            ),
        ),
        observations={},
        actions={},
        rewards={},
        commands={
            "twist": mdp.HandVelocityCommandCfg(
                resampling_time_range=(6.0, 10.0),
                fixed_command=(0, 0, 0) if play else None,
                debug_vis=play,
            )
        },
        events={
            "reset": EventTermCfg(
                func=mdp.reset_crab,
                mode="reset",
                params={"joint_noise": 0.0 if play else 0.015, "yaw_range": 0.0 if play else 3.14159},
            )
        },
        terminations={} if play else {"time_out": TerminationTermCfg(func=base.time_out, time_out=True)},
        sim=SimulationCfg(nconmax=96, njmax=400, mujoco=MujocoCfg(timestep=0.005, iterations=20, ls_iterations=10)),
        decimation=4,
        episode_length_s=20.0,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="right_palm_link",
            distance=0.45,
            width=640,
            height=480,
            elevation=-25.0,
            azimuth=130.0,
        ),
    )
