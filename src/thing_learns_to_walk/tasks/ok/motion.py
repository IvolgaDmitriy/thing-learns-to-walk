# SPDX-License-Identifier: MIT
"""Named, nonperiodic right-hand reference contract and physical-side conversion."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from thing_learns_to_walk.tasks.dance.motion import BODY_FIELDS, JOINT_FIELDS
from thing_learns_to_walk.tasks.dance.motion import mirror_reference as mirror_loop

REFERENCE_FORMAT = "wuji_flange_reference_v1"
DEFAULT_MOTION_FILE = "checkpoints/ok/motion/reference.npz"


def angular_velocity(quaternions, dt):
    """World angular velocity with one-sided nonperiodic endpoints."""
    r = Rotation.from_quat(quaternions.reshape(-1, 4), scalar_first=True)
    shape = quaternions.shape[:-1]
    matrices = r.as_matrix().reshape(*shape, 3, 3)
    derivative = np.gradient(matrices, dt, axis=0, edge_order=2)
    skew = derivative @ matrices.swapaxes(-1, -2)
    return (
        np.stack(
            (skew[..., 2, 1] - skew[..., 1, 2], skew[..., 0, 2] - skew[..., 2, 0], skew[..., 1, 0] - skew[..., 0, 1]),
            axis=-1,
        )
        / 2
    )


def read_reference(path, joint_names, body_names, joint_limits, step_dt):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"OK reference does not exist: {path}. Use the bundled OK reference or an archived training clip."
        )
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "reference_format",
            "hand_side",
            "loop",
            "terminal_behavior",
            "fps",
            "time_s",
            "joint_names",
            "body_names",
            "joint_limits",
            "tip_pos_w",
            "geometric_contact_mask",
            *JOINT_FIELDS,
            *BODY_FIELDS,
        }
        if missing := required - set(archive.files):
            raise ValueError(f"OK reference is missing fields: {sorted(missing)}")
        if str(archive["reference_format"]) != REFERENCE_FORMAT or str(archive["hand_side"]) != "right":
            raise ValueError("OK tracking requires a named v1 right-hand reference")
        if (
            archive["loop"].shape != ()
            or bool(archive["loop"])
            or str(archive["terminal_behavior"]) != "hold_last_frame"
        ):
            raise ValueError("OK reference must be nonperiodic and hold its last frame")
        if tuple(archive["joint_names"].tolist()) != tuple(joint_names):
            raise ValueError("OK reference joint names/order differ from the robot")
        if tuple(archive["body_names"].tolist()) != tuple(body_names) or body_names[0] != "right_palm_link":
            raise ValueError("OK reference body names/order differ from the native hand without payload")
        if archive["joint_limits"].shape != joint_limits.shape or not np.allclose(
            archive["joint_limits"], joint_limits, atol=1e-6, rtol=0
        ):
            raise ValueError("OK reference joint limits differ from the robot")
        times = archive["time_s"]
        if (
            times.ndim != 1
            or len(times) < 3
            or not np.isfinite(times).all()
            or not np.isclose(times[0], 0)
            or not np.allclose(np.diff(times), step_dt, atol=1e-7, rtol=0)
            or not np.isclose(float(archive["fps"]) * step_dt, 1, atol=1e-6, rtol=0)
        ):
            raise ValueError("OK reference timestamps/FPS must match the policy timestep")
        frames = len(times)
        shapes = {
            "joint_pos": (frames, len(joint_names)),
            "joint_vel": (frames, len(joint_names)),
            "body_pos_w": (frames, len(body_names), 3),
            "body_quat_w": (frames, len(body_names), 4),
            "body_lin_vel_w": (frames, len(body_names), 3),
            "body_ang_vel_w": (frames, len(body_names), 3),
            "tip_pos_w": (frames, 5, 3),
            "geometric_contact_mask": (frames, 7),
        }
        arrays = {}
        for name, shape in shapes.items():
            value = archive[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid OK reference field {name}; expected finite {shape}")
            arrays[name] = value.copy()
        contacts = arrays["geometric_contact_mask"]
        if not np.isin(contacts, (0, 1)).all():
            raise ValueError("OK contact masks must be boolean")
        arrays["support_mask"] = contacts[:, :5].astype(bool)
        q = arrays["joint_pos"]
        if (q < joint_limits[:, 0] - 1e-6).any() or (q > joint_limits[:, 1] + 1e-6).any():
            raise ValueError("OK reference exceeds hard joint limits")
        if not np.allclose(np.linalg.norm(arrays["body_quat_w"], axis=-1), 1, atol=1e-5, rtol=0):
            raise ValueError("OK quaternions must be normalized wxyz")
        expected = {
            "joint_vel": np.gradient(q, step_dt, axis=0, edge_order=2),
            "body_lin_vel_w": np.gradient(arrays["body_pos_w"], step_dt, axis=0, edge_order=2),
            "body_ang_vel_w": angular_velocity(arrays["body_quat_w"], step_dt),
        }
        for field, velocity in expected.items():
            if not np.allclose(arrays[field], velocity, atol=2e-3, rtol=1e-3):
                raise ValueError(f"OK {field} disagrees with poses and timestep")
            if not np.allclose(arrays[field][-1], 0, atol=1e-5):
                raise ValueError("OK reference must finish at rest")
    return arrays


def mirror_reference(arrays, step_dt):
    result = mirror_loop(arrays, step_dt)
    result["body_lin_vel_w"] = np.gradient(result["body_pos_w"], step_dt, axis=0, edge_order=2)
    result["body_ang_vel_w"] = angular_velocity(result["body_quat_w"], step_dt)
    return result
