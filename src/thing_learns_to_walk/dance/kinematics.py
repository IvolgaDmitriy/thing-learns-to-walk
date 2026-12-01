# SPDX-License-Identifier: MIT
"""Spider-inspired choreography with three floor supports and two gesturing fingers.

The motion is authored in robot coordinates, not reconstructed from video.
Only forward kinematics and bounded inverse kinematics are used. Palm rotation
is prescribed; stage 2 also fits its translation to the tripod and COM targets.
Contact forces, effort limits and dynamic balance are not solved.
"""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from thing_learns_to_walk.assets.wuji_hand2.model import load_spec
from thing_learns_to_walk.dance.choreography import PHRASES as PROGRAM_PHRASES
from thing_learns_to_walk.dance.choreography import RAISED, TOTAL_BEATS, sample_program

SUPPORT_FINGERS = (0, 2, 4)  # Thumb, middle, little; zero-based dataset indices.
GESTURE_FINGERS = (1, 3)  # Index, ring.
PALM_DOWN = np.array((0.5, -0.5, -0.5, 0.5))  # MuJoCo wxyz.
# A crouched initialization, independently fitted to the three selected supports.
STANCE_SEED = np.array(
    [
        -0.073,
        -1.35,
        0.213,
        1.322,
        0.791,
        -0.453,
        1.077,
        0.581,
        0.918399,
        -0.191347,
        0.913338,
        0.462521,
        0.921479,
        0.171606,
        0.945878,
        0.452923,
        1.20,
        0.35,
        0.35,
        0.65,
    ]
)
PHRASES = ("Semaphore", "Alternating waves", "Fan sway", "Bobbing")
REFERENCES = (
    "https://www.youtube.com/watch?v=xYIUFEQeh3g",
    "https://www.youtube.com/watch?v=d_yYC5r8xMI",
    "https://peckhamia.com/peckhamia/PECKHAMIA_119.1.pdf",
    "https://doi.org/10.1371/journal.pone.0025390",
)


@dataclass(frozen=True)
class DanceConfig:
    duration: float = 24.0
    fps: int = 50
    amplitude: float = 1.0
    root_height: float = 0.085
    stage: int = 2

    def validate(self):
        if self.stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        if not np.isfinite(self.duration) or self.duration < 4:
            raise ValueError("duration must be finite and at least four seconds")
        if not isinstance(self.fps, int) or self.fps < 10:
            raise ValueError("fps must be an integer of at least 10")
        if not np.isfinite(self.amplitude) or not 0 <= self.amplitude <= 1:
            raise ValueError("amplitude must be in [0, 1]")
        if not np.isfinite(self.root_height) or not 0.075 <= self.root_height <= 0.095:
            raise ValueError("root_height must be in [0.075, 0.095] metres")
        if not np.isclose(self.duration * self.fps, round(self.duration * self.fps)):
            raise ValueError("duration * fps must be an integer")


def build_model():
    """Use the repository's unmodified right-hand geometry and motor limits."""
    spec = load_spec("right")
    spec.body("right_palm_link").add_freejoint(name="floating_palm")
    spec.worldbody.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), rgba=(0.18, 0.22, 0.27, 1)
    )
    spec.worldbody.add_light(pos=(0.0, 0.0, 0.7), dir=(0, 0, -1), diffuse=(0.8, 0.8, 0.8))
    for geom in spec.geoms:
        if geom.name != "table" and (geom.contype or geom.conaffinity):
            geom.group = 3
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    return spec.compile()


class SupportIK:
    """Pin support tip XY and put the lowest distal collision vertex on Z=0.

    The XY marker is a fingertip site, not a no-slip material contact point.
    Surface migration from fingertip rolling is measured separately in diagnostics.
    """

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.tip_ids = np.array([model.site(f"right_finger{i}_tip").id for i in range(1, 6)])
        self.joint_ids = np.array(
            [model.joint(f"right_finger{f}_joint{j}").id for f in range(1, 6) for j in range(1, 5)]
        )
        self.qadr = model.jnt_qposadr[self.joint_ids]
        self.dadr = model.jnt_dofadr[self.joint_ids]
        self.bounds = model.jnt_range[self.joint_ids]
        self.meshes = {}
        self.pads = []
        self.distal_geoms = []
        for g in np.flatnonzero(model.geom_contype | model.geom_conaffinity):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start : start + count].astype(np.float64)
            self.meshes[g] = vertices[ConvexHull(vertices).vertices]
        for finger in range(1, 6):
            self.pads.append(model.geom(f"right_finger{finger}_tip_sensor_col").id)
            self.distal_geoms.append((model.geom(f"right_finger{finger}_link4_col").id, self.pads[-1]))
        self.jacp = np.zeros((3, model.nv))
        self.support_world_points = {}
        self.support_local_points = {}

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def lowest(self, geom):
        vertices = self.meshes[geom]
        rotation = self.data.geom_xmat[geom].reshape(3, 3)
        index = np.argmin(vertices @ rotation[2])
        return self.data.geom_xpos[geom] + rotation @ vertices[index]

    def solve(self, finger, anchor, home):
        indices = slice(4 * finger, 4 * finger + 4)
        qa, da = self.qadr[indices], self.dadr[indices]
        pad = self.pads[finger]

        def residual(q):
            self.data.qpos[qa] = q
            self.forward()
            tip = self.data.site_xpos[self.tip_ids[finger]]
            position = np.r_[tip[:2] - anchor[:2], self.support_point(finger)[2]]
            return np.r_[1000 * position, 0.2 * (q - home)]

        def jacobian(q):
            self.data.qpos[qa] = q
            self.forward()
            mujoco.mj_jacSite(self.model, self.data, self.jacp, None, self.tip_ids[finger])
            xy = self.jacp[:2, da].copy()
            mujoco.mj_jac(
                self.model, self.data, self.jacp, None, self.support_point(finger), self.model.geom_bodyid[pad]
            )
            return np.vstack([1000 * np.vstack([xy, self.jacp[2, da]]), 0.2 * np.eye(4)])

        result = least_squares(
            residual,
            np.clip(self.data.qpos[qa], self.bounds[indices, 0] + 1e-7, self.bounds[indices, 1] - 1e-7),
            jac=jacobian,
            bounds=(self.bounds[indices, 0] + 1e-7, self.bounds[indices, 1] - 1e-7),
            max_nfev=40,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        self.data.qpos[qa] = result.x
        return float(np.linalg.norm(residual(result.x)[:3]) / 1000)

    def support_point(self, finger):
        return min((self.lowest(g) for g in self.distal_geoms[finger]), key=lambda point: point[2])

    def support_hull(self):
        return ConvexHull(np.array([self.support_point(f)[:2] for f in SUPPORT_FINGERS]))

    def material_point(self, finger):
        body = self.model.geom_bodyid[self.pads[finger]]
        return self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ self.support_local_points[finger]

    def solve_tripod(self, home, desired_root, dt):
        """Allow root translation to yield before overextending a support finger.

        Fixed material points keep the three contacts in place. Distal-surface
        clearance and COM projection are constrained along with the IK targets.
        """
        joints = np.array([4 * f + j for f in SUPPORT_FINGERS for j in range(4)])
        qa = np.r_[0, 1, 2, self.qadr[joints]]
        da = np.r_[0, 1, 2, self.dadr[joints]]
        lower = np.r_[desired_root - (0.04, 0.04, 0.035), self.bounds[joints, 0] + 1e-7]
        upper = np.r_[desired_root + np.array([0.04, 0.04, 0.035]), self.bounds[joints, 1] - 1e-7]
        prior = self.data.qpos[qa].copy()
        lower[3:] = np.maximum(lower[3:], prior[3:] - 2.3 * dt)
        upper[3:] = np.minimum(upper[3:], prior[3:] + 2.3 * dt)
        jac_com = np.zeros((3, self.model.nv))

        def update(x):
            self.data.qpos[qa] = x
            self.forward()

        def residual(x):
            update(x)
            contacts = []
            for f in SUPPORT_FINGERS:
                contacts.extend(1000 * (self.material_point(f) - self.support_world_points[f]))
            floor = [5000 * min(0, self.support_point(f)[2]) for f in SUPPORT_FINGERS]
            violations = (
                self.support_equations[:, :2] @ self.data.subtree_com[1, :2] + self.support_equations[:, 2] + 0.008
            )
            return np.r_[
                contacts,
                floor,
                20 * (x[:3] - desired_root),
                0.2 * (x[3:] - home[joints]),
                0.6 * (x[3:] - prior[3:]),
                10000 * violations.clip(0),
            ]

        def jacobian(x):
            update(x)
            rows = []
            floor_rows = []
            for f in SUPPORT_FINGERS:
                body = self.model.geom_bodyid[self.pads[f]]
                mujoco.mj_jac(self.model, self.data, self.jacp, None, self.material_point(f), body)
                rows.extend(1000 * self.jacp[:, da].copy())
                surface = self.support_point(f)
                mujoco.mj_jac(self.model, self.data, self.jacp, None, surface, body)
                floor_rows.append(5000 * self.jacp[2, da] if surface[2] < 0 else np.zeros(15))
            violations = (
                self.support_equations[:, :2] @ self.data.subtree_com[1, :2] + self.support_equations[:, 2] + 0.008
            )
            mujoco.mj_jacSubtreeCom(self.model, self.data, jac_com, 1)
            balance = 10000 * (self.support_equations[:, :2] @ jac_com[:2, da])
            balance[violations <= 0] = 0
            return np.vstack(
                [
                    rows,
                    floor_rows,
                    np.c_[20 * np.eye(3), np.zeros((3, 12))],
                    np.c_[np.zeros((12, 3)), 0.2 * np.eye(12)],
                    np.c_[np.zeros((12, 3)), 0.6 * np.eye(12)],
                    balance,
                ]
            )

        result = least_squares(
            residual,
            np.clip(self.data.qpos[qa], lower + 1e-9, upper - 1e-9),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=80,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
        )
        update(result.x)
        return np.linalg.norm(residual(result.x)[:9].reshape(3, 3), axis=1) / 1000


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def _gesture(phase):
    """Continuous periodic authored joint curves in radians; no video pose claims."""
    # Raised -> three deliberate drops -> asymmetric exchange -> raise.
    knots = np.array([0, 0.08, 0.16, 0.24, 0.32, 0.40, 0.48, 0.56, 0.68, 0.84, 0.92, 1])
    lifts = np.array([-0.65, -0.65, -0.35, -0.35, -0.05, -0.05, 0.20, 0.20, -0.10, -0.65, -0.65, -0.65])
    return PchipInterpolator(knots, lifts)(phase % 1)


def prescribed_pose(t, cfg, home):
    """Sample the continuous stage-2 score or the original four phrases."""
    if cfg.stage == 2:
        gestures, angles, shift, phrase, _ = sample_program(t, cfg.duration)
        q = home.copy().reshape(5, 4)
        q[list(GESTURE_FINGERS)] = RAISED + cfg.amplitude * (gestures - RAISED)
        rotation = Rotation.from_euler("xyz", cfg.amplitude * angles) * Rotation.from_quat(PALM_DOWN, scalar_first=True)
        root = cfg.amplitude * shift + np.array([0, 0, cfg.root_height])
        return np.r_[root, rotation.as_quat(scalar_first=True), q.ravel()], phrase
    phase = (t / cfg.duration * 4) % 4
    phrase = min(int(phase), 3)
    u = phase - phrase
    envelope = np.sin(np.pi * u) ** 2
    blend = _smoothstep(u / 0.15) * _smoothstep((1 - u) / 0.15)
    q = home.copy().reshape(5, 4)
    raised = np.array([[-0.65, -0.32, 0.10, 0.18], [-0.65, 0.32, 0.10, 0.18]])
    for k, finger in enumerate(GESTURE_FINGERS):
        pose = raised[k].copy()
        if phrase == 0:
            pose[0] = _gesture(u * 2)
            pose[0] += (-1 if k == 0 else 1) * 0.14 * np.sin(4 * np.pi * u)
        elif phrase == 1:
            pose[0] += 0.38 * np.sin(4 * np.pi * u + k * np.pi)
            pose[3] += 0.18 * (1 - np.cos(4 * np.pi * u + k * np.pi))
        elif phrase == 2:
            pose[1] += 0.13 * np.sin(6 * np.pi * u)
            pose[0] += 0.17 * np.sin(6 * np.pi * u + k * np.pi / 2)
        else:
            pose[0] += 0.25 * np.sin(4 * np.pi * u)
            pose[3] += 0.18 * np.sin(4 * np.pi * u) ** 2
        q[finger] = raised[k] + cfg.amplitude * blend * (pose - raised[k])
    angles = np.zeros(3)
    shift = np.zeros(3)
    if phrase == 2:
        angles = np.array([0.035 * np.sin(6 * np.pi * u), 0, 0.08 * np.sin(6 * np.pi * u)])
        shift[1] = 0.003 * np.sin(2 * np.pi * u)
    elif phrase == 3:
        shift[2] = -0.004 * (1 - np.cos(4 * np.pi * u)) / 2
        angles[1] = 0.035 * np.sin(4 * np.pi * u)
    angles *= cfg.amplitude * envelope
    shift *= cfg.amplitude * envelope
    rotation = Rotation.from_euler("xyz", angles) * Rotation.from_quat(PALM_DOWN, scalar_first=True)
    shift[2] += cfg.root_height
    return np.r_[shift, rotation.as_quat(scalar_first=True), q.ravel()], phrase


def _periodic_velocity(values, dt):
    # Last sample duplicates the first, allowing a directly inspectable loop seam.
    core = values[:-1]
    velocity = (np.roll(core, -1, axis=0) - np.roll(core, 1, axis=0)) / (2 * dt)
    return np.concatenate([velocity, velocity[:1]])


def _angular_velocity(quats, dt):
    shape = quats.shape[:-1]
    core = quats[:-1]
    previous = Rotation.from_quat(np.roll(core, 1, axis=0).reshape(-1, 4), scalar_first=True)
    following = Rotation.from_quat(np.roll(core, -1, axis=0).reshape(-1, 4), scalar_first=True)
    velocity = (following * previous.inv()).as_rotvec().reshape(*core.shape[:-1], 3) / (2 * dt)
    return np.concatenate([velocity, velocity[:1]]).reshape(*shape, 3)


def generate_reference(cfg=DanceConfig()):
    cfg.validate()
    model = build_model()
    ik = SupportIK(model)
    data = ik.data
    home, _ = prescribed_pose(0, cfg, STANCE_SEED)
    data.qpos[:] = home
    ik.forward()
    anchors = data.site_xpos[ik.tip_ids].copy()
    for finger in SUPPORT_FINGERS:
        ik.solve(finger, anchors[finger], home[7 + 4 * finger : 11 + 4 * finger])
    ik.support_equations = ik.support_hull().equations.copy()
    for f in SUPPORT_FINGERS:
        point = ik.support_point(f).copy()
        point[2] = 0
        body = model.geom_bodyid[ik.pads[f]]
        ik.support_world_points[f] = point
        ik.support_local_points[f] = data.xmat[body].reshape(3, 3).T @ (point - data.xpos[body])
    home = data.qpos[7:].copy()
    times = np.arange(round(cfg.duration * cfg.fps) + 1) / cfg.fps
    count = len(times)
    qpos = np.empty((count, model.nq))
    tips = np.empty((count, 5, 3))
    body_pos = np.empty((count, model.nbody - 1, 3))
    body_quat = np.empty((count, model.nbody - 1, 4))
    support_surface = np.empty((count, 3, 3))
    support_material = np.empty((count, 3, 3))
    support_error = np.empty((count, 3))
    floor_min = np.empty(count)
    self_min = np.zeros(count)
    support_margin = np.empty(count)
    com = np.empty((count, 3))
    phrases = np.empty(count, dtype=np.int32)
    previous = home.copy()
    previous_root = data.qpos[:3].copy()
    for n, t in enumerate(times):
        pose, phrases[n] = prescribed_pose(t, cfg, home)
        data.qpos[:] = pose
        for k, finger in enumerate(SUPPORT_FINGERS):
            indices = slice(7 + 4 * finger, 11 + 4 * finger)
            data.qpos[indices] = previous[4 * finger : 4 * finger + 4]
            if cfg.stage == 1:
                support_error[n, k] = ik.solve(finger, anchors[finger], home[4 * finger : 4 * finger + 4])
        if cfg.stage == 2:
            data.qpos[:3] = previous_root
            if n == 0 or cfg.amplitude > 0:
                support_error[n] = ik.solve_tripod(home, pose[:3].copy(), 1 / cfg.fps)
            else:
                # A static reference must not accumulate numerical IK drift.
                support_error[n] = support_error[0]
            if n == count - 1:
                if np.max(np.abs(data.qpos - qpos[0])) > 1e-4:
                    raise RuntimeError("Stage 2 did not settle sufficiently to close the loop")
                data.qpos[:] = qpos[0]
                support_error[n] = support_error[0]
        previous = data.qpos[7:].copy()
        previous_root = data.qpos[:3].copy()
        mujoco.mj_forward(model, data)
        qpos[n] = data.qpos
        tips[n] = data.site_xpos[ik.tip_ids]
        body_pos[n], body_quat[n] = data.xpos[1:], data.xquat[1:]
        com[n] = data.subtree_com[1]
        support_surface[n] = [ik.support_point(f) for f in SUPPORT_FINGERS]
        support_material[n] = [ik.material_point(f) for f in SUPPORT_FINGERS]
        floor_min[n] = min(ik.lowest(g)[2] for g in ik.meshes)
        if cfg.stage == 2 and (np.abs(support_surface[n, :, 2]).max() > 5e-5 or floor_min[n] < -2e-5):
            raise RuntimeError(f"Stage 2 lost geometric floor support or penetrated the table at {t:.3f} s")
        for contact in data.contact:
            if model.geom("table").id not in contact.geom:
                self_min[n] = min(self_min[n], contact.dist)
        xy = support_surface[n, :, :2]
        hull = ConvexHull(xy)
        support_margin[n] = -(hull.equations[:, :2] @ data.subtree_com[1, :2] + hull.equations[:, 2]).max()
        if cfg.stage == 2 and support_margin[n] < 0.005:
            raise RuntimeError(f"COM support margin below 5 mm at {t:.3f} s: {support_margin[n] * 1000:.3f} mm")
    joint_vel = _periodic_velocity(qpos[:, 7:], 1 / cfg.fps)
    result = {
        "fps": np.array(cfg.fps),
        "schema_version": np.array(1),
        "hand_side": np.array("right"),
        "stage": np.array(cfg.stage),
        "time_s": times,
        "qpos": qpos,
        "joint_pos": qpos[:, 7:],
        "joint_vel": joint_vel,
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": _periodic_velocity(body_pos, 1 / cfg.fps),
        "body_ang_vel_w": _angular_velocity(body_quat, 1 / cfg.fps),
        "joint_names": np.array([model.joint(i).name for i in ik.joint_ids]),
        "joint_limits": ik.bounds.copy(),
        "body_names": np.array([model.body(i).name for i in range(1, model.nbody)]),
        "tip_pos_w": tips,
        "support_finger_indices": np.array(SUPPORT_FINGERS),
        "support_mask": np.tile(np.isin(np.arange(5), SUPPORT_FINGERS), (count, 1)),
        "support_surface_w": support_surface,
        "support_material_point_w": support_material,
        "support_error_m": support_error,
        "floor_min_z_m": floor_min,
        "self_contact_min_dist_m": self_min,
        "com_support_margin_m": support_margin,
        "com_pos_w": com,
        "phrase": phrases,
        "phrase_names": np.array(PROGRAM_PHRASES if cfg.stage == 2 else PHRASES),
    }
    summary = {
        "config": asdict(cfg),
        "mode": "kinematic_reference_only",
        "source": "procedural choreography inspired by video and ethograms; not extracted animal poses",
        "hand_side": "right",
        "dorsal_payload_mass_kg": 0.0,
        "quaternion_order": "wxyz",
        "units": "metres, radians, seconds; body velocities in world coordinates",
        "frames": count,
        "support_fingers": ["thumb", "middle", "little"],
        "gesture_fingers": ["index", "ring"],
        "references": REFERENCES,
        "choreography": {
            "phrases": list(PROGRAM_PHRASES if cfg.stage == 2 else PHRASES),
            "beats": TOTAL_BEATS if cfg.stage == 2 else None,
            "tempo_bpm": 60 * TOTAL_BEATS / cfg.duration if cfg.stage == 2 else None,
            "timing": "authored robot timing; not synchronized to the source soundtrack",
        },
        "joint_limit_violation_rad": float(
            np.maximum(ik.bounds[:, 0] - qpos[:, 7:], qpos[:, 7:] - ik.bounds[:, 1]).clip(0).max()
        ),
        "max_joint_speed_rad_s": float(np.abs(joint_vel).max()),
        "max_support_error_m": float(support_error.max()),
        "min_floor_clearance_m": float(floor_min.min()),
        "max_self_penetration_m": float(-self_min.min()),
        "min_com_support_margin_m": float(support_margin.min()),
        "required_com_support_margin_m": 0.005 if cfg.stage == 2 else 0.0,
        "max_palm_tilt_deg": float(
            np.rad2deg(
                np.arccos((Rotation.from_quat(qpos[:, 3:7], scalar_first=True).apply([0, 1, 0])[:, 2] * -1).clip(-1, 1))
            ).max()
        ),
        "root_height_range_m": float(np.ptp(qpos[:, 2])),
        "support_joint_range_rad": np.ptp(qpos[:, 7:].reshape(count, 5, 4)[:, SUPPORT_FINGERS], axis=0).tolist(),
        "support_surface_xy_range_m": np.ptp(support_surface[:, :, :2], axis=0).max(axis=1).tolist(),
        "support_material_point_xy_range_m": np.ptp(support_material[:, :, :2], axis=0).max(axis=1).tolist(),
        "gesture_tip_z_range_m": np.ptp(tips[:, GESTURE_FINGERS, 2], axis=0).tolist(),
        "loop_joint_error_rad": float(np.abs(qpos[-1, 7:] - qpos[0, 7:]).max()),
        "loop_root_error": float(np.abs(qpos[-1, :7] - qpos[0, :7]).max()),
        "limitations": [
            "Palm rotation is prescribed; stage 2 fits translation. No dynamics, force balance or actuator validation.",
            "Stage 1 pins tip XY; stage 2 targets material contact points. Surface rolling is not eliminated.",
            "Distal-shell or pad contact is allowed; exclusive soft-pad contact is not enforced.",
            "Geometric support and COM projection do not establish dynamic stability.",
            "This is a motion reference, not a trained policy or hardware command stream.",
        ],
    }
    return model, result, summary
