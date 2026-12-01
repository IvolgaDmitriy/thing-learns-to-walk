"""Policy interface metadata shared by training, playback and evaluation."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value):
    if callable(value):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def policy_interface(cfg, actor_model=None) -> dict:
    """Describe inputs, actions, frames, stance, model and actuator timing.

    Baseline and Flat share actor dimensions; reset/controller variants are checked.
    Command sampling ranges are training distributions, not actor tensor semantics.
    """
    robot = cfg.scene.entities["robot"]
    actor = cfg.observations["actor"]
    terms = {}
    for name, term in actor.terms.items():
        data = asdict(term)
        data["func"] = getattr(term.func, "nominal_observation", term.func)
        data.pop("noise", None)  # Training corruption does not change the interface.
        if actor.history_length is not None:
            data["history_length"] = actor.history_length
            data["flatten_history_dim"] = actor.flatten_history_dim
        terms[name] = _plain(data)
    asset_root = Path(__file__).parent / "assets/wuji_hand2"
    assets = {
        str(path.relative_to(asset_root)): file_sha256(path)
        for path in sorted(
            [asset_root / f"mjcf/{cfg.hand_side}.xml", *(asset_root / f"meshes/{cfg.hand_side}").iterdir()]
        )
        if path.suffix in {".xml", ".stl", ".STL"}
    }
    actuators = [_plain(asdict(item)) for item in robot.articulation.actuators]
    nominal_delay = getattr(cfg, "nominal_motor_delay_steps", None)
    if nominal_delay is not None:
        for actuator in actuators:
            if not actuator["delay_min_lag"] <= nominal_delay <= actuator["delay_max_lag"]:
                raise ValueError("Nominal motor delay must lie inside the configured delay envelope")
            actuator["delay_min_lag"] = actuator["delay_max_lag"] = nominal_delay
            actuator["delay_hold_prob"] = 0.0
    interface = {
        "schema_version": 2,
        "mjlab_version": version("mjlab"),
        "joint_order": list(robot.init_state.joint_pos),
        "default_joint_pos": list(robot.init_state.joint_pos.values()),
        "root_pose": [*robot.init_state.pos, *robot.init_state.rot],
        "actor_terms": terms,
        "actor_term_order": list(terms),
        "history_length": actor.history_length,
        "history_order": "mjlab term-major, oldest to newest within each term",
        "actions": _plain(asdict(cfg.actions["joint_pos"])),
        "action_mapping": "bounded_accumulated_tanh_v1",
        "spec_parameters": _plain(getattr(robot.spec_fn, "keywords", {})),
        "actuators": actuators,
        "command_frame": "stance V: q_V = q_palm * q_offset; linear x/y and angular z components",
        "stance_frame_offset": list(cfg.stance_frame_offset),
        "command_units": ["m/s", "m/s", "rad/s"],
        "physics_dt": cfg.sim.mujoco.timestep,
        "decimation": cfg.decimation,
        "assets_sha256": assets,
    }
    activation = getattr(actor_model, "actor_mean_activation", "identity")
    if cfg.policy_variant == "dance":
        motion = cfg.commands["motion"]
        interface["tracking_reference"] = {
            "schema": "wuji_dance_loop_v1",
            "sha256": file_sha256(Path(motion.motion_file)),
            "anchor_body_name": motion.anchor_body_name,
            "body_names": list(motion.body_names),
            "command": "sin_phase, cos_phase, 20 joint positions, 20 joint velocities",
            "phase_wrap": "drop_duplicate_endpoint_then_wrap_without_sim_reset",
            "hand_source": "right",
            "reset_controller": "reference_phase_filter_and_delay_preload_v1",
        }
        interface["command_frame"] = "native palm IMU and fixed-base FK; phase-conditioned joint/gravity reference"
        interface["command_units"] = {"phase": "unitless", "joint_pos": "rad", "joint_vel": "rad/s"}
    if activation != "identity":
        # Nonparametric output transforms cannot be inferred from state shapes.
        interface["actor_mean_activation"] = activation
    return interface


def validate_interface(expected: dict, actual: dict) -> None:
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    if changed:
        raise ValueError(f"Checkpoint policy interface is incompatible: {', '.join(changed)}")


def checkpoint_interface(path: Path, checkpoint: dict) -> dict:
    interface = (checkpoint.get("infos") or {}).get("policy_interface")
    if interface is not None:
        return interface
    sidecar = path.parent / "policy-interface.json"
    if not sidecar.is_file():
        raise ValueError("Checkpoint has no policy interface metadata or verified migration sidecar")
    data = json.loads(sidecar.read_text())
    if data["checkpoints"].get(path.name) != file_sha256(path):
        raise ValueError("Checkpoint SHA-256 differs from its migration sidecar")
    return data["policy_interface"]
