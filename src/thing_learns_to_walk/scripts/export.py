"""Export an actor with frozen normalization and its task-specific deployment configuration."""

import argparse
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import onnx
import torch
import yaml
from mjlab.tasks.registry import load_rl_cfg
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from thing_deploy.policy import JOINTS, TERMS, digest_config, load_policy
from thing_learns_to_walk.hand_adapter import DANCE_ACTOR_TERMS, AdaptedHandPolicy, HandAdapter
from thing_learns_to_walk.playback import play_env_cfg
from thing_learns_to_walk.policy import checkpoint_interface, file_sha256, policy_interface, validate_interface
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.drive import set_uniform_pd_gains
from thing_learns_to_walk.tasks.flat.actor import BOUNDED_MEAN_ACTOR, configure_checkpoint_actor


class AgentLoader(yaml.SafeLoader):
    """Read mjlab's serialized tuples without allowing arbitrary Python objects."""


AgentLoader.add_constructor("tag:yaml.org,2002:python/tuple", AgentLoader.construct_sequence)


def load_export_settings(checkpoint, cfg, agent):
    params = checkpoint.parent / "params"
    if (params / "agent.yaml").is_file():
        saved = yaml.load((params / "agent.yaml").read_text(), Loader=AgentLoader)
        if saved["actor"]["class_name"] not in ("MLPModel", BOUNDED_MEAN_ACTOR):
            raise ValueError("Unsupported saved actor class")
        for name in ("hidden_dims", "activation", "distribution_cfg", "obs_normalization"):
            setattr(agent.actor, name, saved["actor"][name])
        agent.obs_groups = saved["obs_groups"]
        agent.clip_actions = saved["clip_actions"]
    if list(agent.obs_groups["actor"]) != ["actor"]:
        raise ValueError("Unsupported actor observation groups")
    if (params / "env.yaml").is_file():
        # BaseLoader reads scalar text and never executes serialized training functions.
        saved = yaml.load((params / "env.yaml").read_text(), Loader=yaml.BaseLoader)
        if saved["policy_variant"] != cfg.policy_variant or saved["hand_side"] != "right":
            raise ValueError("Run configuration does not describe the selected right-trained policy")
        spec = saved["scene"]["entities"]["robot"]["spec_fn"]["state"][2]
        if "kp" in spec or "kd" in spec:
            kp, kd = float(spec["kp"]), float(spec["kd"])
            if not np.isfinite([kp, kd]).all() or kp <= 0 or kd < 0:
                raise ValueError("Invalid saved uniform PD gains")
            set_uniform_pd_gains(cfg, kp=kp, kd=kd, preserve_stance_preload=cfg.policy_variant == "flat")
        if "twist" in cfg.commands:
            twist = cfg.commands["twist"]
            twist.limits = tuple(map(float, saved["commands"]["twist"]["limits"]))
            twist.max_linear_speed = float(saved["commands"]["twist"]["max_linear_speed"])
            twist.validate()
        if "motion" in cfg.commands:
            archived = checkpoint.parent / "motion/reference.npz"
            cfg.commands["motion"].motion_file = str(
                archived if archived.is_file() else saved["commands"]["motion"]["motion_file"]
            )
            drive = cfg.scene.entities["robot"].articulation.actuators[0]
            recorded_drive = saved["scene"]["entities"]["robot"]["articulation"]["actuators"][0]
            for name in ("kp", "kd", "cutoff_hz"):
                value = float(recorded_drive[name])
                if not np.isfinite(value) or value < 0 or (name != "kd" and value == 0):
                    raise ValueError("Invalid saved dance drive settings")
                setattr(drive, name, value)


def export_dance_assets(bundle, cfg, model, config):
    from thing_deploy.dance_policy import PalmKinematics
    from thing_learns_to_walk.tasks.dance.motion import read_reference

    motion_file = Path(cfg.commands["motion"].motion_file)
    body_names = [model.body(index).name for index in range(1, model.nbody)]
    joint_ids = [model.joint(name).id for name in JOINTS]
    arrays = read_reference(motion_file, JOINTS, body_names, model.jnt_range[joint_ids], config["period_s"])
    right_model = cfg.scene.entities["robot"].spec_fn().compile()
    right_data = mujoco.MjData(right_model)
    qadr = [int(right_model.joint(name).qposadr[0]) for name in JOINTS]
    tips = [right_model.site(f"right_finger{finger}_tip").id for finger in range(1, 6)]
    for frame in np.unique(np.linspace(0, len(arrays["joint_pos"]) - 1, 9, dtype=int)):
        right_data.qpos[:3] = arrays["body_pos_w"][frame, 0]
        right_data.qpos[3:7] = arrays["body_quat_w"][frame, 0]
        right_data.qpos[qadr] = arrays["joint_pos"][frame]
        mujoco.mj_kinematics(right_model, right_data)
        np.testing.assert_allclose(right_data.xpos[1:], arrays["body_pos_w"][frame], atol=2e-5, rtol=0)
        np.testing.assert_allclose(right_data.site_xpos[tips], arrays["tip_pos_w"][frame], atol=2e-5, rtol=0)
    kinematics_file = bundle / "kinematics.npz"
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    palm = model.body("right_palm_link").id
    palm_rotation = data.xmat[palm].reshape(3, 3)
    physical_tips = [model.site(f"right_finger{finger}_tip").id for finger in range(1, 6)]
    if not np.all(model.jnt_type[joint_ids] == mujoco.mjtJoint.mjJNT_HINGE):
        raise ValueError("Dance FK requires 20 hinge joints")
    for finger in range(5):
        chain = [int(model.jnt_bodyid[j]) for j in joint_ids[4 * finger : 4 * finger + 4]]
        for parent, child in zip([palm, *chain], [*chain, int(model.site_bodyid[physical_tips[finger]])], strict=True):
            while child and child != parent:
                child = int(model.body_parentid[child])
            if child != parent:
                raise ValueError("Dance FK requires independent serial finger chains")
    np.savez_compressed(
        kinematics_file,
        axes=(data.xaxis[joint_ids] @ palm_rotation).reshape(5, 4, 3),
        anchors=((data.xanchor[joint_ids] - data.xpos[palm]) @ palm_rotation).reshape(5, 4, 3),
        home=model.qpos0[model.jnt_qposadr[joint_ids]].reshape(5, 4),
        tips=(data.site_xpos[physical_tips] - data.xpos[palm]) @ palm_rotation,
    )
    kinematics = PalmKinematics(kinematics_file)
    for frame in np.unique(np.linspace(0, len(arrays["joint_pos"]) - 1, 25, dtype=int)):
        q = arrays["joint_pos"][frame].astype(np.float32)
        data.qpos[model.jnt_qposadr[joint_ids]] = q
        mujoco.mj_kinematics(model, data)
        expected = (data.site_xpos[physical_tips] - data.xpos[palm]) @ data.xmat[palm].reshape(3, 3)
        np.testing.assert_allclose(kinematics.positions(q), expected, atol=1e-8, rtol=0)
    quaternions = arrays["body_quat_w"][:, 0].copy()
    if config["hand"] == "left":
        quaternions *= [1, -1, 1, -1]
    gravity = []
    rotation = np.empty(9)
    for quat in quaternions:
        mujoco.mju_quat2Mat(rotation, quat)
        gravity.append(rotation.reshape(3, 3).T @ [0, 0, -1])
    motion_path = bundle / "motion.npz"
    np.savez_compressed(
        motion_path,
        joint_pos=arrays["joint_pos"],
        joint_vel=arrays["joint_vel"],
        gravity=np.asarray(gravity),
        tips=np.asarray([kinematics.positions(q) for q in arrays["joint_pos"]]),
    )
    config["kinematics"] = {
        "file": kinematics_file.name,
        "sha256": file_sha256(kinematics_file),
        "source_mujoco_version": mujoco.__version__,
        "scheme": "space_hinge_poe_v1",
    }
    config["motion"] = {
        "file": motion_path.name,
        "sha256": file_sha256(motion_path),
        "source_sha256": file_sha256(motion_file),
        "frames": len(quaternions),
        "fps": 1 / config["period_s"],
    }


def export(task, checkpoint, output, hand):
    if task not in ("WujiHand2-Flat", "WujiHand2-GetUp", "WujiHand2-Dance"):
        raise ValueError("Export supports Flat, GetUp and Dance")
    cfg = TASKS[task](num_envs=1, play=True)
    agent = load_rl_cfg(task)
    load_export_settings(checkpoint, cfg, agent)
    configure_checkpoint_actor(cfg, agent, checkpoint)
    dancing = cfg.policy_variant == "dance"
    obs = torch.zeros(1, 584 if dancing else 392)
    actor_cfg = agent.actor
    actor = resolve_callable(actor_cfg.class_name)(
        TensorDict({"actor": obs}, batch_size=[1]),
        agent.obs_groups,
        "actor",
        20,
        hidden_dims=actor_cfg.hidden_dims,
        activation=actor_cfg.activation,
        obs_normalization=actor_cfg.obs_normalization,
        distribution_cfg=actor_cfg.distribution_cfg.copy(),
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    interface = policy_interface(cfg, actor)
    validate_interface(interface, checkpoint_interface(checkpoint, state))
    actor.load_state_dict(state["actor_state_dict"], strict=True)
    expected_terms = DANCE_ACTOR_TERMS if dancing else TERMS
    if (
        tuple(interface["actor_term_order"]) != expected_terms
        or interface["joint_order"] != JOINTS
        or agent.clip_actions != 1
    ):
        raise ValueError("Unsupported actor interface")
    physical = play_env_cfg(cfg, hand)
    robot = physical.scene.entities["robot"]
    spec = robot.spec_fn()
    drive = robot.articulation.actuators[0]
    if dancing:
        # Match DancePositionActuator.edit_spec, which runs after the model factory.
        for actuator in spec.actuators:
            actuator.gainprm[0] = drive.kp
            actuator.biasprm[1:3] = (-drive.kp, -drive.kd)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    palm = data.body("right_palm_link").xmat.reshape(3, 3)
    imu = data.site("right_wrist_imu_frame").xmat.reshape(3, 3)
    joints = [model.joint(name) for name in JOINTS]
    if not np.allclose(model.actuator_gear, np.tile([1, 0, 0, 0, 0, 0], (20, 1))):
        raise ValueError("Deployment requires direct joint transmissions for physical PD gains")
    kp, kd = model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 2]
    if not np.allclose(model.actuator_biasprm[:, 1], -kp) or np.any(kp <= 0) or np.any(kd < 0):
        raise ValueError("Expected positive joint-space position PD gains")
    config = {
        "controller": {"flat": "flat_velocity_v1", "get_up": "getup_position_v1", "dance": "dance_tracking_v1"}[
            cfg.policy_variant
        ],
        "task": task,
        "hand": hand,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "joint_order": JOINTS,
        "observation_order": list(expected_terms),
        "history": interface["history_length"],
        "action_scale": interface["actions"]["scale"],
        "period_s": interface["physics_dt"] * interface["decimation"],
        "drive_period_s": interface["physics_dt"],
        "cutoff_hz": drive.cutoff_hz,
        "policy_kp_nm_per_rad": kp.tolist(),
        "policy_kd_nm_s_per_rad": kd.tolist(),
        "gain_source": "Nominal compiled checkpoint model; before episode domain randomization",
        "command_limits": list(cfg.commands["twist"].limits) if "twist" in cfg.commands else [0.0, 0.0, 0.0],
        "max_linear_speed": cfg.commands["twist"].max_linear_speed if "twist" in cfg.commands else 0.0,
        "nominal_rad": interface["default_joint_pos"],
        "min_rad": [float(j.range[0]) for j in joints],
        "max_rad": [float(j.range[1]) for j in joints],
        "max_effort_nm": [float(min(-model.jnt_actfrcrange[j.id][0], model.jnt_actfrcrange[j.id][1])) for j in joints],
        "max_speed_rad_s": [2.5 if name.endswith("joint2") else 2.8 for name in JOINTS],
        "imu_to_palm": (palm.T @ imu).tolist(),
        "stance_frame_offset_wxyz": list(physical.stance_frame_offset),
    }
    profile = "dance" if dancing else "walking"
    adapter = HandAdapter(hand, interface["history_length"], profile)
    frozen = AdaptedHandPolicy(actor.as_jit(), adapter)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new bundle directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        if dancing:
            export_dance_assets(bundle, cfg, model, config)
        path = bundle / "policy.onnx"
        torch.onnx.export(
            frozen,
            (obs,),
            str(path),
            input_names=["observation"],
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, {"config_sha256": digest_config(config)})
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        manifest = bundle / "config.yaml"
        config["onnx_sha256"] = file_sha256(path)
        manifest.write_text(yaml.safe_dump(config, sort_keys=False))
        runtime = load_policy(manifest)
        generator = torch.Generator().manual_seed(42)
        for sample in (
            obs,
            torch.randn(obs.shape, generator=generator),
            torch.randn(obs.shape, generator=generator) * 0.1,
        ):
            result = runtime.session.run(["action"], {"observation": sample.numpy()})[0]
            with torch.inference_mode():
                raw = adapter.observations_to_policy(sample)
                reference = actor.eval()(TensorDict({"actor": raw}, batch_size=[1])).numpy()
            np.testing.assert_allclose(result, reference, atol=2e-5, rtol=2e-5)
        bundle.rename(output)
    print(f"Exported and verified {task} ({hand}) in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["WujiHand2-Flat", "WujiHand2-GetUp", "WujiHand2-Dance"])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hand", choices=("right", "left"), default="right")
    args = parser.parse_args()
    export(args.task, args.checkpoint, args.output, args.hand)
