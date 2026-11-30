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
from thing_learns_to_walk.hand_adapter import AdaptedHandPolicy, HandAdapter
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


def export(task, checkpoint, output, hand):
    if task not in ("WujiHand2-Flat", "WujiHand2-GetUp"):
        raise ValueError("Export supports Flat and GetUp")
    cfg = TASKS[task](num_envs=1, play=True)
    agent = load_rl_cfg(task)
    load_export_settings(checkpoint, cfg, agent)
    configure_checkpoint_actor(cfg, agent, checkpoint)
    obs = torch.zeros(1, 392)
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
    if tuple(interface["actor_term_order"]) != TERMS or interface["joint_order"] != JOINTS or agent.clip_actions != 1:
        raise ValueError("Unsupported actor interface")
    physical = play_env_cfg(cfg, hand)
    robot = physical.scene.entities["robot"]
    model = robot.spec_fn().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    palm = data.body("right_palm_link").xmat.reshape(3, 3)
    imu = data.site("right_wrist_imu_frame").xmat.reshape(3, 3)
    joints = [model.joint(name) for name in JOINTS]
    drive = robot.articulation.actuators[0]
    if not np.allclose(model.actuator_gear, np.tile([1, 0, 0, 0, 0, 0], (20, 1))):
        raise ValueError("Deployment requires direct joint transmissions for physical PD gains")
    kp, kd = model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 2]
    if not np.allclose(model.actuator_biasprm[:, 1], -kp) or np.any(kp <= 0) or np.any(kd < 0):
        raise ValueError("Expected positive joint-space position PD gains")
    config = {
        "controller": "flat_velocity_v1" if cfg.policy_variant == "flat" else "getup_position_v1",
        "task": task,
        "hand": hand,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": file_sha256(checkpoint),
        "joint_order": JOINTS,
        "observation_order": list(TERMS),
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
    frozen = AdaptedHandPolicy(actor.as_jit(), HandAdapter(hand))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new bundle directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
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
        for sample in (obs, torch.randn(1, 392, generator=generator), torch.randn(1, 392, generator=generator) * 0.1):
            result = runtime.session.run(["action"], {"observation": sample.numpy()})[0]
            with torch.inference_mode():
                raw = HandAdapter(hand).observations_to_policy(sample)
                reference = actor.eval()(TensorDict({"actor": raw}, batch_size=[1])).numpy()
            np.testing.assert_allclose(result, reference, atol=2e-5, rtol=2e-5)
        bundle.rename(output)
    print(f"Exported and verified {task} ({hand}) in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["WujiHand2-Flat", "WujiHand2-GetUp"])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hand", choices=("right", "left"), default="right")
    args = parser.parse_args()
    export(args.task, args.checkpoint, args.output, args.hand)
