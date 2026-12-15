"""Play a policy with Viser joysticks, a native viewer, or a finite headless rollout."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer

from thing_learns_to_walk.playback import HandPlaybackRunner, play_env_cfg
from thing_learns_to_walk.tasks import TASKS
from thing_learns_to_walk.tasks.flat.actor import configure_checkpoint_actor
from thing_learns_to_walk.viewer.viewer import HandVelocityViewer, check_viser_listener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--hand", choices=("right", "left"), default="right")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--agent", choices=("trained", "zero", "random"), default="trained")
    parser.add_argument("--viewer", choices=("viser", "native", "none"), default="viser")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--command", type=float, nargs=3, metavar=("VX", "VY", "YAW"), default=(0, 0, 0))
    parser.add_argument("--heading-hold", action="store_true")
    parser.add_argument("--viser-host", default="127.0.0.1")
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument("--joystick-port", type=int)
    parser.add_argument("--video", type=Path, help="Output directory for a rollout video")
    parser.add_argument("--motion-file", type=Path, help="Override the checkpoint's motion reference")
    args = parser.parse_args()
    if args.agent == "trained" and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--checkpoint must name an existing checkpoint for --agent trained")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.viewer == "none" and args.steps is None:
        parser.error("--viewer none requires --steps")
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.viewer == "viser":
        try:
            check_viser_listener(args.viser_host)
        except RuntimeError as exc:
            parser.error(str(exc))
    configure_torch_backends()
    torch.manual_seed(args.seed)
    right_cfg = TASKS[args.task](num_envs=args.num_envs, play=True)
    right_cfg.seed = args.seed
    motion_cfg = right_cfg.commands.get("motion")
    if args.motion_file is not None and motion_cfg is None:
        parser.error("--motion-file applies only to motion-tracking tasks")
    if motion_cfg is not None:
        archived = args.checkpoint.parent / "motion/reference.npz" if args.checkpoint is not None else None
        if args.motion_file is not None:
            motion_cfg.motion_file = str(args.motion_file)
        elif archived is not None and archived.is_file():
            motion_cfg.motion_file = str(archived)
        motion_cfg.debug_vis = args.viewer != "none"
    twist = right_cfg.commands.get("twist")
    if twist is not None:
        twist.heading_hold = args.heading_hold
        twist.debug_vis = args.viewer != "none"
    elif any(args.command) or args.heading_hold or args.joystick_port is not None:
        parser.error(f"{args.task} does not accept velocity or joystick commands")
    agent = load_rl_cfg(args.task)
    if args.agent == "trained":
        configure_checkpoint_actor(right_cfg, agent, args.checkpoint)
    cfg = play_env_cfg(right_cfg, args.hand)
    env = ManagerBasedRlEnv(cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    viewer = None
    server = None
    command = None
    try:
        if twist is not None:
            command = env.command_manager.get_term("twist")
            command.joystick_port = args.joystick_port
            command.set_command(*args.command)
        if args.video:
            env = VideoRecorder(
                env,
                video_folder=args.video,
                step_trigger=lambda step: step == 0,
                video_length=args.steps or 500,
                disable_logger=True,
            )
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        if args.agent == "trained":
            runner = HandPlaybackRunner(wrapped, asdict(agent), right_cfg, device=args.device)
            runner.load(str(args.checkpoint), load_cfg={"actor": True}, map_location=args.device)
            policy = runner.get_inference_policy(device=args.device)
        else:

            def policy(_obs):
                shape = (wrapped.num_envs, wrapped.num_actions)
                if args.agent == "zero":
                    return torch.zeros(shape, device=args.device)
                return 2 * torch.rand(shape, device=args.device) - 1

        if args.viewer == "none":
            with torch.inference_mode():
                obs = wrapped.get_observations()
                for _ in range(args.steps):
                    actions = policy(obs)
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Policy produced non-finite actions")
                    obs, rewards, _, _ = wrapped.step(actions)
                    if not torch.isfinite(rewards).all() or not all(
                        torch.isfinite(value).all() for value in obs.values()
                    ):
                        raise RuntimeError("Rollout produced non-finite observations or rewards")
            print(f"Completed {args.steps} steps on {env.unwrapped.device}")
        elif args.viewer == "viser":
            import viser

            server = viser.ViserServer(host=args.viser_host, port=args.viser_port, label="Thing learns to walk")
            viewer = HandVelocityViewer(wrapped, policy, viser_server=server)
            viewer.run(num_steps=args.steps)
        else:
            viewer = NativeMujocoViewer(wrapped, policy)
            viewer.run(num_steps=args.steps)
    finally:
        if command is not None:
            command.close_gui()
        if server is not None:
            server.stop()
        env.close()


if __name__ == "__main__":
    main()
