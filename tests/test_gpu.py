"""Native checkpoint round trips and both-hand inference with CUDA physics."""

from dataclasses import asdict

import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.playback import HandPlaybackRunner, play_env_cfg
from thing_learns_to_walk.runner import HandOnPolicyRunner

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    ("name", "actor_size", "critic_size"),
    [
        ("Baseline", 392, 96),
        ("Flat", 392, 295),
        ("GetUp", 392, 295),
        ("Dance", 584, 367),
        ("OK", 584, 185),
        ("Balance", 1104, 279),
        ("Balance-v2", 1104, 279),
        ("Balance-v3", 1104, 279),
        ("Balance-v4", 69, 280),
        ("Balance-v5", 69, 280),
    ],
)
@pytest.mark.parametrize("hand", ["right", "left"])
def test_native_policy_rolls_out_on_cuda(name, actor_size, critic_size, hand, tmp_path, request):
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA unavailable")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("Warp CUDA unavailable")
    task = f"WujiHand2-{name}"
    right_cfg = load_env_cfg(task, play=True)
    if "motion" in right_cfg.commands:
        if name == "Dance":
            right_cfg.commands["motion"].motion_file = str(request.getfixturevalue("dance_motion_file"))
        right_cfg.commands["motion"].debug_vis = False
    right_cfg.scene.num_envs = 4
    if "twist" in right_cfg.commands:
        right_cfg.commands["twist"].debug_vis = False
    source_env = ManagerBasedRlEnv(right_cfg, device="cuda:0")
    checkpoint = tmp_path / "model.pt"
    try:
        source = HandOnPolicyRunner(
            RslRlVecEnvWrapper(source_env, clip_actions=1.0), asdict(load_rl_cfg(task)), device="cuda:0"
        )
        source.save(str(checkpoint))
    finally:
        source_env.close()
    cfg = play_env_cfg(right_cfg, hand)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
        runner = HandPlaybackRunner(wrapped, asdict(load_rl_cfg(task)), right_cfg, device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True})
        policy = runner.get_inference_policy(device="cuda:0")
        before = {key: value.clone() for key, value in runner.alg.get_policy().state_dict().items()}
        assert next(runner.alg.get_policy().parameters()).device.type == "cuda"
        assert env.sim.data.qpos.is_cuda
        assert env.sim.model.body_mass.is_cuda
        assert env.sim.wp_data.qpos.device.is_cuda
        assert env.sim.wp_model.body_mass.device.is_cuda
        if name in ("Dance", "OK"):
            gains = env.sim.model.actuator_gainprm[..., 0]
            bias = env.sim.model.actuator_biasprm
            torch.testing.assert_close(gains, torch.ones_like(gains), rtol=0, atol=0)
            torch.testing.assert_close(bias[..., 1], -torch.ones_like(gains), rtol=0, atol=0)
            torch.testing.assert_close(bias[..., 2], torch.full_like(gains, -0.03), rtol=0, atol=0)
        if "twist" in right_cfg.commands:
            env.command_manager.get_term("twist").set_command(0.04)
        with torch.inference_mode():
            obs = wrapped.get_observations()
            assert obs["actor"].shape == (4, actor_size)
            assert obs["critic"].shape == (4, critic_size)
            for _ in range(100):
                motion = env.command_manager.get_term("motion") if name in ("Dance", "OK") else None
                phase = motion.time_steps.clone() if motion is not None else None
                actions = policy(obs)
                assert actions.shape == (4, 20) and torch.isfinite(actions).all()
                obs, reward, done, _ = wrapped.step(actions)
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in obs.values())
                if motion is not None:
                    active = ~done.bool()
                    expected = (
                        (phase + 1) % motion.motion.time_step_total
                        if name == "Dance"
                        else (phase + 1).clamp_max(motion.motion.time_step_total - 1)
                    )
                    torch.testing.assert_close(motion.time_steps[active], expected[active])
                    assert (motion.time_steps[~active] == 0).all()
        for key, value in runner.alg.get_policy().state_dict().items():
            torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    finally:
        env.close()
