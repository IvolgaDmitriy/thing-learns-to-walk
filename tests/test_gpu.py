"""Optional real CUDA rollout checks for the three imported selected checkpoints."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from thing_learns_to_walk.runner import HandOnPolicyRunner

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("variant", ["flat", "thumb", "raised"])
def test_imported_policy_rolls_out_on_cuda(variant):
    if not torch.cuda.is_available():
        pytest.skip("Torch CUDA unavailable")
    manifest_path = Path("logs/imported") / variant / "import.json"
    if not manifest_path.is_file():
        pytest.skip("Local imported runs are not installed")
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("Warp CUDA unavailable")
    task = f"WujiHand2-Velocity-{variant.capitalize()}"
    manifest = json.loads(manifest_path.read_text())
    checkpoint = manifest_path.parent / manifest["checkpoint"]
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 4
    cfg.commands["twist"].debug_vis = False
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
        runner = HandOnPolicyRunner(wrapped, asdict(load_rl_cfg(task)), device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True})
        policy = runner.get_inference_policy(device="cuda:0")
        assert next(runner.alg.get_policy().parameters()).device.type == "cuda"
        assert env.sim.data.qpos.is_cuda
        assert env.sim.model.body_mass.is_cuda
        assert env.sim.wp_data.qpos.device.is_cuda
        assert env.sim.wp_model.body_mass.device.is_cuda
        env.command_manager.get_term("twist").set_command(0.04)
        with torch.inference_mode():
            obs = wrapped.get_observations()
            assert obs["actor"].shape == (4, 392)
            assert obs["critic"].shape == (4, 96)
            for _ in range(100):
                actions = policy(obs)
                assert actions.shape == (4, 20) and torch.isfinite(actions).all()
                obs, reward, _, _ = wrapped.step(actions)
                assert torch.isfinite(reward).all()
                assert all(torch.isfinite(value).all() for value in obs.values())
    finally:
        env.close()
