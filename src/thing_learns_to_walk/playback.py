"""Build either physical hand around an unchanged right-hand policy interface."""

import copy
from functools import partial

import torch

from .hand_adapter import (
    ACTOR_TERMS,
    BALANCE_ACTOR_TERMS,
    BALANCE_HISTORY_LENGTH,
    DANCE_ACTOR_TERMS,
    AdaptedHandPolicy,
    HandAdapter,
    HandSide,
)
from .policy import policy_interface, validate_interface
from .runner import HandOnPolicyRunner
from .tasks.baseline.locomotion import mirror_root
from .tasks.baseline.robot import floating_hand_spec
from .tasks.drive import uniform_pd_hand_spec
from .tasks.ok.robot import scaled_hand_spec


def play_env_cfg(right_cfg, hand: HandSide = "right"):
    """Reflect the right task's stance, without settling or training a left task."""
    if hand not in ("right", "left"):
        raise ValueError(f"Unknown hand side: {hand}")
    if right_cfg.hand_side != "right":
        raise ValueError("Playback requires a canonical right-hand configuration")
    cfg = copy.deepcopy(right_cfg)
    if hand == "right":
        return cfg
    cfg.hand_side = "left"
    robot = cfg.scene.entities["robot"]
    keywords = dict(robot.spec_fn.keywords)
    if (
        robot.spec_fn.func not in (floating_hand_spec, uniform_pd_hand_spec, scaled_hand_spec)
        or keywords.get("hand_side", "right") != "right"
    ):
        raise ValueError("Expected the canonical floating right-hand model")
    robot.spec_fn = partial(robot.spec_fn.func, **{**keywords, "hand_side": "left"})
    root = mirror_root((*robot.init_state.pos, *robot.init_state.rot))
    robot.init_state.pos, robot.init_state.rot = root[:3], root[3:]
    reference = cfg.events["reset"].params["reference"]
    reference["root"] = list(mirror_root(reference["root"]))
    reference["frame_offset"] = list(mirror_root((0, 0, 0, *reference["frame_offset"]))[3:])
    cfg.stance_frame_offset = tuple(reference["frame_offset"])
    reference["footprint"] = [[x, -y, z] for x, y, z in reference["footprint"]]
    # Reward and fall terms use the selected physical hand's stance frame.
    for terms in (cfg.rewards, cfg.terminations):
        for term in terms.values():
            if "offset" in term.params:
                term.params["offset"] = list(mirror_root((0, 0, 0, *term.params["offset"]))[3:])
    if "footprint" in cfg.rewards:
        cfg.rewards["footprint"].params["reference"] = reference["footprint"]
    return cfg


class HandPlaybackRunner(HandOnPolicyRunner):
    """Use mjlab's checkpoint loader, validating both physical and actor interfaces."""

    def __init__(self, env, train_cfg, right_cfg, device="cpu"):
        if train_cfg.get("initial_checkpoint") is not None or train_cfg.get("resume"):
            raise ValueError("Playback loads its explicit checkpoint; resume is a training option")
        physical_cfg = env.unwrapped.cfg
        expected = play_env_cfg(right_cfg, physical_cfg.hand_side)
        validate_interface(policy_interface(expected), policy_interface(physical_cfg))
        actor = right_cfg.observations["actor"]
        if right_cfg.policy_variant in ("dance", "ok"):
            self.actor_profile, terms, history = right_cfg.policy_variant, DANCE_ACTOR_TERMS, 4
        elif right_cfg.policy_variant in ("balance", "balance_v2", "balance_v3"):
            self.actor_profile, terms, history = "balance", BALANCE_ACTOR_TERMS, BALANCE_HISTORY_LENGTH
        elif right_cfg.policy_variant in ("balance_v4", "balance_v5"):
            self.actor_profile, terms, history = "balance", BALANCE_ACTOR_TERMS, 1
        else:
            self.actor_profile, terms, history = "walking", ACTOR_TERMS, 8
        if tuple(actor.terms) != terms or actor.history_length != history or not actor.flatten_history_dim:
            raise ValueError("Hand playback requires the task's canonical term-major actor history")
        self.actor_history_length = history
        super().__init__(env, train_cfg, device=device)
        # The physical left model is checked above. Checkpoint weights must still
        # match the full right interface, including its assets, stance and timing.
        self.interface = policy_interface(right_cfg, self.alg.get_policy())

    def learn(self, *args, **kwargs):
        raise RuntimeError("HandPlaybackRunner is inference-only; train on the right hand")

    def get_inference_policy(self, device=None):
        actor = super().get_inference_policy(device=device)
        adapter = HandAdapter(self.env.unwrapped.cfg.hand_side, self.actor_history_length, self.actor_profile).to(
            device or self.device
        )
        if actor.is_recurrent:
            # The TorchScript export stores one world's state. Use native
            # batched inference and handle both viewer resets and auto-resets.
            actor.reset()

            @torch.inference_mode()
            def recurrent_policy(observations):
                actor.reset(self.env.episode_length_buf == 0)
                raw = adapter.observations_to_policy(observations["actor"])
                return adapter.actions_from_policy(actor({"actor": raw}))

            return recurrent_policy

        frozen = AdaptedHandPolicy(actor.as_jit(), adapter)

        def policy(observations):
            return frozen(observations["actor"])

        return policy
