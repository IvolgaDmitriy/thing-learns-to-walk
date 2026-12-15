# OK gesture

`WujiHand2-OK` starts lying on the table, rises onto its wrist flange with the
fingers together, then forms and holds the recorded OK gesture. The thumb and
index finger make a ring while the other three fingers stay slightly bent.

## Play the trained policy

Run the bundled policy from the repository root. The default viewer opens
on [localhost port 8080](http://127.0.0.1:8080).

```bash
uv sync --locked
uv run --locked walk-play WujiHand2-OK --checkpoint checkpoints/ok/model.pt

# Simulate the left hand with the same right-trained actor.
uv run --locked walk-play WujiHand2-OK --checkpoint checkpoints/ok/model.pt --hand left

# Finite CPU playback without the browser viewer.
uv run --locked walk-play WujiHand2-OK --checkpoint checkpoints/ok/model.pt \
  --device cpu --viewer none --steps 700
```

On Apple Silicon, playback and evaluation use the CPU. On Linux with CUDA,
add `--device cpu` to run the same policy on the CPU.

The checkpoint includes its reference at
[`checkpoints/ok/motion/reference.npz`](../checkpoints/ok/motion/reference.npz).
Training from the repository root uses the same clip. It has 501 frames
at 50 Hz. It lasts 10 seconds and holds the final frame indefinitely.
The gesture transition starts at 4 seconds and finishes around 6.5 seconds.
Loading checks the reference hash against the checkpoint. Another gesture
requires a compatible checkpoint.

## Train and evaluate

```bash
uv run --locked walk-train WujiHand2-OK \
  --agent.run-name ok-v1 --agent.max-iterations 8000

uv run --locked walk-evaluate WujiHand2-OK \
  --checkpoint checkpoints/ok/model.pt --seconds 16 --num-trials 4 \
  --output logs/evaluation/ok

# Fixed full domain randomization, with every trial starting from lying.
uv run --locked walk-evaluate WujiHand2-OK \
  --checkpoint checkpoints/ok/model.pt --seconds 16 --num-trials 32 \
  --randomization-level 1 --output logs/evaluation/ok-dr
```

Each evaluation starts from frame zero and scores only the first episode.
In `evaluation.json`, `first_held_gesture_s` records when the hand first
held the target pose on its flange for half a second. Compare
`success_fraction` with `standing_at_end_fraction` to see how often the
hand kept the pose. The per-step trace is in `tracking-trace.npz`.

New training runs are written under `logs/rsl_rl/wuji_hand2_ok/`. Training uses the
right hand, native mjlab PPO and the existing motion-tracking runner. With
24 policy steps per iteration the first 3000 iterations use nominal physics,
the next 1000 ramp up randomization, and the final 4000 use full strength.
Eighty percent of reset samples start from lying, five percent start at the
final hold, and the remainder use adaptive reference sampling.

## Hand mass and randomization

The WujiHand 2 available for hardware experiments weighed **868 g** on the
scale. This is the mass of the hand itself. OK uses that measurement as the
nominal mass for training and playback, with no added payload.

The original MuJoCo model totals 687.8 g. To match the measured total, the
[OK model](../src/thing_learns_to_walk/tasks/ok/robot.py) keeps the modeled
mount at 69 g and scales the palm and finger masses and inertias by
`(868 − 69) / (687.8 − 69) ≈ 1.291`. This distribution is an approximation
because only the complete hand was weighed.

Full-strength randomization varies total mass from 694.4 to 1041.6 g, redistributes
non-mount segment mass by factors of 0.65–1.35, and shifts local inertial
positions by up to 25 mm in the palm and 5 mm in finger bodies. Friction
varies independently across the five fingers and palm within 0.25–1.8,
and the flange within 0.15–1.5. Contact time constants vary over 8–25 ms
and damping ratios over 0.8–1.2. Native solver safety limits still apply.
From 4 seconds onward the inter-finger contact penalty exempts the thumb
and index finger pair so the hand can form the ring.

The [actor](policy-interface.md) has 584 inputs and 20 actions, with four
samples of history per term. During the rise, the controller limits the
middle finger's flexion relative to the other fingers. It releases this
constraint using reference time, joint encoders, gravity and angular
velocity. Only the rewards, metrics and critic use simulated contacts.

## Included policy and implementation

`checkpoints/ok/model.pt` is the final checkpoint at iteration 7999 of the
8000-iteration training run. `env.yaml` and `agent.yaml` record the training
settings. The original experiment name was `wuji_hand2_flange_mat`.

The [OK configuration](../src/thing_learns_to_walk/tasks/ok/env_cfg.py)
builds on a fresh Baseline scene. Both training and playback read the clip
to compute the actor's reference joint angles, velocities, palm orientation
and fingertip errors at every step.
