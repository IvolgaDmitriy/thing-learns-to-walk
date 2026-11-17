# SPDX-License-Identifier: MIT
"""Preserve real cycles even if another short contact occurs before the policy tick."""

from types import SimpleNamespace

import torch

from thing_learns_to_walk.tasks.velocity.step_contact import StepCycles
from thing_learns_to_walk.tasks.velocity.thumb import ThumbClearance, ThumbStepCycleCost


def test_substep_counter_retains_long_flight_followed_by_short_bounce():
    cycles = StepCycles((2, 1), "cpu")
    touch = torch.ones(2, 1, dtype=torch.bool)
    force = torch.zeros(2, 1, 3)
    force[..., 2] = 1
    air = torch.zeros(2, 1)
    cycles.update(touch, force, air)
    # World 0 takes a true flight. World 1 touches every other physics step.
    for step in range(12):
        touch[0] = False
        touch[1] = step % 2 == 0
        air = torch.where(touch, 0, air + 0.005)
        cycles.update(touch, force * touch[..., None], air)
    touch[:] = True
    air.zero_()
    cycles.update(touch, force * 0.05, air)  # Gentle first touch; pending load.
    cycles.update(touch, force, air)
    assert cycles.count[:, 0].tolist() == [1, 0]
    # A 5 ms bounce overwrites a usual sensor's last_air_time but not the count.
    touch[:] = False
    air[:] = 0.005
    cycles.update(touch, force * 0, air)
    touch[:] = True
    air.zero_()
    cycles.update(touch, force, air)
    assert cycles.count[:, 0].tolist() == [1, 0]
    for _ in range(10):
        cycles.update(touch, force, air)
    assert cycles.count[:, 0].tolist() == [1, 0]


def test_initial_hover_and_partial_reset_cannot_create_steps():
    cycles = StepCycles((2, 1), "cpu")
    cycles.update(torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 1, 3), torch.ones(2, 1))
    cycles.update(torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1, 3), torch.zeros(2, 1))
    assert not cycles.count.any()
    cycles.count[1] = 3
    cycles.reset(torch.tensor([0]))
    assert not cycles.support_seen[0] and cycles.support_seen[1]
    assert cycles.count[1] == 3


def test_clock_consumes_new_counts_once_and_rebases_at_command_changes():
    env, command, _ = physical_env()
    counts = torch.zeros(2, 5, dtype=torch.long)
    env.scene["finger_contact"].cycles = SimpleNamespace(count=counts)
    term = ThumbStepCycleCost(None, env)
    for _ in range(150):
        term(env)
    assert term(env).eq(1).all()
    counts[0, 0] += 1
    torch.testing.assert_close(term(env), torch.tensor([0.0, 1.0]))
    for _ in range(150):
        term(env)
    assert term(env).eq(1).all()
    command[0] = 0
    assert term(env)[0] == 0
    counts[0, 0] += 1
    command[0, 0] = -0.04
    assert term(env)[0] == 0
    term.reset(torch.tensor([1]))
    counts[1] = 0
    assert not term(env).any()


def physical_env():
    env, command, contact = environment()
    contact.current_contact_time = torch.ones(2, 5)
    contact.current_air_time = torch.zeros(2, 5)
    contact.last_air_time = torch.zeros(2, 5)
    sensor = env.scene["finger_contact"]
    sensor.compute_first_contact = lambda dt: (
        (contact.current_contact_time > 0) & (contact.current_contact_time <= dt + 1e-6)
    )
    return env, command, contact


def test_collision_clearance_handles_rotation_and_multiple_meshes():
    term = object.__new__(ThumbClearance)
    term.ids = [0, 1]
    term.vertices = [torch.tensor([[0.0, 0.0, -0.01], [0.0, 0.0, 0.01]])] * 2
    term.up = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    term_scene = type("Scene", (dict,), {})
    scene = term_scene(
        robot=SimpleNamespace(
            data=SimpleNamespace(
                geom_pos_w=torch.tensor([[[0.0, 0.0, 0.02], [0.0, 0.0, 0.015]], [[0.0, 0.0, 0.02], [0.0, 0.0, 0.015]]]),
                geom_quat_w=torch.tensor(
                    [
                        [[1.0, 0, 0, 0], [1.0, 0, 0, 0]],
                        [[0.70710678, 0, 0.70710678, 0], [0.70710678, 0, 0.70710678, 0]],
                    ]
                ),
            )
        )
    )
    scene.env_origins = torch.zeros(2, 3)
    torch.testing.assert_close(term(SimpleNamespace(scene=scene)), torch.tensor([0.005, 0.015]))


def environment(n=2):
    command = torch.tensor([[0.04, 0, 0.0]]).repeat(n, 1)
    contact = SimpleNamespace(found=torch.ones(n, 5), force=torch.zeros(n, 5, 3))
    contact.force[:, :, 2] = 1
    return (
        SimpleNamespace(
            num_envs=n,
            device="cpu",
            step_dt=0.02,
            common_step_counter=120000,
            command_manager=SimpleNamespace(get_command=lambda _: command),
            scene={"finger_contact": SimpleNamespace(data=contact)},
        ),
        command,
        contact,
    )
