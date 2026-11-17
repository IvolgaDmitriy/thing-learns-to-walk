# SPDX-License-Identifier: MIT
import math

import torch

from thing_learns_to_walk.tasks.velocity.heading import HeadingHold


def test_partial_command_update_preserves_other_worlds_correction(monkeypatch):
    from thing_learns_to_walk.tasks.velocity import mdp

    term = object.__new__(mdp.HandVelocityCommand)
    term._heading_hold = HeadingHold(2, "cpu")
    term._held_command = torch.tensor([[0.04, 0, 0]]).repeat(2, 1)
    term._command = term._held_command.clone()
    term._held = torch.ones(2, dtype=torch.bool)
    term._has_held_command = True
    term._env = None
    heading = torch.tensor([0.0, 1.0])
    monkeypatch.setattr(mdp, "walking_heading", lambda _: heading)
    term._apply_heading_hold()
    heading += 0.1
    term._apply_heading_hold()
    torch.testing.assert_close(term.command[:, 2], torch.tensor([-0.1, -0.1]))
    heading[0] += 0.1
    term._apply_heading_hold(torch.tensor([0]))
    torch.testing.assert_close(term.command[:, 2], torch.tensor([-0.15, -0.1]))
    torch.testing.assert_close(term.requested_command, term._held_command)


def test_command_reset_defers_reference_capture_until_forward(monkeypatch):
    from mjlab.managers import CommandTerm

    from thing_learns_to_walk.tasks.velocity.mdp import HandVelocityCommand

    hold = HeadingHold(2, "cpu")
    command = torch.tensor([[0.04, 0, 0]]).repeat(2, 1)
    enabled = torch.ones(2, dtype=torch.bool)
    hold.apply(command, torch.tensor([0.0, 1.0]), enabled)
    term = object.__new__(HandVelocityCommand)
    term._heading_hold = hold

    def parent_reset(self, env_ids):
        # mjlab resamples commands before refreshing derived poses with forward().
        hold.apply(command, torch.tensor([0.0, 1.0]), enabled, env_ids)
        return {"metric": 1.0}

    monkeypatch.setattr(CommandTerm, "reset", parent_reset)
    assert term.reset(torch.tensor([0])) == {"metric": 1.0}
    assert hold.active.tolist() == [False, True]
    after_forward = torch.tensor([2.0, 1.1])
    corrected = hold.apply(command, after_forward, enabled)
    torch.testing.assert_close(corrected[:, 2], torch.tensor([0.0, -0.1]))


def test_heading_hold_wraps_error_and_preserves_explicit_turn_and_stop():
    hold = HeadingHold(3, "cpu")
    command = torch.tensor([[0.04, 0, 0], [0, 0, 0.3], [0, 0, 0]])
    enabled = torch.ones(3, dtype=torch.bool)
    heading = torch.tensor([math.pi - 0.02, 1, 2])
    torch.testing.assert_close(hold.apply(command, heading, enabled), command)
    heading[:] = torch.tensor([-math.pi + 0.02, 2, 3])
    result = hold.apply(command, heading, enabled)
    torch.testing.assert_close(result[0], torch.tensor([0.04, 0, -0.04]))
    torch.testing.assert_close(result[1:], command[1:])
    torch.testing.assert_close(command[:, 2], torch.tensor([0, 0.3, 0]))
    heading[0] = 1
    assert hold.apply(command, heading, enabled)[0, 2] == 0.15


def test_stop_or_turn_releases_heading_and_partial_reset_is_independent():
    hold = HeadingHold(3, "cpu")
    command = torch.tensor([[0.04, 0, 0]]).repeat(3, 1)
    enabled = torch.tensor([True, True, False])
    heading = torch.tensor([0.0, 1.0, 2.0])
    hold.apply(command, heading, enabled)
    heading += 0.1
    result = hold.apply(command, heading, enabled)
    torch.testing.assert_close(result[:, 2], torch.tensor([-0.1, -0.1, 0]))
    hold.reset(torch.tensor([0]))
    result = hold.apply(command, heading, enabled)
    torch.testing.assert_close(result[:, 2], torch.tensor([0, -0.1, 0]))
    command[0] = 0
    command[1, 2] = -0.2
    hold.apply(command, heading, enabled)
    heading += 0.5
    command[:] = torch.tensor([0, -0.04, 0])
    result = hold.apply(command, heading, enabled)
    torch.testing.assert_close(result, command)
    assert hold.active.tolist() == [True, True, False]
    previous = hold.reference.clone()
    heading += 0.1
    hold.apply(command, heading, enabled, env_ids=0)
    torch.testing.assert_close(hold.reference[1:], previous[1:])
