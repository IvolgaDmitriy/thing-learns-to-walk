"""Direction-sensitive evaluation of held translation and rotation commands."""

import pytest
import torch

from thing_learns_to_walk.scripts.evaluate import command_gain


def test_gain_uses_signed_progress_and_individual_measured_duration():
    motion = torch.tensor([[-0.2, 0.6, 0.4], [0.05, 0.0, -0.2], [0.0, 0.0, 0.0]])
    counts = torch.tensor([100, 50, 0])
    assert command_gain((-0.1, 0, 0), motion, counts, 0.02) == [pytest.approx(1), pytest.approx(-0.5), None]
    assert command_gain((0, 0, -0.2), motion, counts, 0.02) == [pytest.approx(-1), pytest.approx(1), None]
    assert command_gain((0, 0, 0), motion, counts, 0.02) == [None, None, None]


def test_sustained_translation_requires_repeated_ground_progress_including_final_window():
    import numpy as np

    from thing_learns_to_walk.diagnostics.gait_metrics import sustained_translation

    times = np.arange(1.02, 30.01, 0.02)
    positions = np.tile(times[:, None] * 0.04, (1, 6))
    touchdowns = np.zeros((len(times), 5), dtype=bool)
    touchdowns[::25, 1] = True
    touchdowns[10::25, 3] = True

    def check(x, survived=True):
        xy = np.stack([x, np.zeros_like(x)], axis=-1)
        return sustained_translation(times, xy, np.zeros_like(times), touchdowns, 0.04, 30, survived)["passed"]

    assert check(positions)
    assert not check(positions, False)
    assert not check(np.minimum(positions, 0.05))
    assert not check(np.minimum(positions, 0.80))
    positions[:, 1:] = 0
    assert not check(positions)


def test_sustained_translation_accepts_curved_walking_with_migrating_support():
    import numpy as np

    from thing_learns_to_walk.diagnostics.gait_metrics import sustained_translation

    times = np.arange(1.02, 30.01, 0.02)
    bearing = times * 0.12
    radius = 0.04 / 0.12
    path = radius * np.stack((np.sin(bearing), 1 - np.cos(bearing)), axis=-1)
    xy = np.repeat(path[:, None], 6, axis=1)
    touchdowns = np.zeros((len(times), 5), dtype=bool)
    touchdowns[::30, 0] = True
    touchdowns[12::30, 3] = True
    result = sustained_translation(times, xy, bearing, touchdowns, 0.04, 30, True)
    assert path[-1, 0] < 0
    assert result["passed"]
