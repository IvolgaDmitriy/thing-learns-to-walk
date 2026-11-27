"""Portable generated reference for dance tracking and checkpoint tests."""

import numpy as np
import pytest


@pytest.fixture(scope="session")
def dance_motion_file(tmp_path_factory):
    from thing_learns_to_walk.dance.kinematics import DanceConfig, generate_reference

    _, arrays, _ = generate_reference(DanceConfig(stage=2))
    path = tmp_path_factory.mktemp("dance-motion") / "reference.npz"
    np.savez_compressed(path, **arrays)
    return path
