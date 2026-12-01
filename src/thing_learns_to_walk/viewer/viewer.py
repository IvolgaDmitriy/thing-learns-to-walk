# SPDX-License-Identifier: MIT
"""Viser camera and ground grid at the scale of a walking hand."""

import socket
from dataclasses import replace

from mjlab.viewer import ViserPlayViewer


def check_viser_listener(host):
    """Fail before Viser's background startup wait if sockets are unavailable."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            listener.bind((host, 0))
    except OSError as exc:
        raise RuntimeError(
            f"Cannot open the Viser listener on {host}: {exc}. "
            "Allow local listening sockets or use --viewer none with --steps."
        ) from exc


class HandVelocityViewer(ViserPlayViewer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # mjviser uses positive elevation above the ground; MuJoCo uses negative.
        self.cfg = replace(self.cfg, elevation=abs(self.cfg.elevation))

    def setup(self):
        super().setup()
        # Replace the default metre grid with 5 cm cells for the 20 cm hand.
        self._server.scene.add_grid(
            "/fixed_bodies/world/table",
            infinite_grid=True,
            cell_size=0.05,
            section_size=0.25,
            fade_distance=3.0,
            plane_opacity=0.8,
            shadow_opacity=0.3,
        )
