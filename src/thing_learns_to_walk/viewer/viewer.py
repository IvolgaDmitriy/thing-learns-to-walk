# SPDX-License-Identifier: MIT
"""Viser camera and ground grid at the scale of a walking hand."""

from dataclasses import replace

from mjlab.viewer import ViserPlayViewer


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
