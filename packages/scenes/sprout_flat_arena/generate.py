#!/usr/bin/env python3
"""Layout of the `sprout_flat_arena` scene. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/sprout_flat_arena/generate.py

A workbench scene, hand-built for the Sprout (fauna-lab ships no scene package): a 16 x 10 m flat arena with walls, a few
markers to walk between and pillars as landmarks. The surface is flat like fauna-lab's `flat` terrain and its `scene.xml`
floor; the size, walls and places are ours. Edit this file, not the outputs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Box, Layout, generate  # noqa: E402

LOCATIONS = {
    "start": (-6.0, 0.0, 0.0), "centre": (0.0, 0.0, 0.0), "far_end": (6.0, 0.0, 0.0),
    "north_east": (5.0, 3.5, 0.0), "north_west": (-5.0, 3.5, 0.0), "south_east": (5.0, -3.5, 0.0),
    "south_west": (-5.0, -3.5, 0.0), "back_start": (-6.0, 0.0, math.pi),
}

LAYOUT = Layout(
    name="sprout_flat_arena",
    display_name="Flat arena for the Sprout (workbench scene)",
    description="Workbench scene, not a fauna-lab asset: flat ground, 16 x 10 m, with walls, markers at the corners and the "
                "middle, flat like fauna-lab's `flat` terrain. Generated geometry.",
    room=((-8.0, 8.0), (-5.0, 5.0)),
    obstacles=[Box("PillarA", -7.5, 4.5, 0.4, 0.4, 1.2, (0.7, 0.7, 0.7)), Box("PillarB", 7.5, -4.5, 0.4, 0.4, 1.2, (0.2, 0.35, 0.7)),
               Box("PillarC", 7.5, 4.5, 0.4, 0.4, 1.2, (0.25, 0.55, 0.3))],
    locations=LOCATIONS,
    spawns=["start"],
    extra={"director_camera": {"mode": "follow", "offset": [-2.5, -3.0, 2.5], "width": 960, "height": 540, "focal_length": 16.0}},
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
