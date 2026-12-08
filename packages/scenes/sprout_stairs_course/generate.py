#!/usr/bin/env python3
"""Layout of the `sprout_stairs_course` scene. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/sprout_stairs_course/generate.py

A workbench scene, hand-built for the Sprout (fauna-lab ships no scene package): a 20 x 5 m corridor with one flight of stairs
up to a platform and one down. fauna-lab trains on stairs with rises of 5 to 20 cm (`flat_floor_stairs`); the flight here
(five 12 cm steps, 30 cm treads, a 1.5 m platform) is ours. Edit this file, not the outputs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Box, Layout, generate  # noqa: E402

Y0, Y1 = -2.5, 2.5
TERRAIN = [{"type": "stairs", "x0": -1.5, "y0": Y0, "y1": Y1, "step_depth": 0.3, "step_height": 0.12, "steps": 5, "platform": 1.5}]
LOCATIONS = {
    "start": (-9.0, 0.0, 0.0), "before_steps": (-2.6, 0.0, 0.0), "on_platform": (0.0, 0.0, 0.0),
    "after_steps": (3.0, 0.0, 0.0), "far_end": (8.8, 0.0, 0.0), "back_start": (-9.0, 0.0, math.pi),
}
LAYOUT = Layout(
    name="sprout_stairs_course",
    display_name="Stairs course for the Sprout (workbench scene)",
    description="Workbench scene, not a fauna-lab asset: a 20 x 5 m corridor with one flight of five 12 cm steps (30 cm treads) "
                "up to a 1.5 m platform and one down, within the 5-20 cm rise range fauna-lab trains stairs on. Generated geometry.",
    room=((-10.0, 10.0), (Y0, Y1)),
    obstacles=[Box("PillarA", -8.0, 2.3, 0.4, 0.4, 1.2, (0.7, 0.7, 0.7)), Box("PillarB", -3.8, -2.25, 0.5, 0.5, 1.2, (0.2, 0.35, 0.7)),
               Box("PillarC", 4.5, 2.3, 0.4, 0.4, 1.2, (0.25, 0.55, 0.3)), Box("CrateD", 9.0, -2.1, 0.8, 0.6, 0.9, (0.6, 0.5, 0.3))],
    locations=LOCATIONS, spawns=["start"], terrain=TERRAIN,
    extra={"director_camera": {"mode": "follow", "offset": [-2.5, -3.0, 2.5], "width": 960, "height": 540, "focal_length": 16.0}},
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
