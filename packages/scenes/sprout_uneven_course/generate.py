#!/usr/bin/env python3
"""Layout of the `sprout_uneven_course` scene. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/sprout_uneven_course/generate.py

A workbench scene, hand-built for the Sprout (fauna-lab ships no scene package): a 20 x 5 m corridor with two bands of the
kinds of ground fauna-lab's `uneven` training terrain is made of, at the heights and cell size in its configuration
(`random_rough` 1-6 cm, `boxes` 45 cm cells of 2.5-10 cm). The layout is ours; fauna-lab's terrain is a procedural generator
of 8 x 8 m tiles, not a fixed course. Edit this file, not the outputs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Box, Layout, generate  # noqa: E402

Y0, Y1 = -2.5, 2.5
TERRAIN = [
    {"type": "rough", "x0": -5.0, "x1": -1.0, "y0": Y0, "y1": Y1, "cell": 0.1, "height": [0.01, 0.06], "step": 0.01, "seed": 11},
    {"type": "boxes", "x0": 2.0, "x1": 7.0, "y0": Y0, "y1": Y1, "cell": 0.45, "height": [0.025, 0.1], "seed": 12},
]
LOCATIONS = {
    "start": (-9.0, 0.0, 0.0), "before_rough": (-5.8, 0.0, 0.0), "after_rough": (-0.2, 0.0, 0.0),
    "before_blocks": (1.2, 0.0, 0.0), "far_end": (8.8, 0.0, 0.0), "back_start": (-9.0, 0.0, math.pi),
}
LAYOUT = Layout(
    name="sprout_uneven_course",
    display_name="Uneven course for the Sprout (workbench scene)",
    description="Workbench scene, not a fauna-lab asset: a 20 x 5 m corridor over random rough ground (1-6 cm) and a field of "
                "45 cm blocks (2.5-10 cm), the ground types and heights of fauna-lab's uneven training terrain laid out by us. "
                "Generated geometry.",
    room=((-10.0, 10.0), (Y0, Y1)),
    obstacles=[Box("PillarA", -8.0, 2.3, 0.4, 0.4, 1.2, (0.7, 0.7, 0.7)), Box("PillarB", -0.6, -2.25, 0.5, 0.5, 1.2, (0.2, 0.35, 0.7)),
               Box("PillarC", 1.0, 2.3, 0.4, 0.4, 1.2, (0.25, 0.55, 0.3)), Box("CrateD", 9.0, -2.1, 0.8, 0.6, 0.9, (0.6, 0.5, 0.3))],
    locations=LOCATIONS, spawns=["start"], terrain=TERRAIN,
    extra={"director_camera": {"mode": "follow", "offset": [-2.5, -3.0, 2.5], "width": 960, "height": 540, "focal_length": 16.0}},
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
