#!/usr/bin/env python3
"""Layout of the `rough_terrain_course` scene. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/rough_terrain_course/generate.py

An 18 x 5 m corridor a legged robot crosses from `start` to `far_end` over three terrain bands that span its width:
a random rough patch, a flight of steps up and down, and a field of random blocks. The bands are the sub-terrain
families of Isaac Lab's rough locomotion tasks at the heights its Go2 task trains on (steps 2.5-12 cm, blocks
2.5-10 cm, rough 1-6 cm; isaaclab_tasks velocity/config/go2/rough_env_cfg.py). The terrain is free space in the
occupancy map (a legged robot walks over it); the pillars on the walls give AMCL features along the corridor.
Edit this file, not the outputs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Layout, generate  # noqa: E402

GREY, BLUE, GREEN = (0.7, 0.7, 0.7), (0.2, 0.35, 0.7), (0.25, 0.55, 0.3)
Y0, Y1 = -2.5, 2.5

# (name, cx, cy, sx, sy, sz, rgb): landmarks against the walls, in the flat gaps between the terrain bands, all
# different, so no stretch of the corridor looks like another to a 2D lidar
OBSTACLES = [
    ("PillarA", -7.6, 2.3, 0.4, 0.4, 1.2, GREY),
    ("PillarB", -2.3, -2.25, 0.5, 0.5, 1.2, BLUE),
    ("PillarC", 2.2, 2.3, 0.4, 0.4, 1.2, GREEN),
    ("CrateD", 7.0, -2.2, 0.8, 0.6, 0.9, (0.6, 0.5, 0.3)),
]

TERRAIN = [
    {"type": "rough", "x0": -6.0, "x1": -3.2, "y0": Y0, "y1": Y1, "cell": 0.1, "height": [0.01, 0.05],
     "step": 0.01, "seed": 1},
    # 4 steps of 8 cm (30 cm deep) up to a 1 m platform at 32 cm, 4 down: x -1.5 .. 1.3
    {"type": "stairs", "x0": -1.5, "y0": Y0, "y1": Y1, "step_depth": 0.3, "step_height": 0.08, "steps": 4,
     "platform": 1.0},
    {"type": "boxes", "x0": 3.2, "x1": 6.0, "y0": Y0, "y1": Y1, "cell": 0.45, "height": [0.02, 0.08], "seed": 2},
]

LOCATIONS = {
    "start": (-8.0, 0.0, 0.0),
    "before_rough": (-6.8, 0.0, 0.0),
    "before_steps": (-2.4, 0.0, 0.0),
    "on_platform": (-0.1, 0.0, 0.0),
    "before_blocks": (2.3, 0.0, 0.0),
    "far_end": (7.8, 0.0, 0.0),
    "back_start": (-8.0, 0.0, math.pi),
}

LAYOUT = Layout(
    name="rough_terrain_course",
    display_name="Rough terrain course (rough patch, steps, blocks)",
    description="18 x 5 m corridor crossed over a random rough patch (1-5 cm), four 8 cm steps up and down, and a "
                "field of 2-8 cm blocks, at the heights Isaac Lab's Go2 rough task trains on. Generated geometry.",
    room=((-9.0, 9.0), (Y0, Y1)),
    obstacles=OBSTACLES,
    locations=LOCATIONS,
    spawns=["start"],
    terrain=TERRAIN,
    extra={"director_camera": {"mode": "follow", "offset": [-2.5, -3.0, 2.5], "width": 960, "height": 540,
                               "focal_length": 16.0}},
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
