#!/usr/bin/env python3
"""Layout of the `__NAME__` scene. Created by scripts/new_package.py from templates/scene.

Edit the room, the boxes and the locations below, then run this file. It writes the four files the scene package
consists of, all from the same boxes, so the map and the collision footprints always match the stage:

    python3 packages/scenes/__NAME__/generate.py      # -> scene.usda, map.pgm, map.yaml, scene.yaml
    python3 scripts/validate_packages.py               # checks spawns/locations are free and inside the map

Guide: docs/extending.md#adding-a-scene. Rules that matter:
  * Name the start location `dock`: the bundled tasks spawn there (and inspection returns there).
  * The bundled tasks pick waypoints from these location names: aisle_ab_west, aisle_ab_east, aisle_bc_west,
    aisle_bc_mid, aisle_bc_east, loading_bay, north_corner, south_corner. Use (some of) them, or write a task
    that lists your own names (scripts/new_package.py task <name>).
  * Avoid mirror symmetry: with a 2D lidar, identical-looking aisles make AMCL jump to the wrong one.
  * Keep goals at least a robot footprint radius (+ ~0.3 m) away from every box, or Nav2 can't reach them.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Box, Layout, generate  # noqa: E402

LAYOUT = Layout(
    name="__NAME__",                                   # must equal the folder name
    display_name="__DISPLAY__",
    description="What the scene is: size, main features. Shown on the web app's Scenes page.",
    room=((-8.0, 8.0), (-5.0, 5.0)),                   # inner wall faces ((x0, x1), (y0, y1)) in metres
    obstacles=[                                        # Box(name, cx, cy, sx, sy, sz, rgb) standing on the floor
        Box("ShelfNorth", -1.0, 2.5, 8.0, 0.8, 2.0, (0.15, 0.35, 0.75)),
        Box("ShelfSouth", 0.5, -2.0, 6.0, 0.8, 2.0, (0.15, 0.35, 0.75)),
        Box("Pillar", 4.5, 1.0, 0.4, 0.4, 2.0, (0.7, 0.7, 0.7)),
        Box("Pallets", 6.5, -3.8, 1.2, 1.0, 1.2, (0.65, 0.45, 0.2)),
    ],
    locations={                                        # name -> (x, y, yaw in radians); waypoints come from here
        "dock": (-6.5, 0.0, 0.0),
        "aisle_ab_west": (-5.0, 4.0, 0.0),
        "aisle_ab_east": (3.0, 4.0, 0.0),
        "aisle_bc_mid": (-1.0, 0.3, 0.0),
        "loading_bay": (6.5, 0.0, 0.0),
        "north_corner": (6.5, 4.0, math.pi / 2),
        "south_corner": (3.5, -4.0, -math.pi / 2),
    },
    spawns=["dock"],                                   # locations a robot may start at
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
