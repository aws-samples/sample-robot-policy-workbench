#!/usr/bin/env python3
"""Layout of the `warehouse_demo` scene. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/warehouse_demo/generate.py

All four files come from the boxes and locations below (contracts/robots_sim_contracts/scenegen.py), so the
occupancy map and the collision footprints can never disagree with the stage. Edit this file, not the outputs.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Layout, generate  # noqa: E402

RACK, GREY, WOOD = (0.15, 0.35, 0.75), (0.7, 0.7, 0.7), (0.65, 0.45, 0.2)

# (name, cx, cy, sx, sy, sz, rgb) — axis-aligned boxes standing on the floor
OBSTACLES = [
    # deliberately NOT mirror-symmetric: a symmetric hall makes the aisles indistinguishable to a 2D lidar and AMCL
    # can jump to the mirror aisle (measured: 4.6 m localisation error in aisle BC of an earlier symmetric layout)
    ("RackA", -2.5, 4.0, 9.0, 1.0, 2.2, RACK),
    ("RackB", -2.0, 0.0, 10.0, 1.0, 2.2, RACK),
    ("RackC", -1.5, -4.0, 9.0, 1.0, 2.2, RACK),
    ("Pillar1", 6.0, 3.0, 0.4, 0.4, 2.0, GREY),
    ("Pillar2", 7.5, -3.0, 0.4, 0.4, 2.0, GREY),
    ("PalletStack1", 9.5, 5.5, 1.2, 1.0, 1.4, WOOD),
    ("PalletStack2", 6.5, -6.6, 1.6, 1.0, 1.4, WOOD),
    ("Crate1", -9.5, 6.0, 1.0, 1.0, 1.0, (0.6, 0.5, 0.3)),
    ("Workbench", -10.0, -5.2, 2.0, 0.8, 0.9, (0.45, 0.45, 0.5)),
    ("Charger", -11.7, 1.4, 0.4, 0.6, 1.0, (0.2, 0.6, 0.3)),
]

# named places a robot operator would have annotated on the map (map frame == world frame), (x, y, yaw rad)
LOCATIONS = {
    "dock": (-10.0, 0.0, 0.0),
    "aisle_ab_west": (-8.5, 2.0, 0.0),
    "aisle_ab_east": (4.5, 2.0, 0.0),
    "aisle_bc_west": (-8.5, -2.0, -math.pi / 2),
    "aisle_bc_mid": (-2.0, -2.0, math.pi),
    "aisle_bc_east": (4.5, -2.0, 0.0),
    "loading_bay": (10.0, 0.0, 0.0),
    "north_corner": (9.0, 7.0, math.pi / 2),
    "south_corner": (9.0, -7.0, -math.pi / 2),
}

LAYOUT = Layout(
    name="warehouse_demo",
    display_name="Warehouse demo (3 rack rows, loading bay)",
    description="24 x 16 m warehouse hall with three rack rows, pillars and pallet stacks. "
                "Generated geometry: the occupancy map is rasterised from the same boxes as the stage.",
    room=((-12.0, 12.0), (-8.0, 8.0)),
    obstacles=OBSTACLES,
    locations=LOCATIONS,
    spawns=["dock", "aisle_ab_west"],
    # demo footage (design §1.1 F20): an overhead view that follows the robot through the aisles
    extra={"director_camera": {"mode": "follow", "offset": [-3.0, -2.0, 6.0], "width": 960, "height": 540,
                               "focal_length": 16.0}},
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
