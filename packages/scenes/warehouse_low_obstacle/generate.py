#!/usr/bin/env python3
"""Layout of the `warehouse_low_obstacle` scene: the `warehouse_demo` hall with a low pallet in aisle BC that is not
on the occupancy map. Run it to regenerate scene.usda, map.pgm, map.yaml and scene.yaml:

    python3 packages/scenes/warehouse_low_obstacle/generate.py

The pallet (35 cm high) is under the plane of a quadruped's 2D lidar (0.9 m above the floor on Spot), so a robot that
only has that lidar drives into it; a 3D lidar (Nav2's voxel layer) sees it and the robot goes round. It is a
scored obstacle: touching it is a collision. Everything else is warehouse_demo's layout, imported from its generator.
"""
from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from robots_sim_contracts.scenegen import Box, generate  # noqa: E402

spec = importlib.util.spec_from_file_location("warehouse_demo_layout", HERE.parent / "warehouse_demo" / "generate.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

LAYOUT = replace(
    base.LAYOUT,
    name="warehouse_low_obstacle",
    display_name="Warehouse with a low pallet (unmapped, under the 2D lidar)",
    description="The warehouse demo hall with a 35 cm pallet in aisle BC that the occupancy map does not show: a 2D "
                "lidar above it misses it, a 3D lidar sees it. Generated geometry.",
    unmapped=[Box("LowPallet", 0.5, -1.6, 0.8, 0.6, 0.35, (0.65, 0.45, 0.2))],   # on the line Nav2 drives (y -1.5)
)

if __name__ == "__main__":
    generate(HERE, LAYOUT)
