"""Generate a complete scene package from one layout: a rectangular room, box obstacles, named locations.

Everything comes from the same list of boxes, so the three things a scene needs can never disagree:

  scene.usda    the USD stage the simulator opens: walls + obstacles (PhysX colliders), an invisible collision plane
                as the floor, floor markings at the named locations, lights. No robot (it is added at /World/Robot).
  map.pgm/.yaml the occupancy map Nav2 localises and plans on (map frame == world frame)
  scene.yaml    the manifest: spawns, named locations, and the obstacle footprints the ground-truth observer checks
                collisions against

Pure Python, no USD libraries: the stage is written as .usda text. Used by packages/scenes/*/generate.py.

    from robots_sim_contracts.scenegen import Box, Layout, generate
    generate(Path(__file__).parent, Layout(name="my_hall", display_name="My hall", room=((-8, 8), (-5, 5)),
             obstacles=[Box("Shelf", 0, 2, 6, 0.8, 2.0)], locations={"dock": (-6, 0, 0), "goal": (6, 0, 0)},
             spawns=["dock"]))
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

Rgb = tuple[float, float, float]


@dataclass
class Box:
    """An axis-aligned box standing on the floor: centre (cx, cy), size (sx, sy, sz) in metres."""
    name: str
    cx: float
    cy: float
    sx: float
    sy: float
    sz: float
    rgb: Rgb = (0.6, 0.6, 0.6)

    def as_tuple(self) -> tuple:
        return (self.name, self.cx, self.cy, self.sx, self.sy, self.sz, self.rgb)


@dataclass
class Layout:
    name: str                                    # must equal the package folder name
    display_name: str
    room: tuple[tuple[float, float], tuple[float, float]]   # ((x0, x1), (y0, y1)) inner wall faces, metres
    obstacles: list[Box]
    locations: dict[str, tuple[float, float, float]]        # name -> (x, y, yaw rad); tasks pick waypoints here
    spawns: list[str]                                        # location names a robot may start at
    description: str = ""
    wall_thickness: float = 0.2
    wall_height: float = 2.0
    wall_rgb: Rgb = (0.85, 0.85, 0.8)
    floor_rgb: Rgb = (0.45, 0.45, 0.47)
    resolution: float = 0.05                                 # map metres per pixel
    margin: float = 0.5                                      # unknown border around the room in the map
    generator: str = "generate.py"                           # named in the stage's doc string
    extra: dict = field(default_factory=dict)                # extra manifest keys
    terrain: list[dict] = field(default_factory=list)        # rough-terrain features (terrain.py), free in the map
    # obstacles in the stage and scored as obstacles, but not in the occupancy map: what the robot must see for itself
    unmapped: list[Box] = field(default_factory=list)


def walls(lay: Layout) -> list[tuple]:
    (x0, x1), (y0, y1) = lay.room
    w, c = lay.wall_thickness, lay.wall_rgb
    lx, ly = x1 - x0 + 2 * w, y1 - y0
    h = lay.wall_height
    return [
        ("WallNorth", (x0 + x1) / 2, y1 + w / 2, lx, w, h, c),
        ("WallSouth", (x0 + x1) / 2, y0 - w / 2, lx, w, h, c),
        ("WallEast", x1 + w / 2, (y0 + y1) / 2, w, ly, h, c),
        ("WallWest", x0 - w / 2, (y0 + y1) / 2, w, ly, h, c),
    ]


def boxes(lay: Layout) -> list[tuple]:
    return walls(lay) + [b.as_tuple() if isinstance(b, Box) else tuple(b) for b in lay.obstacles]


def _cube(name, cx, cy, sx, sy, sz, rgb, z0=0.0) -> str:
    return f'''
        def Cube "{name}" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {{
            double size = 1
            color3f[] primvars:displayColor = [({rgb[0]}, {rgb[1]}, {rgb[2]})]
            double3 xformOp:translate = ({cx}, {cy}, {z0 + sz / 2})
            float3 xformOp:scale = ({sx}, {sy}, {sz})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}'''


TERRAIN_PRIM = "/World/Environment/Terrain"
GROUND_MATERIAL = "/World/Environment/GroundMaterial"
# the ground of Isaac Lab's locomotion tasks and of Isaac Sim's policy examples: friction 1.0, no bounce
GROUND_FRICTION = {"static_friction": 1.0, "dynamic_friction": 1.0, "restitution": 0.0}
_BIND = f'''
            rel material:binding:physics = <{GROUND_MATERIAL}> (
                bindMaterialAs = "strongerThanDescendants"
            )'''


def _ground_material() -> str:
    f = GROUND_FRICTION
    return f'''
        def Material "GroundMaterial" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = {f["dynamic_friction"]}
            float physics:restitution = {f["restitution"]}
            float physics:staticFriction = {f["static_friction"]}
        }}'''


def _terrain_boxes(features: list[dict]) -> str:
    """The terrain's blocks (steps, box fields) as solid box colliders with the ground material."""
    from .terrain import Terrain

    out = []
    for i, (cx, cy, sx, sy, sz, _) in enumerate(Terrain(features).boxes()):
        out.append(f'''
        def Cube "TerrainBlock{i:03d}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{{_BIND}
            double size = 1
            color3f[] primvars:displayColor = [(0.55, 0.5, 0.42)]
            double3 xformOp:translate = ({cx:.4f}, {cy:.4f}, {sz / 2:.4f})
            float3 xformOp:scale = ({sx:.4f}, {sy:.4f}, {sz:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}''')
    return "".join(out)


def _terrain_mesh(features: list[dict]) -> str:
    """The terrain's heightfields as one static triangle-mesh collider (no convex approximation); "" without one."""
    from .terrain import Terrain

    v, f = Terrain(features).mesh(blocks=False)
    if not len(f):
        return ""
    pts = ", ".join(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in v)
    idx = ", ".join(str(int(i)) for i in f.reshape(-1))
    counts = ", ".join("3" for _ in range(len(f)))
    return f'''
        def Mesh "Terrain" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]
        )
        {{{_BIND}
            uniform token physics:approximation = "none"
            uniform bool doubleSided = 1
            int[] faceVertexCounts = [{counts}]
            int[] faceVertexIndices = [{idx}]
            point3f[] points = [{pts}]
            color3f[] primvars:displayColor = [(0.55, 0.5, 0.42)]
            uniform token subdivisionScheme = "none"
        }}'''


def write_usda(lay: Layout, path: Path) -> None:
    (x0, x1), (y0, y1) = lay.room
    # Visual floor slab without a collider + an infinite collision plane at z=0. (A large scaled Cube as the floor
    # collider makes wheeled robots yaw and bounce — measured with Nova Carter: 80 deg of drift in 3 s of straight
    # driving on the box, none on the plane.)
    floor = _cube("Floor", (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 4, y1 - y0 + 4, 0.1, lay.floor_rgb, z0=-0.1)
    floor = floor.replace('prepend apiSchemas = ["PhysicsCollisionAPI"]', "")
    floor += '''
        def Plane "FloorCollider" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            uniform token axis = "Z"
            double width = 100
            double length = 100
            token visibility = "invisible"
        }'''
    body = "".join(_cube(*b) for b in boxes(lay) + [u.as_tuple() if isinstance(u, Box) else tuple(u)
                                                    for u in lay.unmapped]) + (
        _terrain_mesh(lay.terrain) + _terrain_boxes(lay.terrain) if lay.terrain else "")
    if lay.terrain:            # legged robots walk on the floor and the terrain: the training ground's friction on both
        body += _ground_material()
        floor = floor.replace('''def Plane "FloorCollider" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {''', f'''def Plane "FloorCollider" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{{_BIND}''')
    # floor markings at the named locations (visual only, no collider) so the camera view is readable
    marks = "".join(
        f'''
        def Cylinder "Mark_{n}"
        {{
            double radius = 0.25
            double height = 0.004
            token axis = "Z"
            color3f[] primvars:displayColor = [(0.95, 0.75, 0.1)]
            double3 xformOp:translate = ({x}, {y}, 0.002)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}'''
        for n, (x, y, _) in lay.locations.items()
    )
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
    doc = "robots-sim {lay.name} — generated by packages/scenes/{lay.name}/{lay.generator}; do not edit"
)

def Xform "World"
{{
    def Xform "Environment"
    {{{floor}{body}
    }}

    def Xform "Markings"
    {{{marks}
    }}

    def Xform "Lights"
    {{
        def DomeLight "Dome"
        {{
            float inputs:intensity = 600
        }}

        def DistantLight "Sun"
        {{
            float inputs:angle = 1
            float inputs:intensity = 2500
            float3 xformOp:rotateXYZ = (40, 20, 0)
            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
        }}
    }}
}}
''')


def write_map(lay: Layout, pgm: Path, yml: Path) -> None:
    (x0, x1), (y0, y1) = lay.room
    res, margin = lay.resolution, lay.margin
    ox, oy = x0 - margin, y0 - margin
    w = int(round((x1 - x0 + 2 * margin) / res))
    h = int(round((y1 - y0 + 2 * margin) / res))
    grid = bytearray([205]) * (w * h)                       # unknown
    for j in range(h):                                       # free inside the room
        y = oy + (j + 0.5) * res
        if not (y0 <= y <= y1):
            continue
        for i in range(w):
            x = ox + (i + 0.5) * res
            if x0 <= x <= x1:
                grid[j * w + i] = 254
    for _, cx, cy, sx, sy, _sz, _ in boxes(lay):            # occupied
        i0 = max(0, int(math.floor((cx - sx / 2 - ox) / res)))
        i1 = min(w - 1, int(math.ceil((cx + sx / 2 - ox) / res)) - 1)
        j0 = max(0, int(math.floor((cy - sy / 2 - oy) / res)))
        j1 = min(h - 1, int(math.ceil((cy + sy / 2 - oy) / res)) - 1)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                grid[j * w + i] = 0
    # PGM rows go top (max y) to bottom
    rows = b"".join(bytes(grid[j * w:(j + 1) * w]) for j in reversed(range(h)))
    pgm.write_bytes(f"P5\n{w} {h}\n255\n".encode() + rows)
    yml.write_text(
        f"image: {pgm.name}\nmode: trinary\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )


def write_manifest(lay: Layout, path: Path) -> None:
    def pose(p):
        return {"x": p[0], "y": p[1], "yaw": round(p[2], 6)}

    unknown = [s for s in lay.spawns if s not in lay.locations]
    if unknown:
        raise ValueError(f"spawns {unknown} are not in locations")
    manifest = {
        "name": lay.name,
        "display_name": lay.display_name,
        "description": lay.description,
        "stage": "scene.usda",
        "map": "map.yaml",
        "map_frame_equals_world": True,
        "spawns": {k: pose(lay.locations[k]) for k in lay.spawns},
        "locations": {k: pose(v) for k, v in lay.locations.items()},
        "obstacles": [
            {"name": n, "center": [cx, cy], "size": [sx, sy], "height": sz} for n, cx, cy, sx, sy, sz, _ in boxes(lay)
        ] + [{"name": n, "center": [cx, cy], "size": [sx, sy], "height": sz, "unmapped": True}
             for n, cx, cy, sx, sy, sz, _ in (u.as_tuple() if isinstance(u, Box) else tuple(u) for u in lay.unmapped)],
        "bounds": {"x": list(lay.room[0]), "y": list(lay.room[1])},
        # the height scanner casts on the features (terrain.py), not on the stage's prims
        **({"terrain": {"mesh_prim": TERRAIN_PRIM, "material": GROUND_FRICTION, "features": lay.terrain}}
           if lay.terrain else {}),
        **lay.extra,
    }
    # JSON is valid YAML: one parser everywhere, and no PyYAML needed to read it
    path.write_text(json.dumps(manifest, indent=1) + "\n")


def generate(out_dir: Path, lay: Layout) -> None:
    out_dir = Path(out_dir)
    if out_dir.name != lay.name:
        raise ValueError(f"Layout.name {lay.name!r} must equal the package folder name {out_dir.name!r}")
    write_usda(lay, out_dir / "scene.usda")
    write_map(lay, out_dir / "map.pgm", out_dir / "map.yaml")
    write_manifest(lay, out_dir / "scene.yaml")
    print(f"wrote {out_dir}/scene.usda, map.pgm, map.yaml, scene.yaml")
