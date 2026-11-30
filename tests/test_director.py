"""The director camera (design §1.1 F20): its look-at maths and the scene.yaml key's checks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "contracts"))
sys.path.insert(0, str(ROOT / "images" / "sim" / "sim_app"))

from director import eye_and_target, look_at_quat_wxyz  # noqa: E402
from robots_sim_contracts.validate import Report, _check_director_camera, validate_scene  # noqa: E402


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_camera_looks_at_the_target_with_the_horizon_level():
    for eye, target in (([-3, -2, 6], [0, 0, 0]), ([0.55, -0.45, 0.45], [0.15, 0, 0.05]), ([5, 5, 1], [-1, 2, 1]),
                        ([0, 0, 5], [0, 0, 0])):
        q = look_at_quat_wxyz(eye, target)
        assert abs(np.linalg.norm(q) - 1) < 1e-9
        m = _rot(q)
        fwd = -m[:, 2]                                     # a USD camera looks along its -Z
        want = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
        assert np.allclose(fwd, want, atol=1e-9)
        assert abs(m[2, 0]) < 1e-9                         # camera X stays horizontal: no roll


def test_follow_and_fixed_modes():
    eye, tgt = eye_and_target({"offset": [-3, -2, 6]}, (1.0, 2.0, 0.3))
    assert eye == [-2.0, 0.0, 6.3] and tgt == [1.0, 2.0, 0.3]
    eye, tgt = eye_and_target({"mode": "fixed", "xyz": [1, 2, 3], "look_at": [0, 0, 0]}, (9, 9, 9))
    assert eye == [1.0, 2.0, 3.0] and tgt == [0.0, 0.0, 0.0]


def test_scene_key_is_checked():
    def errors(cam):
        rep = Report()
        _check_director_camera(rep, "scenes/x", cam)
        return rep.errors

    assert not errors(None)
    assert not errors({"mode": "follow", "offset": [-3, -2, 6], "width": 960, "height": 540})
    assert errors({"mode": "fixed", "xyz": [1, 2, 3]})
    assert errors({"mode": "orbit"})
    assert errors({"width": 961})
    assert errors({"focal_length": 1})


def test_shipped_scenes_with_a_director_camera_validate():
    for name in ("warehouse_demo", "so101_table_lift", "leisaac_kitchen_orange"):
        rep = Report()
        validate_scene(rep, ROOT / "packages", name)
        assert not [str(e) for e in getattr(rep, "errors", []) if "director_camera" in str(e)]
