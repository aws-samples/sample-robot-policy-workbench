"""The render-side check of a demo clip (wiki/concepts/render-side-verification.md): from per-frame rows of physics, Fabric,
USD and segmentation measurements, decide whether the picture shows the robot walking. Pure numpy, no Isaac Lab: used by the
render probe (fauna_render_probe.py) and testable on its own."""
from __future__ import annotations

import numpy as np

W, H = 1280, 720
WARMUP_FRAMES = 5          # RTX may return blank or stale frames first (Isaac Lab known issues)
MIN_ROBOT_PX = 300         # a robot drawn in a 1280x720 frame from about 4 m covers thousands of pixels
MIN_WALK_M = 0.3           # less than this and the clip shows a robot standing: the render is not judged on its motion
MIN_EXPECTED_PX = 20       # the projected travel below which the drawn travel is not compared
# a clip may be published when the renderer drew the robot where the physics put it; a policy that does not walk is shown
# as it is (the clip is the truth about the policy), a render that does not follow the physics is not
PUBLISHABLE = ("pass", "robot-did-not-walk")


def robot_pixels(seg, labels: dict | None, robot_root: str) -> tuple[int, float | None, float | None] | None:
    """(pixel count, centroid x, centroid y) of the robot in an instance-id segmentation ``seg`` (HxW ints) whose
    ``labels`` map ids (as strings) to prim paths; the robot is every prim under ``robot_root``. None without labels."""
    if seg is None or not labels:
        return None
    seg = np.asarray(seg)
    ids = [int(k) for k, v in labels.items() if str(v) == robot_root or str(v).startswith(robot_root.rstrip("/") + "/")]
    mask = np.isin(seg, ids) if ids else np.zeros(seg.shape, bool)
    n = int(mask.sum())
    if not n:
        return 0, None, None
    ys, xs = np.nonzero(mask)
    return n, float(xs.mean()), float(ys.mean())


def project(p, eye, look, focal_length: float, horizontal_aperture: float, width: int = W, height: int = H):
    """Pixel (u, v) of world point ``p`` seen by a pinhole camera at ``eye`` looking at ``look`` with z up (square pixels, the
    aperture fitted to the width), or None behind the camera."""
    e = np.asarray(eye, dtype=float)
    fwd = np.asarray(look, dtype=float) - e
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = np.asarray(p, dtype=float) - e
    z = float(d @ fwd)
    if z <= 1e-3:
        return None
    fx = focal_length / horizontal_aperture * width
    return [width / 2 + fx * float(d @ right) / z, height / 2 - fx * float(d @ up) / z]


def _xyz(v):
    return np.asarray(v, dtype=float) if isinstance(v, list) and len(v) == 3 else None


def _moved(rows, key):
    pts = [_xyz(r.get(key)) for r in rows]          # the demo job records physics only; the probe also Fabric and USD
    pts = [p for p in pts if p is not None]
    return round(float(np.linalg.norm(pts[-1][:2] - pts[0][:2])), 3) if len(pts) >= 2 else None


def verdict(rows: list[dict]) -> dict:
    """The render-side check (wiki/concepts/render-side-verification.md). Pure function of the frame rows."""
    rows = rows[WARMUP_FRAMES:]
    out = {"moved_m": _moved(rows, "phys"), "fabric_body_moved_m": _moved(rows, "fabric_body"),
           "fabric_mesh_moved_m": _moved(rows, "fabric_mesh"), "usd_body_moved_m": _moved(rows, "usd_body"),
           "visible": None, "centroid_px": None, "expected_px": None, "track_err_px": None, "track_err_last_px": None}
    seg_rows = [r for r in rows if r.get("px") is not None]
    if not rows or not seg_rows:
        out["verdict"] = "no-segmentation"
        return out
    vis = [r for r in seg_rows if r["px"] >= MIN_ROBOT_PX and r.get("cx") is not None]
    out["visible"] = round(len(vis) / len(seg_rows), 3)
    if len(vis) < 2:
        out["verdict"] = "robot-not-drawn"
        return out
    out["centroid_px"] = round(float(np.hypot(vis[-1]["cx"] - vis[0]["cx"], vis[-1]["cy"] - vis[0]["cy"])), 1)
    pr = [r for r in vis if r.get("proj")]
    if len(pr) >= 2:
        out["expected_px"] = round(float(np.hypot(pr[-1]["proj"][0] - pr[0]["proj"][0], pr[-1]["proj"][1] - pr[0]["proj"][1])), 1)
        errs = [float(np.hypot(r["cx"] - r["proj"][0], r["cy"] - r["proj"][1])) for r in pr]
        out["track_err_px"] = round(float(np.median(errs)), 1)
        out["track_err_last_px"] = round(errs[-1], 1)
    walked = (out["moved_m"] or 0) >= MIN_WALK_M
    # a robot walking towards or away from the camera hardly moves in the picture: there the track error decides alone
    frozen = out["expected_px"] is not None and out["expected_px"] >= MIN_EXPECTED_PX and out["centroid_px"] < 0.25 * out["expected_px"]
    tracks = out["track_err_px"] is not None and out["track_err_px"] < H / 3 and out["track_err_last_px"] < H / 3
    if out["visible"] < 0.9:
        out["verdict"] = "robot-partly-drawn"
    elif not walked:
        out["verdict"] = "robot-did-not-walk"
    elif frozen:
        out["verdict"] = "robot-drawn-frozen"
    elif not tracks:
        out["verdict"] = "robot-drawn-elsewhere"
    else:
        out["verdict"] = "pass"
    return out


