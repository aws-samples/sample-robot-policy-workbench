"""The demo clip's camera and its render check, without Isaac Lab (fauna_video.py passes in the parts that need it).

fauna-lab's recorder (``inference_video``) moves its camera with the robot every frame, so a walking robot stays at the same
place in the picture. ``pin_camera`` replaces the recorder's frame source with one that keeps the camera where the robot
started, so the robot walks across the frame, and that also moves the renderer's own camera (headless, moving the USD camera
prim alone leaves the Fabric-backed renderer looking elsewhere: dev/demo-video-recording.md). Every frame it measures, from an
instance-id segmentation of the same render product, where the renderer drew the robot; ``ClipCheck.result`` compares that
with where the physics put it (fauna_render_check.verdict).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


import fauna_render_check as rc

# where the pinned camera stands, from the robot's start: behind and to the side, high enough to see 2 m of walk and the turn
DEMO_CAMERA_EYE = (-1.0, -4.0, 1.6)
DEMO_CAMERA_LOOKAT = (1.2, 0.0, 0.4)


def wrappers(env) -> list:
    """The gym wrappers around ``env``, outermost first."""
    out, cur = [], env
    while cur is not None and len(out) < 20:
        out.append(cur)
        cur = getattr(cur, "env", None)
    return out


def kit_visualizers(env) -> list:
    """The env's Kit visualizers that can render a frame."""
    return [v for v in (getattr(env.sim, "visualizers", None) or [])
            if getattr(v.cfg, "visualizer_type", None) == "kit" and hasattr(v, "render_rgb_array")]


class ClipCheck:
    """Frame rows of a clip (physics position, its projection, the robot's pixels) and their verdict."""

    def __init__(self, robot_root: str, eye, look, intrinsics: tuple[float, float] | None):
        self.robot_root, self.eye, self.look, self.intrinsics = robot_root, tuple(eye), tuple(look), intrinsics
        self.rows: list[dict] = []

    def add(self, phys, seg=None, labels: dict | None = None) -> dict:
        p = [float(x) for x in phys]
        row = {"i": len(self.rows), "phys": p, "px": None, "cx": None, "cy": None,
               "proj": rc.project(p, self.eye, self.look, *self.intrinsics) if self.intrinsics else None}
        got = rc.robot_pixels(seg, labels, self.robot_root)
        if got is not None:
            row["px"], row["cx"], row["cy"] = got
        self.rows.append(row)
        return row

    def result(self) -> dict:
        v = rc.verdict(self.rows)
        return {**{k: v.get(k) for k in ("verdict", "moved_m", "visible", "centroid_px", "expected_px", "track_err_px",
                                           "track_err_last_px")},
                "frames": len(self.rows), "publishable": v["verdict"] in rc.PUBLISHABLE}


def pin_camera(launcher, *, robot_root: str, move_renderer_camera: Callable[[tuple, tuple, str], None],
               segmentation: Callable[[Any], Any] | None, read_segmentation: Callable[[Any], tuple[Any, dict | None]],
               intrinsics: Callable[[str], tuple[float, float] | None]) -> ClipCheck | None:
    """Pin the camera of the launcher's ``ClipRecorder`` at the robot's start and check every frame it records.

    ``move_renderer_camera(eye, look, camera_path)`` moves the renderer's camera; ``segmentation(render_product)`` attaches an
    instance-id segmentation annotator to the visualizer's render product (created by its first frame) and returns it;
    ``read_segmentation(annotator)`` returns ``(HxW ids, {id: prim path})``; ``intrinsics(camera_path)`` returns the camera's
    (focal length, horizontal aperture). Returns None (and changes nothing) when there is no Kit visualizer or recorder."""
    env = launcher._env.unwrapped
    vis = kit_visualizers(env)
    recorders = [w.recorder for w in wrappers(launcher._env) if hasattr(getattr(w, "recorder", None), "_frame_source")]
    if not vis or not recorders:
        print(f"[fauna_video] camera not pinned (visualizers {len(vis)}, recorders {len(recorders)}): it follows the robot",
              flush=True)
        return None
    robot = env.scene["robot"]
    p0 = robot.data.root_pos_w[0].detach().cpu().tolist()
    eye = tuple(p0[i] + DEMO_CAMERA_EYE[i] for i in range(3))
    look = tuple(p0[i] + DEMO_CAMERA_LOOKAT[i] for i in range(3))
    viz = vis[0]
    camera = getattr(viz, "_controlled_camera_path", None) or "/OmniverseKit_Persp"
    check = ClipCheck(robot_root, eye, look, intrinsics(camera))
    state: dict = {"annotator": None}

    def frame():
        viz.set_camera_view(eye, look)
        move_renderer_camera(eye, look, camera)
        img = viz.render_rgb_array()
        seg = labels = None
        if state["annotator"] is None:
            product = getattr(viz, "_rgb_render_product", None)
            if product is not None and segmentation is not None:
                state["annotator"] = segmentation(product)     # from the next frame on: this one has rendered already
        else:
            seg, labels = read_segmentation(state["annotator"])
        check.add(robot.data.root_pos_w[0].detach().cpu().tolist(), seg, labels)
        return img

    for rec in recorders:
        rec._frame_source = frame
    print(f"[fauna_video] camera pinned at {[round(x, 2) for x in eye]} looking at {[round(x, 2) for x in look]}", flush=True)
    return check
