"""The director camera (design §1.1 F20): an overhead view of every episode for demo footage, simulator side only.

Not part of any robot contract: a controller never sees it. A scene opts in with ``director_camera`` in scene.yaml:

    director_camera:
      mode: follow            # follow: ``offset`` from the robot's base, looking at it | fixed: ``xyz`` looking at ``look_at``
      offset: [-3.0, -3.0, 4.0]
      width: 960
      height: 540
      focal_length: 18.0      # mm, with a 20.955 mm horizontal aperture (Isaac Sim's default camera)

Frames are taken when the robot's cameras render (the simulator renders only then) and piped to ffmpeg (the static binary
of the ``imageio-ffmpeg`` wheel in the sim image): one H.264 MP4 per episode at ``TRACE_DIR/director/<episode>.mp4``,
which the runner uploads (once complete: written as ``.<episode>.part.mp4``, then renamed) next to the episode's other artefacts (``director``).
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

H_APERTURE = 20.955


def look_at_quat_wxyz(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    """The orientation of a USD camera (looks along -Z, +Y up) at ``eye`` looking at ``target``."""
    e, t, u = (np.asarray(v, dtype=float) for v in (eye, target, up))
    f = t - e
    f /= np.linalg.norm(f) or 1.0
    r = np.cross(f, u)
    if np.linalg.norm(r) < 1e-6:                    # looking straight down: any horizontal right vector
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    up2 = np.cross(r, f)
    m = np.column_stack([r, up2, -f])               # camera X, Y, Z in the world
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return (float(w), float(x), float(y), float(z))


def eye_and_target(cfg: dict, robot_pos) -> tuple[list[float], list[float]]:
    if cfg.get("mode", "follow") == "fixed":
        return [float(v) for v in cfg["xyz"]], [float(v) for v in cfg["look_at"]]
    off = [float(v) for v in cfg.get("offset", (-3.0, -3.0, 4.0))]
    p = [float(v) for v in robot_pos]
    return [p[0] + off[0], p[1] + off[1], p[2] + off[2]], p


class Director:
    PRIM = "/World/DirectorCamera"

    def __init__(self, cfg: dict, trace_dir: Path, fps: float) -> None:
        self.cfg = cfg
        self.w, self.h = int(cfg.get("width", 960)), int(cfg.get("height", 540))
        self.fps = max(1.0, min(30.0, float(fps)))
        self.out = Path(trace_dir) / "director"
        self.out.mkdir(parents=True, exist_ok=True)
        self.cam = self.sensor = None
        self.proc: subprocess.Popen | None = None
        self.episode: str | None = None
        self.frames = 0
        self.failed: str | None = None

    def author(self, robot_pos) -> None:  # pragma: no cover - needs Isaac Sim
        import omni.usd
        from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
        from pxr import UsdGeom

        self.cam = RtxCamera(self.PRIM)
        self.place(robot_pos)
        prim = UsdGeom.Camera(omni.usd.get_context().get_stage().GetPrimAtPath(self.PRIM))
        prim.GetHorizontalApertureAttr().Set(H_APERTURE)
        prim.GetVerticalApertureAttr().Set(H_APERTURE * self.h / self.w)
        prim.GetFocalLengthAttr().Set(float(self.cfg.get("focal_length", 18.0)))
        prim.GetClippingRangeAttr().Set((0.05, 200.0))
        self.sensor = CameraSensor(self.cam, resolution=(self.h, self.w), annotators=["rgb"])

    def place(self, robot_pos) -> None:  # pragma: no cover
        eye, target = eye_and_target(self.cfg, robot_pos)
        self.cam.set_local_poses(translations=[eye], orientations=[list(look_at_quat_wxyz(eye, target))])

    def _start(self, episode: str) -> None:
        import imageio_ffmpeg

        path = self.out / f".{episode}.part.mp4"      # renamed to <episode>.mp4 once ffmpeg has finished it
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.w}x{self.h}", "-r", f"{self.fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.episode, self.frames = episode, 0

    def _stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                ok = self.proc.wait(timeout=60) == 0
            except Exception:  # noqa: BLE001
                self.proc.kill()
                ok = False
            part = self.out / f".{self.episode}.part.mp4"
            if ok and self.frames and part.exists():
                part.replace(self.out / f"{self.episode}.mp4")
            else:
                part.unlink(missing_ok=True)
        self.proc, self.episode = None, None

    def frame(self, episode: str | None, robot_pos) -> None:  # pragma: no cover - needs Isaac Sim
        """After a render: follow the robot, write the frame to the episode's video (start/stop on episode change)."""
        if self.failed or self.sensor is None:
            return
        try:
            if episode != self.episode:
                self._stop()
                if episode:
                    self._start(episode)
            if self.cfg.get("mode", "follow") == "follow":
                self.place(robot_pos)                     # takes effect on the next render
            if self.proc is None:
                return
            d = self.sensor.get_data("rgb")
            arr = d[0] if isinstance(d, tuple) else d
            if arr is None:
                return
            arr = arr.numpy() if hasattr(arr, "numpy") else np.asarray(arr)
            if arr.size == 0:
                return
            self.proc.stdin.write(np.ascontiguousarray(arr[..., :3].astype(np.uint8)).tobytes())
            self.frames += 1
        except Exception as e:  # noqa: BLE001 - demo footage must never break a run
            self.failed = f"director camera: {e!r}"
            self._stop()

    def close(self) -> None:
        self._stop()
