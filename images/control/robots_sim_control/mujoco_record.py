"""Recording a MuJoCo episode for a LeRobot dataset (``recordDataset`` on an ``ENGINE=mujoco`` run, design §5.8).

At the dataset's frame rate (``robot.yaml: dataset.fps``) the recorder keeps the simulated time, the measured joint
positions, the joint targets the policy commanded (radians; the policy's hold repeats the last), and one JPEG per
robot camera, rendered by MuJoCo. ``save`` writes them in ``robots_sim_contracts.recording``'s format: the dataset converter reads it beside the
episode's ground-truth trace and verdict, as it reads an Isaac episode's MCAP bag.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np



class Tee:
    """Several ``on_step(world, obs, action)`` consumers as one."""

    def __init__(self, *taps: Any) -> None:
        self.taps = [t for t in taps if t is not None]

    def __call__(self, world: Any, obs: Any, action: Any) -> None:
        for t in self.taps:
            t(world, obs, action)


class VideoTap:
    """A watchable rollout: every robot camera side by side at a few frames per second (sim time), stamped with the
    simulated time and the items in the container, written as an MP4. Small (a 120 s episode is ~1 MB) so every
    evaluation episode keeps one. Needs PyAV (LeRobot's video decoder: in the control image)."""

    def __init__(self, fps: float = 5.0, height: int = 240) -> None:
        self.dt, self.height, self.next = 1.0 / float(fps), int(height), None
        self.fps = float(fps)
        self.frames: list[np.ndarray] = []

    def __call__(self, world: Any, obs: Any, action: Any) -> None:
        t = float(world.sim.time)
        if self.next is not None and t + 1e-9 < self.next:
            return
        self.next = (t if self.next is None else self.next) + self.dt
        from PIL import Image, ImageDraw

        tiles = []
        for c in world.cameras:
            im = Image.fromarray(np.asarray(world.sim.render(c), dtype=np.uint8))
            w = max(2, int(im.width * self.height / im.height) // 2 * 2)
            tiles.append(im.resize((w, self.height)))
        if not tiles:
            return
        canvas = Image.new("RGB", (sum(x.width for x in tiles), self.height))
        x = 0
        for tile in tiles:
            canvas.paste(tile, (x, 0))
            x += tile.width
        ImageDraw.Draw(canvas).text((6, 4), f"t = {t:6.1f} s", fill=(255, 255, 0))
        self.frames.append(np.asarray(canvas))

    def __len__(self) -> int:
        return len(self.frames)

    def save(self, path: Path) -> Path | None:
        """Encode to ``path`` (H.264 when PyAV has it, else MPEG-4); None when there is nothing to write or no PyAV."""
        if not self.frames:
            return None
        try:
            import av
        except ImportError:
            print("[engine] PyAV is not installed: no rollout video", flush=True)
            return None
        h, w = self.frames[0].shape[:2]
        for codec in ("libx264", "mpeg4"):
            try:
                with av.open(str(path), "w") as out:
                    stream = out.add_stream(codec, rate=int(round(self.fps)))
                    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
                    for f in self.frames:
                        for pkt in stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                            out.mux(pkt)
                    for pkt in stream.encode():
                        out.mux(pkt)
                return path
            except Exception as e:  # noqa: BLE001 - try the next codec
                print(f"[engine] video codec {codec} failed: {e!r}", flush=True)
        return None


class Recorder:
    def __init__(self, fps: float, cameras: list[str], quality: int = 95) -> None:
        self.dt, self.cameras, self.quality = 1.0 / float(fps), list(cameras), int(quality)
        self.next: float | None = None
        self.t: list[float] = []
        self.state: list[np.ndarray] = []
        self.action: list[np.ndarray] = []
        self.jpegs: dict[str, list[bytes]] = {c: [] for c in self.cameras}

    def _jpeg(self, rgb: np.ndarray) -> bytes:
        from PIL import Image

        out = io.BytesIO()
        Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(out, format="JPEG", quality=self.quality)
        return out.getvalue()

    def __call__(self, world: Any, obs: Any, action: Any) -> None:
        t = float(world.sim.time)
        if self.next is not None and t + 1e-9 < self.next:
            return
        self.next = (t if self.next is None else self.next) + self.dt
        q = np.asarray(obs.joints.positions, dtype=np.float64)
        self.t.append(t)
        self.state.append(q)
        # the label a demonstrator holds for this step when it differs from what it executed (DART, DAgger)
        label = getattr(world, "label", None)
        a = label if label is not None else action
        self.action.append(np.asarray(a, dtype=np.float64) if a is not None else (self.action[-1] if self.action else q))
        for c in self.cameras:
            self.jpegs[c].append(self._jpeg(world.sim.render(c)))

    def __len__(self) -> int:
        return len(self.t)

    def save(self, path: Path) -> Path:
        from robots_sim_contracts.recording import save

        return save(path, self.t, self.state, self.action, self.jpegs)
