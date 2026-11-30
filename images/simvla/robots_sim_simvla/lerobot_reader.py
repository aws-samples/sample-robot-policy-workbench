"""Read a LeRobot v3 dataset (the layout robots-sim writes, design §5.8) without LeRobot: per episode its joint state
and action arrays, its task string, and its camera frames decoded from the episode's span of each video file.

    ds = LeRobotV3(root)
    ep = ds.episode(3)            # {"state": (T, D), "action": (T, D), "task": str, "length": T}
    frames = ds.frames(3, "observation.images.front", size=384)   # (T, size, size, 3) uint8 RGB
"""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np


class LeRobotV3:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.info = json.loads((self.root / "meta" / "info.json").read_text())
        self.fps = float(self.info["fps"])

    @cached_property
    def episodes(self) -> list[dict]:
        import pyarrow.parquet as pq

        rows: list[dict] = []
        for f in sorted((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
            rows += pq.read_table(f).to_pylist()
        return sorted(rows, key=lambda r: int(r["episode_index"]))

    @cached_property
    def camera_keys(self) -> list[str]:
        return [k for k, v in (self.info.get("features") or {}).items() if v.get("dtype") == "video"]

    @cached_property
    def _frames_table(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        cols = ["observation.state", "action", "episode_index", "frame_index"]
        tables = [pq.read_table(f, columns=cols) for f in sorted((self.root / "data").glob("chunk-*/file-*.parquet"))]
        return pa.concat_tables(tables)

    @cached_property
    def _by_episode(self) -> dict[int, np.ndarray]:
        ep = np.asarray(self._frames_table.column("episode_index").to_numpy())
        out: dict[int, np.ndarray] = {}
        for i in np.unique(ep):
            out[int(i)] = np.nonzero(ep == i)[0]
        return out

    def _column(self, name: str, rows: np.ndarray) -> np.ndarray:
        col = self._frames_table.column(name).take(rows)
        return np.asarray(col.to_pylist(), dtype=np.float32)

    def episode(self, index: int) -> dict:
        rows = self._by_episode[int(index)]
        frame = np.asarray(self._frames_table.column("frame_index").take(rows).to_numpy())
        rows = rows[np.argsort(frame)]
        meta = next(e for e in self.episodes if int(e["episode_index"]) == int(index))
        return {"state": self._column("observation.state", rows), "action": self._column("action", rows),
                "task": (meta.get("tasks") or [""])[0], "length": len(rows)}

    def video_span(self, index: int, key: str) -> tuple[Path, float, int]:
        """The episode's video file for ``key``, its start time in that file, and its number of frames."""
        meta = next(e for e in self.episodes if int(e["episode_index"]) == int(index))
        path = self.root / "videos" / key / (f"chunk-{int(meta[f'videos/{key}/chunk_index']):03d}/"
                                             f"file-{int(meta[f'videos/{key}/file_index']):03d}.mp4")
        return path, float(meta[f"videos/{key}/from_timestamp"]), int(meta["length"])

    def frames(self, index: int, key: str, size: int | None = None) -> np.ndarray:
        """The episode's frames of one camera, (T, H, W, 3) uint8 RGB, optionally resized to size x size."""
        import av

        path, t0, n = self.video_span(index, key)
        out: list[np.ndarray] = []
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            c.seek(int(max(t0 - 1.0, 0.0) / float(s.time_base)), stream=s, any_frame=False, backward=True)
            half = 0.5 / self.fps
            for fr in c.decode(s):
                t = float(fr.pts * s.time_base)
                if t < t0 - half:
                    continue
                img = fr.to_image()
                if size:
                    img = img.resize((size, size))
                out.append(np.asarray(img.convert("RGB")))
                if len(out) >= n:
                    break
        if len(out) < n:          # a short file end: hold the last frame
            out += [out[-1]] * (n - len(out))
        return np.stack(out)


def norm_stats(ds: LeRobotV3, episodes: list[int]) -> dict:
    """SimVLA's extended norm-stats document (mean, std, q01, q99 of state and actions) over these episodes."""
    states = np.concatenate([ds.episode(i)["state"] for i in episodes])
    actions = np.concatenate([ds.episode(i)["action"] for i in episodes])

    def stats(a: np.ndarray) -> dict:
        return {"mean": a.mean(0).tolist(), "std": np.maximum(a.std(0), 1e-3).tolist(),
                "q01": np.quantile(a, 0.01, axis=0).tolist(), "q99": np.quantile(a, 0.99, axis=0).tolist()}

    return {"norm_stats": {"state": stats(states), "actions": stats(actions)},
            "metadata": {"episodes": len(episodes), "frames": int(len(states))}}
