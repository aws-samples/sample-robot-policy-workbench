"""A LeRobot v3.0 dataset writer (``codebase_version: v3.0``, LeRobot >= 0.4) with pyarrow + ffmpeg.

Same on-disk layout, schemas and statistics as ``LeRobotDataset.create(...).save_episode()...finalize()``, without
PyTorch or LeRobot in the job image:

    meta/info.json                                   features, fps, robot_type, file layout, totals, splits
    meta/stats.json                                  per feature: min max mean std count q01 q10 q50 q90 q99
    meta/tasks.parquet                               task string (pandas index) -> task_index
    meta/episodes/chunk-000/file-000.parquet         one row per episode: tasks, length, data/video file + span,
                                                     per-episode stats, plus robots-sim ground truth and provenance
    data/chunk-XXX/file-YYY.parquet                  one row per frame (episodes appended until data_files_size_in_mb)
    videos/<key>/chunk-XXX/file-YYY.mp4              per camera, episodes concatenated until video_files_size_in_mb;
                                                     an episode is [from_timestamp, to_timestamp) of its file

Image statistics are per channel in [0, 1] over frames sampled as LeRobot samples them; global statistics of
numeric features are exact, image ones aggregated from the episodes (as LeRobot aggregates them).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robots_sim_contracts.dataset import units_json

from .episode import EpisodeFrames

CODEBASE_VERSION = "v3.0"
CHUNK_FILE = "chunk-{chunk_index:03d}/file-{file_index:03d}"
DATA_PATH = "data/" + CHUNK_FILE + ".parquet"
VIDEO_PATH = "videos/{video_key}/" + CHUNK_FILE + ".mp4"
EPISODES_PATH = "meta/episodes/" + CHUNK_FILE + ".parquet"
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
QKEYS = tuple(f"q{int(round(q * 100)):02d}" for q in QUANTILES)
DEFAULT_FEATURES = {
    "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    "frame_index": {"dtype": "int64", "shape": [1], "names": None},
    "episode_index": {"dtype": "int64", "shape": [1], "names": None},
    "index": {"dtype": "int64", "shape": [1], "names": None},
    "task_index": {"dtype": "int64", "shape": [1], "names": None},
}
VCODECS = {"libsvtav1": ("libsvtav1", "av1"), "h264": ("libx264", "h264")}   # LeRobot name -> (ffmpeg encoder, codec)


def ffmpeg_encoders() -> set[str]:
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.startswith(" V")}


def resolve_vcodec(vcodec: str) -> str:
    """The requested codec if this ffmpeg can encode it, else h264 (every LeRobot decoder reads both)."""
    if vcodec not in VCODECS:
        raise ValueError(f"vcodec must be one of {sorted(VCODECS)}")
    enc = ffmpeg_encoders()
    if VCODECS[vcodec][0] in enc:
        return vcodec
    if VCODECS["h264"][0] in enc:
        print(f"[dataset] ffmpeg has no {VCODECS[vcodec][0]} encoder; encoding videos as h264", flush=True)
        return "h264"
    raise RuntimeError("ffmpeg with libsvtav1 or libx264 is required to encode the dataset videos")


def timescale_opts(fps: int) -> list[str]:
    """MP4 time scales that make every frame boundary exact (1000 ticks per frame). The default movie time scale
    (1/1000 s) rounds an episode's duration, and ffmpeg's concat demuxer then shifts every later episode of the
    file by up to a millisecond, which LeRobot's 0.1 ms timestamp tolerance rejects."""
    return ["-video_track_timescale", str(fps * 1000), "-movie_timescale", str(fps * 1000)]


def on_grid_bsf() -> str:
    """A bitstream filter that puts every packet back on its frame (1000 ticks per frame, timescale_opts): ffmpeg's
    concat demuxer offsets each part in microseconds, and with tens of parts in a file the remainders add up to a few
    ticks (seen from frame ~46 000 of a 60-episode file: 0.2 ms by the end, past LeRobot's 0.1 ms tolerance). The
    drift is far below half a frame, so rounding restores the exact times without re-encoding."""
    return "setts=pts=round(PTS/1000)*1000:dts=round(DTS/1000)*1000"


def retime(src: Path, out: Path, fps: int) -> None:
    """Copy a video with every frame on its exact time (a stream copy: no re-encoding)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0", "-c", "copy",
                        "-bsf:v", on_grid_bsf(), *timescale_opts(fps), "-movflags", "+faststart", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg retime failed for {src.name}: {r.stderr[-800:]}")


def encode_jpegs(jpegs: list[bytes], out: Path, fps: int, vcodec: str) -> None:
    """One MP4 with exactly one frame per JPEG, at ``fps``; LeRobot's encoder settings (GOP 2, CRF 30)."""
    encoder = VCODECS[vcodec][0]
    opts = ["-g", "2", "-crf", "30"] + (["-preset", "12"] if encoder == "libsvtav1" else ["-preset", "medium"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(fps),
           "-c:v", "mjpeg", "-i", "-", "-c:v", encoder, *opts, "-pix_fmt", "yuv420p", "-r", str(fps), "-an",
           *timescale_opts(fps), str(out)]
    with tempfile.TemporaryFile() as errf:     # a file, not a pipe: ffmpeg can't block on a full stderr pipe
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errf)
        try:
            for j in jpegs:
                p.stdin.write(j)
            p.stdin.close()
        except BrokenPipeError:
            pass
        rc = p.wait()
        errf.seek(0)
        err = errf.read().decode(errors="replace")
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed encoding {out.name}: {err[-800:]}")


def concat_videos(parts: list[Path], out: Path, fps: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(parts) == 1:
        shutil.copyfile(parts[0], out)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
        f.write("ffconcat version 1.0\n" + "".join(f"file '{p.resolve()}'\n" for p in parts))
        lst = f.name
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                            "-c", "copy", "-bsf:v", on_grid_bsf(), *timescale_opts(fps), "-movflags", "+faststart",
                            str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed for {out}: {r.stderr[-800:]}")
    finally:
        Path(lst).unlink(missing_ok=True)


def video_frames(path: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


# ----------------------------------------------------------------------------- statistics


def feature_stats(a: np.ndarray, axis, keepdims: bool = False) -> dict[str, np.ndarray]:
    a64 = a.astype(np.float64)
    st = {"min": np.min(a, axis=axis, keepdims=keepdims), "max": np.max(a, axis=axis, keepdims=keepdims),
          "mean": np.mean(a64, axis=axis, keepdims=keepdims), "std": np.std(a64, axis=axis, keepdims=keepdims),
          "count": np.array([a.shape[0]])}
    for k, q in zip(QKEYS, QUANTILES):
        st[k] = np.quantile(a64, q, axis=axis, keepdims=keepdims)
    return st


def sample_indices(n: int) -> list[int]:
    """LeRobot's image-statistics sampling (estimate_num_samples): 100 frames up to ~500, then n**0.75."""
    k = n if n < 100 else max(100, min(int(n ** 0.75), 10_000))
    return np.round(np.linspace(0, n - 1, k)).astype(int).tolist()


def image_stats(jpegs: list[bytes]) -> dict[str, np.ndarray]:
    from PIL import Image

    imgs = []
    for i in sample_indices(len(jpegs)):
        img = np.asarray(Image.open(BytesIO(jpegs[i])).convert("RGB")).transpose(2, 0, 1)      # CHW uint8
        _, h, w = img.shape
        if max(h, w) >= 300:                                       # auto_downsample_height_width
            f = int(w / 150) if w > h else int(h / 150)
            img = img[:, ::f, ::f]
        imgs.append(img)
    st = feature_stats(np.stack(imgs), axis=(0, 2, 3), keepdims=True)
    return {k: (v[0] if k != "count" else v) / (255.0 if k != "count" else 1) for k, v in st.items()}


def aggregate(stats: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """LeRobot's aggregate_feature_stats: count-weighted means, pooled variance, weighted quantiles."""
    counts = np.array([s["count"][0] for s in stats], dtype=np.float64)
    w = counts / counts.sum()
    shape = (-1,) + (1,) * np.asarray(stats[0]["mean"]).ndim
    means = np.stack([s["mean"] for s in stats])
    mean = (means * w.reshape(shape)).sum(0)
    var = ((np.stack([s["std"] for s in stats]) ** 2 + (means - mean) ** 2) * w.reshape(shape)).sum(0)
    out = {"min": np.min(np.stack([s["min"] for s in stats]), 0), "max": np.max(np.stack([s["max"] for s in stats]), 0),
           "mean": mean, "std": np.sqrt(var), "count": np.array([int(counts.sum())])}
    for k in QKEYS:
        if all(k in s for s in stats):     # older datasets (v2.1) carry no per-episode quantiles
            out[k] = (np.stack([s[k] for s in stats]) * w.reshape(shape)).sum(0)
    return out


def _jsonable(st: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: np.asarray(v).tolist() for k, v in st.items()}


# ----------------------------------------------------------------------------- writer


def features_for(spec: dict, image_shapes: dict[str, tuple[int, int]], fps: int, vcodecs: dict[str, str]) -> dict[str, dict]:
    """info.json features of a robot's dataset spec (``robots_sim_contracts.dataset.dataset_spec``)."""
    f: dict[str, dict] = {
        "observation.state": {"dtype": "float32", "shape": [len(spec["state"]["names"])], "names": spec["state"]["names"]},
        "action": {"dtype": "float32", "shape": [len(spec["action"]["names"])], "names": spec["action"]["names"]},
    }
    for c in spec["cameras"]:
        h, w = image_shapes.get(c["key"], (c["height"], c["width"]))
        f[c["key"]] = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                       "info": {"video.height": h, "video.width": w, "video.codec": VCODECS[vcodecs[c["key"]]][1],
                                "video.pix_fmt": "yuv420p", "video.is_depth_map": bool(c.get("depth_max_m")),
                                **({"video.depth_max_m": c["depth_max_m"]} if c.get("depth_max_m") else {}),
                                "video.fps": fps,
                                "video.channels": 3, "has_audio": False}}
    f["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
    f["next.success"] = {"dtype": "bool", "shape": [1], "names": None}
    f["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    # strands-robots' recording field: when each frame was read (a stalled or held sample shows); never a policy input
    f["time.measured"] = {"dtype": "float64", "shape": [1], "names": ["seconds"]}
    return {**f, **DEFAULT_FEATURES}


class LeRobotV3Writer:
    def __init__(self, root: Path, spec: dict, *, fps: int, vcodec: str = "libsvtav1", data_file_mb: int = 100,
                 video_file_mb: int = 200, chunks_size: int = 1000) -> None:
        self.root, self.spec, self.fps = Path(root), spec, int(fps)
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"{self.root} is not empty")
        self.root.mkdir(parents=True, exist_ok=True)
        self.vcodec = resolve_vcodec(vcodec)
        self.data_mb, self.video_mb, self.chunks_size = data_file_mb, video_file_mb, chunks_size
        self.tmp = Path(tempfile.mkdtemp(prefix="lerobot-v3-"))
        self.cam_keys = [c["key"] for c in spec["cameras"]]
        self.image_shapes: dict[str, tuple[int, int]] = {}
        self.vcodecs: dict[str, str] = {}          # per camera: SVT-AV1 needs frames of at least 64 x 64
        self.tasks: dict[str, int] = {}
        self.episodes: list[dict[str, Any]] = []
        self.ep_stats: list[dict[str, dict]] = []
        self.numeric: dict[str, list[np.ndarray]] = {}
        self.total_frames = 0
        self.data = {"chunk": 0, "file": 0, "tables": [], "bytes": 0}
        self.video = {k: {"chunk": 0, "file": 0, "parts": [], "bytes": 0, "t": 0.0} for k in self.cam_keys}

    # -- files -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _next(chunk: int, file: int, size: int) -> tuple[int, int]:
        return (chunk + 1, 0) if file == size - 1 else (chunk, file + 1)

    def _flush_data(self) -> None:
        d = self.data
        if not d["tables"]:
            return
        path = self.root / DATA_PATH.format(chunk_index=d["chunk"], file_index=d["file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(d["tables"]), path)
        d["chunk"], d["file"] = self._next(d["chunk"], d["file"], self.chunks_size)
        d["tables"], d["bytes"] = [], 0

    def _flush_video(self, key: str) -> None:
        v = self.video[key]
        if not v["parts"]:
            return
        out = self.root / VIDEO_PATH.format(video_key=key, chunk_index=v["chunk"], file_index=v["file"])
        concat_videos(v["parts"], out, self.fps)
        for p in v["parts"]:
            p.unlink(missing_ok=True)
        v["chunk"], v["file"] = self._next(v["chunk"], v["file"], self.chunks_size)
        v["parts"], v["bytes"], v["t"] = [], 0, 0.0

    def _schema(self) -> pa.Schema:
        ds, da = len(self.spec["state"]["names"]), len(self.spec["action"]["names"])
        return pa.schema([("observation.state", pa.list_(pa.float32(), ds)), ("action", pa.list_(pa.float32(), da)),
                          ("next.reward", pa.float32()), ("next.success", pa.bool_()), ("next.done", pa.bool_()),
                          ("time.measured", pa.float64()), ("timestamp", pa.float32()), ("frame_index", pa.int64()), ("episode_index", pa.int64()),
                          ("index", pa.int64()), ("task_index", pa.int64())])

    # -- episodes --------------------------------------------------------------------------------------------------
    def add_episode(self, ep: EpisodeFrames, source: dict[str, Any] | None = None) -> int:
        """Append one episode. All-or-nothing: the videos are encoded and checked, and the statistics computed,
        before anything is committed, so an episode that fails here (raises) leaves the dataset unchanged."""
        from PIL import Image

        n, idx = len(ep), len(self.episodes)
        if n == 0:
            raise ValueError("empty episode")
        # -- 1. prepare (no state changes) ------------------------------------------------------------------------
        shapes, codecs, parts, stats = {}, {}, {}, {}
        try:
            for key in self.cam_keys:
                jpegs = ep.images[key]
                if len(jpegs) != n:
                    raise ValueError(f"{key}: {len(jpegs)} frames for {n} rows")
                w, h = Image.open(BytesIO(jpegs[0])).size
                shapes[key] = (h, w)
                if key in self.image_shapes and self.image_shapes[key] != (h, w):
                    raise ValueError(f"{key}: {w}x{h} frames, but the dataset's are "
                                     f"{self.image_shapes[key][1]}x{self.image_shapes[key][0]}")
                small = self.vcodec == "libsvtav1" and min(w, h) < 64
                codecs[key] = self.vcodecs.get(key) or ("h264" if small else self.vcodec)
                part = self.tmp / f"{key}-{idx:06d}.mp4"
                parts[key] = part
                encode_jpegs(jpegs, part, self.fps, codecs[key])
                got = video_frames(part)
                if got != n:
                    raise RuntimeError(f"{key}: encoded {got} frames for {n} rows")
                stats[key] = image_stats(jpegs)
        except BaseException:
            for part in parts.values():
                part.unlink(missing_ok=True)
            raise
        task_index = self.tasks.get(ep.task, len(self.tasks))
        cols = {
            "observation.state": ep.state, "action": ep.action, "next.reward": ep.reward, "next.success": ep.success,
            "next.done": ep.done, "timestamp": (np.arange(n) / self.fps).astype(np.float32),
            "time.measured": (ep.measured if ep.measured is not None else np.arange(n) / self.fps).astype(np.float64),
            "frame_index": np.arange(n, dtype=np.int64), "episode_index": np.full(n, idx, dtype=np.int64),
            "index": np.arange(self.total_frames, self.total_frames + n, dtype=np.int64),
            "task_index": np.full(n, task_index, dtype=np.int64),
        }
        schema = self._schema()
        arrays = []
        for f in schema:
            v = cols[f.name]
            if pa.types.is_fixed_size_list(f.type):
                arrays.append(pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), pa.float32()), f.type.list_size))
            else:
                arrays.append(pa.array(v, f.type))
        table = pa.Table.from_arrays(arrays, schema=schema)
        numeric = {}
        for name in ("observation.state", "action", "next.reward", "next.success", "next.done", "time.measured", "timestamp",
                     "frame_index", "episode_index", "index", "task_index"):
            numeric[name] = cols[name] if cols[name].ndim == 2 else cols[name].reshape(-1, 1)
            stats[name] = feature_stats(numeric[name], axis=0)
        # -- 2. commit ---------------------------------------------------------------------------------------------
        for key in self.cam_keys:
            if key not in self.image_shapes:
                self.image_shapes[key], self.vcodecs[key] = shapes[key], codecs[key]
                if codecs[key] != self.vcodec:
                    w, h = shapes[key][1], shapes[key][0]
                    print(f"[dataset] {key}: {w}x{h} is below SVT-AV1's 64-pixel minimum; encoding it as h264", flush=True)
        self.tasks.setdefault(ep.task, task_index)
        if self.data["tables"] and (self.data["bytes"] + table.nbytes) / 2**20 > self.data_mb:
            self._flush_data()
        row: dict[str, Any] = {"episode_index": idx, "tasks": [ep.task], "length": n,
                               "data/chunk_index": self.data["chunk"], "data/file_index": self.data["file"],
                               "dataset_from_index": self.total_frames, "dataset_to_index": self.total_frames + n}
        self.data["tables"].append(table)
        self.data["bytes"] += table.nbytes
        for key in self.cam_keys:                  # each camera's part goes to the end of its current file
            part, v = parts[key], self.video[key]
            if v["parts"] and (v["bytes"] + part.stat().st_size) / 2**20 > self.video_mb:
                self._flush_video(key)
            row[f"videos/{key}/chunk_index"] = v["chunk"]
            row[f"videos/{key}/file_index"] = v["file"]
            row[f"videos/{key}/from_timestamp"] = v["t"]
            row[f"videos/{key}/to_timestamp"] = v["t"] + n / self.fps
            v["parts"].append(part)
            v["bytes"] += part.stat().st_size
            v["t"] += n / self.fps
        for name, a in numeric.items():
            self.numeric.setdefault(name, []).append(a)
        for name, st in stats.items():
            for k, val in st.items():
                row[f"stats/{name}/{k}"] = np.asarray(val).tolist()
        row.update(ep.meta)
        row.update({f"source/{k}": v for k, v in (source or {}).items()})
        self.episodes.append(row)
        self.ep_stats.append(stats)
        self.total_frames += n
        return idx

    # -- metadata --------------------------------------------------------------------------------------------------
    def _write_tasks(self) -> None:
        write_tasks_parquet(self.root / "meta" / "tasks.parquet", self.tasks)

    def _write_episodes(self) -> None:
        write_episodes_parquet(self.root / EPISODES_PATH.format(chunk_index=0, file_index=0), self.episodes)

    def finalize(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.episodes:
            raise ValueError("no episodes: nothing to write")
        self._flush_data()
        for key in self.cam_keys:
            self._flush_video(key)
        stats: dict[str, Any] = {}
        for name, arrays in self.numeric.items():
            stats[name] = _jsonable(feature_stats(np.concatenate(arrays), axis=0))
        for key in self.cam_keys:
            stats[key] = _jsonable(aggregate([s[key] for s in self.ep_stats]))
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "stats.json").write_text(json.dumps(stats, indent=4))
        self._write_tasks()
        self._write_episodes()
        info = {
            "codebase_version": CODEBASE_VERSION, "robot_type": self.spec["robot_type"],
            "total_episodes": len(self.episodes), "total_frames": self.total_frames, "total_tasks": len(self.tasks),
            "chunks_size": self.chunks_size, "data_files_size_in_mb": self.data_mb, "video_files_size_in_mb": self.video_mb,
            "fps": self.fps, "splits": {"train": f"0:{len(self.episodes)}"},
            "data_path": DATA_PATH, "video_path": VIDEO_PATH if self.cam_keys else None,
            "features": features_for(self.spec, self.image_shapes, self.fps, self.vcodecs),
        }
        (meta / "info.json").write_text(json.dumps(info, indent=4))
        if (units := units_json(self.spec)) is not None:       # the units the strands-robots recording reads
            (meta / "units.json").write_text(json.dumps(units, indent=2))
        if extra is not None:
            (meta / "robots_sim.json").write_text(json.dumps(extra, indent=1, default=str))
        shutil.rmtree(self.tmp, ignore_errors=True)
        return info


# ----------------------------------------------------------------------------- metadata files (also used by the importer)


def write_tasks_parquet(path: Path, tasks: dict[str, int]) -> None:
    """meta/tasks.parquet as LeRobot writes it: a pandas frame indexed by the task string, column task_index."""
    names = sorted(tasks, key=tasks.get)
    md = {"index_columns": ["__index_level_0__"],
          "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "object",
                              "metadata": {"encoding": "UTF-8"}}],
          "columns": [{"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64",
                       "metadata": None},
                      {"name": None, "field_name": "__index_level_0__", "pandas_type": "unicode", "numpy_type": "object",
                       "metadata": None}],
          "attributes": {}, "creator": {"library": "pyarrow", "version": pa.__version__}, "pandas_version": "2.2.3"}
    schema = pa.schema([("task_index", pa.int64()), ("__index_level_0__", pa.string())],
                       metadata={b"pandas": json.dumps(md).encode()})
    table = pa.Table.from_arrays([pa.array([tasks[t] for t in names], pa.int64()), pa.array(names, pa.string())],
                                 schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def write_episodes_parquet(path: Path, episodes: list[dict[str, Any]]) -> None:
    """meta/episodes/chunk-000/file-000.parquet: one row per episode (all episodes in one file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**r, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0} for r in episodes]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    fields = []
    for k in keys:
        vals = [r.get(k) for r in rows]
        sample = next((v for v in vals if v is not None), None)
        if isinstance(sample, bool):
            t = pa.bool_()
        elif k.startswith(("verdict/", "source/sim_")) or isinstance(sample, float) or k.endswith("_timestamp"):
            t = pa.float64()               # nullable metrics: one type whatever the first episode holds
        elif isinstance(sample, int):
            t = pa.int64()
        else:
            t = None                       # lists and strings: inferred
        fields.append((k, pa.array(vals, t) if t is not None else pa.array(vals)))
    table = pa.Table.from_arrays([a for _, a in fields], names=[k for k, _ in fields])
    pq.write_table(table, path)
