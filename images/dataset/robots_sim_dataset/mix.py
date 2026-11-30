"""Mix LeRobot v3.0 datasets into one (``POST /v1/datasets {mix: [...]}``), without decoding a frame.

Each source contributes its first ``episodes`` episodes (all when unset); the proportions of a mixture are set by these
counts. The sources must have the same fps, and their common features the same dtypes and shapes; the mixture keeps
the features every source has (a robots-sim export's labels, ``next.*`` and ``time.measured``, are dropped when a Hub
dataset without them is mixed in), which must include the state, the action and a camera. What it is made of:

  * data      every source data file an episode uses is filtered to the chosen episodes and rewritten with new
              ``episode_index``, ``index`` and ``task_index`` values;
  * videos    every source video file an episode uses is copied (stream copy, every frame put back on its exact
              time) under a new file index: an episode keeps its ``[from_timestamp, to_timestamp)`` span in its file
              (frames of unchosen episodes stay unused). Mixing one dataset alone repairs an older export's drift;
  * meta      episodes keep their per-episode statistics and robots-sim columns, plus ``mix/source`` and
              ``mix/source_episode``; tasks are merged; global statistics are aggregated from the chosen episodes'
              statistics as LeRobot aggregates them.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from robots_sim_contracts.dataset import features_summary

from .lerobot_v3 import (CODEBASE_VERSION, DATA_PATH, EPISODES_PATH, VIDEO_PATH, _jsonable, aggregate, retime,
                         write_episodes_parquet, write_tasks_parquet)

MAX_SOURCES = 8


def _info(root: Path) -> dict[str, Any]:
    info = json.loads((root / "meta" / "info.json").read_text())
    if info.get("codebase_version") != CODEBASE_VERSION:
        raise ValueError(f"{root.name}: a LeRobot {info.get('codebase_version')} dataset; only v3.0 datasets mix")
    return info


def _episodes(root: Path) -> list[dict[str, Any]]:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    rows = [r for f in files for r in pq.read_table(f).to_pylist()]
    return sorted(rows, key=lambda r: int(r["episode_index"]))


def _tasks(root: Path) -> dict[int, str]:
    t = pq.read_table(root / "meta" / "tasks.parquet")
    names = t.column("__index_level_0__" if "__index_level_0__" in t.column_names else "task").to_pylist()
    return dict(zip(t.column("task_index").to_pylist(), names))


def _signature(features: dict[str, Any]) -> dict[str, tuple]:
    """What must match between sources: each feature's dtype and shape (not its video encoding)."""
    return {k: (f.get("dtype"), tuple(f.get("shape") or ())) for k, f in features.items()}


REQUIRED = ("observation.state", "action")


def common_features(infos: list[dict[str, Any]], names: list[str]) -> tuple[list[str], list[str]]:
    """(the features every source has, in the first source's order; those dropped). Raises when the sources cannot mix."""
    first = infos[0]
    for info, name in zip(infos[1:], names[1:]):
        if info.get("fps") != first.get("fps"):
            raise ValueError(f"{name} is recorded at {info.get('fps')} fps, {names[0]} at {first.get('fps')}: "
                             "a mixture has one frame rate")
    keys = [k for k in first["features"] if all(k in i["features"] for i in infos)]
    sig = _signature(first["features"])
    for info, name in zip(infos[1:], names[1:]):
        other = _signature(info["features"])
        diff = sorted(k for k in keys if sig[k] != other[k])
        if diff:
            raise ValueError(f"{name} and {names[0]} have different features ({', '.join(diff)}): they cannot mix")
    missing = [k for k in REQUIRED if k not in keys]
    cams = [k for k in keys if first["features"][k].get("dtype") == "video"]
    if missing or not cams:
        raise ValueError(f"the sources share no {' or '.join(missing) or 'camera'}: they cannot mix")
    dropped = sorted({k for i in infos for k in i["features"]} - set(keys))
    return keys, dropped


def _next(chunk: int, file: int, size: int) -> tuple[int, int]:
    return (chunk + 1, 0) if file == size - 1 else (chunk, file + 1)


def mix_datasets(sources: list[dict[str, Any]], out: Path, *, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    """``sources``: ``[{"root": Path, "name": str, "episodes": int | None}]``; writes the mixture into ``out`` (empty or
    absent) and returns its summary."""
    if not 1 <= len(sources) <= MAX_SOURCES:
        raise ValueError(f"a mixture has 1 to {MAX_SOURCES} sources")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    roots = [Path(s["root"]) for s in sources]
    names = [str(s.get("name") or r.name) for s, r in zip(sources, roots)]
    infos = [_info(r) for r in roots]
    keys, dropped = common_features(infos, names)
    first = {**infos[0], "features": {k: infos[0]["features"][k] for k in keys}}
    chunks_size = int(first.get("chunks_size") or 1000)
    cams = [k for k in keys if first["features"][k].get("dtype") == "video"]
    gone = tuple(f"stats/{k}/" for k in dropped) + tuple(f"videos/{k}/" for k in dropped)
    tasks: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    data_pos, video_pos = (0, 0), {k: (0, 0) for k in cams}
    total = 0
    per_source = []
    for src, root, name, info in zip(sources, roots, names, infos):
        eps = _episodes(root)
        n = src.get("episodes")
        if n is not None and not 1 <= int(n) <= len(eps):
            raise ValueError(f"{name} has {len(eps)} episodes; asked for {n}")
        chosen = eps[: int(n)] if n is not None else eps
        src_tasks = _tasks(root)
        task_map = {}
        for old, task in src_tasks.items():
            task_map[old] = tasks.setdefault(task, len(tasks))
        new_ep = {int(e["episode_index"]): len(rows) + i for i, e in enumerate(chosen)}
        # data: each source file once, filtered to the chosen episodes, in episode order
        data_files: dict[tuple[int, int], tuple[int, int]] = {}     # source (chunk, file) -> mixture (chunk, file)
        spans: dict[int, tuple[int, int]] = {}                       # new episode -> [from, to) of the mixture's rows
        for e in chosen:
            key = (int(e["data/chunk_index"]), int(e["data/file_index"]))
            if key in data_files:
                continue
            t = pq.read_table(root / DATA_PATH.format(chunk_index=key[0], file_index=key[1]))
            t = t.select([c for c in t.column_names if c in keys])          # the common features only
            t = t.filter(pc.is_in(t.column("episode_index"), pa.array(list(new_ep), pa.int64())))
            old = t.column("episode_index").to_numpy()
            t = t.set_column(t.column_names.index("episode_index"), "episode_index",
                             pa.array(np.vectorize(new_ep.get)(old) if len(old) else old, pa.int64()))
            if "task_index" in t.column_names:
                ti = t.column("task_index").to_numpy()
                t = t.set_column(t.column_names.index("task_index"), "task_index",
                                 pa.array(np.vectorize(task_map.get)(ti) if len(ti) else ti, pa.int64()))
            t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
            t = t.set_column(t.column_names.index("index"), "index",
                             pa.array(np.arange(total, total + t.num_rows, dtype=np.int64), pa.int64()))
            path = out / DATA_PATH.format(chunk_index=data_pos[0], file_index=data_pos[1])
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, path)
            # where each chosen episode of this file now starts and ends in the mixture
            eps_col = t.column("episode_index").to_numpy()
            for ne in np.unique(eps_col):
                idx = np.nonzero(eps_col == ne)[0]
                spans[int(ne)] = (total + int(idx[0]), total + int(idx[-1]) + 1)
            data_files[key] = data_pos
            total += t.num_rows
            data_pos = _next(*data_pos, chunks_size)
        # videos: each source file once, copied unchanged
        video_files: dict[tuple[str, int, int], tuple[int, int]] = {}
        for e in chosen:
            for cam in cams:
                key = (cam, int(e[f"videos/{cam}/chunk_index"]), int(e[f"videos/{cam}/file_index"]))
                if key in video_files:
                    continue
                dst = out / VIDEO_PATH.format(video_key=cam, chunk_index=video_pos[cam][0], file_index=video_pos[cam][1])
                dst.parent.mkdir(parents=True, exist_ok=True)
                # a stream copy that also puts every frame back on its exact time (older exports drifted: lerobot_v3)
                retime(root / VIDEO_PATH.format(video_key=cam, chunk_index=key[1], file_index=key[2]), dst,
                       int(first.get("fps") or 30))
                video_files[key] = video_pos[cam]
                video_pos[cam] = _next(*video_pos[cam], chunks_size)
        for e in chosen:
            ne = new_ep[int(e["episode_index"])]
            lo, hi = spans[ne]
            d = data_files[(int(e["data/chunk_index"]), int(e["data/file_index"]))]
            row = {k: v for k, v in e.items() if not k.startswith(("meta/episodes/", *gone))}
            row.update({"episode_index": ne, "data/chunk_index": d[0], "data/file_index": d[1],
                        "dataset_from_index": lo, "dataset_to_index": hi, "mix/source": name,
                        "mix/source_episode": int(e["episode_index"])})
            for cam in cams:
                v = video_files[(cam, int(e[f"videos/{cam}/chunk_index"]), int(e[f"videos/{cam}/file_index"]))]
                row[f"videos/{cam}/chunk_index"], row[f"videos/{cam}/file_index"] = v
            rows.append(row)
        per_source.append({"name": name, "episodes": len(chosen), "of": len(eps),
                           "frames": sum(int(e["length"]) for e in chosen)})
    rows.sort(key=lambda r: r["episode_index"])
    stats = _stats(rows, roots, first)
    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "stats.json").write_text(json.dumps(stats, indent=4))
    write_tasks_parquet(meta / "tasks.parquet", tasks)
    write_episodes_parquet(out / EPISODES_PATH.format(chunk_index=0, file_index=0), rows)
    info = {**first, "total_episodes": len(rows), "total_frames": total, "total_tasks": len(tasks),
            "splits": {"train": f"0:{len(rows)}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH if cams else None}
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    units = roots[0] / "meta" / "units.json"
    if units.exists():
        shutil.copyfile(units, meta / "units.json")
    (meta / "robots_sim.json").write_text(json.dumps({**(provenance or {}), "mix": per_source}, indent=1, default=str))
    successes = [r.get("success") for r in rows if r.get("success") is not None]
    return {"episodes": len(rows), "frames": total, "tasks": len(tasks), "fps": first.get("fps"),
            **({"droppedFeatures": dropped} if dropped else {}),
            "successes": sum(1 for s in successes if s) if successes else None, "sources": per_source,
            "robotType": first.get("robot_type"), **features_summary(first["features"]),
            "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}


def _stats(rows: list[dict[str, Any]], roots: list[Path], first: dict[str, Any]) -> dict[str, Any]:
    """Aggregated from the chosen episodes' own statistics; a feature some episode has none for keeps the first
    source's global statistics."""
    fallback = json.loads((roots[0] / "meta" / "stats.json").read_text()) if (roots[0] / "meta" / "stats.json").exists() else {}
    out: dict[str, Any] = {}
    for name in first["features"]:
        keys = sorted({k.split("/")[-1] for r in rows for k in r if k.startswith(f"stats/{name}/")})
        per = []
        for r in rows:
            s = {k: np.asarray(r[f"stats/{name}/{k}"], dtype=np.float64) for k in keys
                 if r.get(f"stats/{name}/{k}") is not None}
            if not {"min", "max", "mean", "std", "count"} <= set(s):
                per = []
                break
            per.append(s)
        if per:
            out[name] = _jsonable(aggregate(per))
        elif name in fallback:
            out[name] = fallback[name]
    return out
