"""Mirror a public LeRobot dataset from the Hugging Face Hub, pinned to one commit, as a LeRobot v3.0 tree.

    # by hand (the job does the same for a dataset the API created with "hub")
    python -m robots_sim_dataset.hub_import LightwheelAI/leisaac-pick-orange --revision main --out ./leisaac_pick_orange

Steps:
  1. resolve the revision to its commit and list the dataset's files (meta/, data/, videos/, images/, README.md);
  2. download every file at that commit and verify it: the SHA-256 the Hub records for LFS files, the git blob id
     for the others. A file that does not verify fails the import: a mirror is byte-identical or it is not made;
  3. a **v3.0** dataset is kept as is. A **v2.1** dataset (one parquet and one MP4 per episode) is converted to v3.0
     without touching a byte of data or video: v3.0 allows one episode per file, so the files are only renamed
     (``data/chunk-000/episode_000007.parquet`` -> ``data/chunk-000/file-007.parquet``, likewise each camera's MP4)
     and the metadata rewritten (``info.json``, ``tasks.parquet``, ``meta/episodes``, ``stats.json``). Numeric
     statistics are recomputed exactly from the data (with the quantiles v2.1 lacks); image statistics are
     aggregated from the dataset's own per-episode statistics;
  4. check the result: every episode's rows and global index, every video's frame count against its episode length.

What the mirror keeps of its origin is in ``meta/robots_sim.json`` (repository, commit, licence, original format).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow.parquet as pq

from robots_sim_contracts.hub import (HubClient, HubError, camera_keys, dataset_files, file_url, licence_of, parse_repo,
                                      tree_url)

from . import __version__
from .lerobot_v3 import (DATA_PATH, EPISODES_PATH, VIDEO_PATH, _jsonable, aggregate, feature_stats,
                         write_episodes_parquet, write_tasks_parquet)

DEFAULT_MAX_BYTES = 60 * 2**30           # the Fargate task has 100 GB of scratch; v2.1 conversion renames in place
NUMERIC_DTYPES = ("float32", "float64", "int64", "int32", "int16", "int8", "uint8", "bool")


def log(msg: str) -> None:
    print(f"[import {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ImportFailed(Exception):
    pass


# ----------------------------------------------------------------------------- download


def git_blob_id(path: Path) -> str:
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())  # noqa: S324 - git's object id, not a security hash
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify(path: Path, f: dict[str, Any]) -> None:
    if path.stat().st_size != f["size"]:
        raise ImportFailed(f"{f['path']}: {path.stat().st_size} bytes, the Hub lists {f['size']}")
    if f.get("sha256"):
        got = sha256_of(path)
        if got != f["sha256"]:
            raise ImportFailed(f"{f['path']}: sha256 {got} does not match the Hub's {f['sha256']}")
    elif f.get("blob"):
        got = git_blob_id(path)
        if got != f["blob"]:
            raise ImportFailed(f"{f['path']}: git blob {got} does not match the Hub's {f['blob']}")


def _fetch(url: str, dest: Path, timeout_s: float) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "robots-sim-dataset-importer"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r, open(tmp, "wb") as out:  # noqa: S310 - huggingface.co
        shutil.copyfileobj(r, out, 1 << 20)
    tmp.replace(dest)


def download(repo: str, commit: str, files: list[dict[str, Any]], root: Path, *, workers: int = 8,
             progress: Callable[[int, int], None] | None = None, deadline: float | None = None,
             fetch: Callable[[str, Path], None] | None = None, retries: int = 3) -> None:
    """Every file at ``commit`` into ``root``, verified; parallel, with retries. Raises ImportFailed."""
    fetch = fetch or (lambda url, dest: _fetch(url, dest, 120.0))
    total = sum(f["size"] for f in files)
    done = [0]
    lock = threading.Lock()

    def one(f: dict[str, Any]) -> None:
        dest = root / f["path"]
        for attempt in range(retries):
            if deadline is not None and time.time() > deadline:
                raise TimeoutError("the import exceeded its time limit (JOB_TIMEOUT_S)")
            try:
                fetch(file_url(repo, commit, f["path"]), dest)
                verify(dest, f)
                break
            except ImportFailed:
                if attempt == retries - 1:
                    raise
            except Exception as e:  # noqa: BLE001 - network: retried, then reported
                if attempt == retries - 1:
                    raise ImportFailed(f"{f['path']}: download failed after {retries} attempts: {e!r}") from e
            time.sleep(2 ** attempt)
        with lock:
            done[0] += f["size"]
            if progress:
                progress(done[0], total)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for fut in as_completed([pool.submit(one, f) for f in files]):
            fut.result()                         # the first failure aborts the import
    except BaseException:
        pool.shutdown(wait=True, cancel_futures=True)   # files not started yet are dropped
        raise
    pool.shutdown(wait=True)


# ----------------------------------------------------------------------------- v2.1 -> v3.0 (metadata only)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _numeric_features(features: dict[str, Any]) -> list[str]:
    return [k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") in NUMERIC_DTYPES]


def _column(table, name: str) -> np.ndarray:
    col = table.column(name).to_pylist()
    a = np.asarray(col, dtype=np.float64)
    return a.reshape(len(col), -1)


def convert_v21(root: Path) -> dict[str, Any]:
    """Rewrite a LeRobot v2.1 tree at ``root`` into v3.0 in place (files renamed, metadata rewritten). Returns notes."""
    meta = root / "meta"
    info = json.loads((meta / "info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise ImportFailed(f"expected a v2.1 dataset, found {info.get('codebase_version')}")
    features: dict[str, Any] = info["features"]
    fps = int(info["fps"])
    chunks = int(info.get("chunks_size") or 1000)
    episodes = sorted(_jsonl(meta / "episodes.jsonl"), key=lambda e: e["episode_index"])
    if not episodes:
        raise ImportFailed("meta/episodes.jsonl lists no episodes")
    if [e["episode_index"] for e in episodes] != list(range(len(episodes))):
        raise ImportFailed("episode indices are not 0..N-1: this importer does not renumber episodes")
    tasks = {t["task"]: int(t["task_index"]) for t in _jsonl(meta / "tasks.jsonl")}
    ep_stats = {e["episode_index"]: e["stats"] for e in _jsonl(meta / "episodes_stats.jsonl")}
    videos = [k for k in camera_keys(features) if features[k]["dtype"] == "video"]
    old_data, old_video = info["data_path"], info.get("video_path")
    rows: list[dict[str, Any]] = []
    numeric = {k: [] for k in _numeric_features(features)}
    frame = 0
    for e in episodes:
        i = int(e["episode_index"])
        old_chunk, chunk, file = i // chunks, i // 1000, i % 1000
        src = root / old_data.format(episode_chunk=old_chunk, episode_index=i)
        dst = root / DATA_PATH.format(chunk_index=chunk, file_index=file)
        if not src.exists():
            raise ImportFailed(f"episode {i}: {src.relative_to(root)} is missing")
        table = pq.read_table(src)
        n = table.num_rows
        if n != int(e["length"]):
            raise ImportFailed(f"episode {i}: {n} rows, meta/episodes.jsonl says {e['length']}")
        index = table.column("index").to_numpy()
        if int(index[0]) != frame or int(index[-1]) != frame + n - 1:
            raise ImportFailed(f"episode {i}: global index {int(index[0])}..{int(index[-1])}, expected "
                               f"{frame}..{frame + n - 1}")
        for k in numeric:
            if k in table.column_names:
                numeric[k].append(_column(table, k))
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dst)
        row: dict[str, Any] = {"episode_index": i, "tasks": list(e.get("tasks") or []), "length": n,
                               "data/chunk_index": chunk, "data/file_index": file,
                               "dataset_from_index": frame, "dataset_to_index": frame + n}
        for k in videos:
            vsrc = root / old_video.format(episode_chunk=old_chunk, video_key=k, episode_index=i)
            if not vsrc.exists():
                raise ImportFailed(f"episode {i}: {vsrc.relative_to(root)} is missing")
            vdst = root / VIDEO_PATH.format(video_key=k, chunk_index=chunk, file_index=file)
            vdst.parent.mkdir(parents=True, exist_ok=True)
            vsrc.replace(vdst)
            row.update({f"videos/{k}/chunk_index": chunk, f"videos/{k}/file_index": file,
                        f"videos/{k}/from_timestamp": 0.0, f"videos/{k}/to_timestamp": n / fps})
        for feat, st in (ep_stats.get(i) or {}).items():
            for stat, val in st.items():
                row[f"stats/{feat}/{stat}"] = val
        rows.append(row)
        frame += n
    for t in (row_task for r in rows for row_task in r["tasks"]):
        tasks.setdefault(t, len(tasks))
    # statistics: numeric features exactly from the data, images from the per-episode statistics
    stats: dict[str, Any] = {}
    for k, arrays in numeric.items():
        if arrays:
            stats[k] = _jsonable(feature_stats(np.concatenate(arrays), axis=0))
    for k in camera_keys(features):
        per_ep = [{s: np.asarray(v, dtype=np.float64) for s, v in st[k].items()} for st in ep_stats.values() if k in st]
        if per_ep and all("count" in s for s in per_ep):
            stats[k] = _jsonable(aggregate(per_ep))
    for k, f in features.items():                   # v3.0 keeps the video description under "info" only
        if isinstance(f, dict) and "video_info" in f:
            f.setdefault("info", f["video_info"])
            del f["video_info"]
    # the old layout's leftovers, then the new metadata
    for p in ("episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl", "stats.json"):
        (meta / p).unlink(missing_ok=True)
    for d in sorted((root / "videos").glob("chunk-*")):      # v2.1's videos/chunk-XXX/<key>/, now empty
        if not any(p.is_file() for p in d.rglob("*")):
            shutil.rmtree(d)
    write_tasks_parquet(meta / "tasks.parquet", tasks)
    write_episodes_parquet(root / EPISODES_PATH.format(chunk_index=0, file_index=0), rows)
    (meta / "stats.json").write_text(json.dumps(stats, indent=4))
    for k in ("total_chunks", "total_videos"):
        info.pop(k, None)
    info.update(codebase_version="v3.0", chunks_size=1000, data_files_size_in_mb=100, video_files_size_in_mb=500,
                total_episodes=len(rows), total_frames=frame, total_tasks=len(tasks), data_path=DATA_PATH,
                video_path=VIDEO_PATH if videos else None, splits=info.get("splits") or {"train": f"0:{len(rows)}"})
    (meta / "info.json").write_text(json.dumps(info, indent=4))
    return {"from": "v2.1", "episodes": len(rows), "frames": frame, "note": "one data and one video file per episode"}


# ----------------------------------------------------------------------------- checks and summary


def video_frame_count(path: Path) -> int | None:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                            "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True,
                           timeout=120)
        return int(r.stdout.strip().split(",")[0]) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def check_v3(root: Path, *, probe_videos: bool = True) -> dict[str, Any]:
    """The v3.0 tree's facts, and what does not add up (``warnings``; an ``errors`` entry fails the import)."""
    meta = root / "meta"
    try:
        info = json.loads((meta / "info.json").read_text())
    except (OSError, ValueError) as e:
        raise ImportFailed(f"meta/info.json unreadable: {e}") from e
    if info.get("codebase_version") != "v3.0":
        raise ImportFailed(f"codebase_version {info.get('codebase_version')!r}, expected v3.0")
    ep_files = sorted((meta / "episodes").rglob("*.parquet"))
    if not ep_files:
        raise ImportFailed("meta/episodes/ has no parquet file")
    eps = [r for p in ep_files for r in pq.read_table(p).to_pylist()]
    eps.sort(key=lambda r: r["episode_index"])
    features = info["features"]
    cams = camera_keys(features)
    errors, warnings = [], []
    if not (meta / "stats.json").exists():
        warnings.append("meta/stats.json is missing: training computes no normalisation without it")
    tasks: list[str] = []
    if (meta / "tasks.parquet").exists():
        t = pq.read_table(meta / "tasks.parquet")
        idx = "__index_level_0__" if "__index_level_0__" in t.column_names else ("task" if "task" in t.column_names else None)
        tasks = [str(x) for x in t.column(idx).to_pylist()] if idx else []
    frames = sum(int(r["length"]) for r in eps)
    if frames != int(info.get("total_frames", frames)):
        errors.append(f"episodes add up to {frames} frames, info.json says {info.get('total_frames')}")
    seen_files: dict[str, int] = {}
    for r in eps:
        dp = root / info["data_path"].format(chunk_index=r["data/chunk_index"], file_index=r["data/file_index"])
        if not dp.exists():
            errors.append(f"episode {r['episode_index']}: {dp.relative_to(root)} is missing")
        for k in cams:
            if features[k]["dtype"] != "video":
                continue
            vp = root / info["video_path"].format(video_key=k, chunk_index=r[f"videos/{k}/chunk_index"],
                                                  file_index=r[f"videos/{k}/file_index"])
            if not vp.exists():
                errors.append(f"episode {r['episode_index']}: {vp.relative_to(root)} is missing")
                continue
            span = float(r[f"videos/{k}/to_timestamp"])
            seen_files[str(vp)] = max(seen_files.get(str(vp), 0), int(round(span * float(info["fps"]))))
    if probe_videos:
        for vp, need in sorted(seen_files.items()):
            got = video_frame_count(Path(vp))
            if got is not None and got < need:
                warnings.append(f"{Path(vp).relative_to(root)}: {got} frames, its episodes need {need}")
    if errors:
        raise ImportFailed("; ".join(errors[:10]) + (f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""))
    codecs = sorted({str((features[k].get("info") or {}).get("video.codec")) for k in cams if features[k]["dtype"] == "video"})
    return {"episodes": len(eps), "frames": frames, "tasks": len(tasks) or int(info.get("total_tasks") or 0),
            "taskNames": tasks[:20], "fps": info["fps"], "robotType": info.get("robot_type"),
            "cameras": [{"key": k, "shape": features[k].get("shape"), "dtype": features[k]["dtype"]} for k in cams],
            "state": (features.get("observation.state") or {}).get("names"),
            "action": (features.get("action") or {}).get("names"),
            "vcodec": ",".join(c for c in codecs if c != "None") or None,
            "features": sorted(features), "warnings": warnings[:50],
            "bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file())}


# ----------------------------------------------------------------------------- the import


def import_dataset(repo: str, revision: str, out: Path, *, client: HubClient | None = None,
                   max_bytes: int = DEFAULT_MAX_BYTES, progress: Callable[[dict], None] | None = None,
                   deadline: float | None = None, fetch: Callable[[str, Path], None] | None = None,
                   probe_videos: bool = True) -> dict[str, Any]:
    """Mirror ``repo@revision`` into ``out`` (empty or absent) as LeRobot v3.0; returns the summary."""
    client = client or HubClient()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    info = client.dataset_info(repo, revision)
    commit = info["sha"]
    files = dataset_files(info)
    if not any(f["path"] == "meta/info.json" for f in files):
        raise ImportFailed(f"{repo}@{commit[:10]} has no meta/info.json: not a LeRobot dataset")
    total = sum(f["size"] for f in files)
    if total > max_bytes:
        raise ImportFailed(f"{repo} is {total / 2**30:.1f} GiB; at most {max_bytes / 2**30:.0f} GiB can be imported")
    log(f"{repo}@{commit}: {len(files)} files, {total / 2**20:.0f} MiB")
    last = [0.0]

    def on_bytes(done: int, tot: int) -> None:
        if progress and (time.time() - last[0] > 5 or done == tot):
            last[0] = time.time()
            progress({"phase": "downloading", "bytesDone": done, "bytesTotal": tot})

    out.mkdir(parents=True, exist_ok=True)
    download(repo, commit, files, out, progress=on_bytes, deadline=deadline, fetch=fetch)
    fmt = json.loads((out / "meta" / "info.json").read_text()).get("codebase_version")
    conversion = None
    if fmt == "v2.1":
        if progress:
            progress({"phase": "converting"})
        conversion = convert_v21(out)
        log(f"converted v2.1 -> v3.0: {conversion}")
    elif fmt != "v3.0":
        raise ImportFailed(f"{repo} is a LeRobot {fmt} dataset; only v2.1 (converted) and v3.0 can be imported")
    if progress:
        progress({"phase": "checking"})
    summary = check_v3(out, probe_videos=probe_videos)
    licence = licence_of(info)
    origin = {"importer": f"robots_sim_dataset {__version__}", "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "source": {"hub": repo, "revision": revision, "commit": commit, "url": tree_url(repo, commit),
                         "licence": licence},
              "originalFormat": fmt, "conversion": conversion, "files": len(files), "sourceBytes": total}
    (out / "meta" / "robots_sim.json").write_text(json.dumps(origin, indent=1))
    summary.update(commit=commit, licence=licence, originalFormat=fmt, converted=conversion is not None,
                   sourceBytes=total, successes=None, skipped=[])
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m robots_sim_dataset.hub_import", description=__doc__.split("\n\n")[0])
    ap.add_argument("repo", help="owner/name or https://huggingface.co/datasets/owner/name")
    ap.add_argument("--revision", help="branch, tag or commit (default: main)")
    ap.add_argument("--out", required=True, help="output directory (must be empty or absent)")
    ap.add_argument("--max-gib", type=float, default=DEFAULT_MAX_BYTES / 2**30)
    a = ap.parse_args(argv)
    try:
        repo, rev = parse_repo(a.repo, a.revision)
        summary = import_dataset(repo, rev, Path(a.out), max_bytes=int(a.max_gib * 2**30),
                                 progress=lambda p: log(json.dumps(p)))
    except (HubError, ImportFailed) as e:
        print(f"import failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["import_dataset", "convert_v21", "check_v3", "download", "ImportFailed"]
