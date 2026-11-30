"""The converter job: scored episodes of one or more runs -> one LeRobot v3 dataset, labelled by ground truth.

    # a dataset the API created (ECS task on Fargate): the job reads its item, converts, uploads, reports
    DATASET_ID=<id> DATA_BUCKET=<bucket> RUNS_TABLE=<table> python -m robots_sim_dataset.job

    # by hand, from the data bucket or a local copy of it (same layout), to a local directory or S3
    python -m robots_sim_dataset.job --source s3://<bucket> --robot so101 --run <runId> [--run <runId> ...] \
        --out ./pick_orange_v3 [--only-success] [--fps 30] [--vcodec libsvtav1|h264]
    # a dev-box artefacts directory (docker compose): --source /artifacts --run . --packages ./packages

Per episode: verdict.json (only scored episodes are converted), trace.jsonl (ground truth, for the labels) and the
MCAP bag (observations and commands). An episode that cannot be converted (no bag, a camera missing from the bag,
too short) is skipped with its reason; the job fails only if no episode is left.

A dataset item with ``origin: huggingface`` is an import instead: the job mirrors the Hub dataset at the commit the
API resolved (``hub_import.py``) into the same ``datasets/<id>/dataset/`` layout. One with ``origin: mix`` mixes
finished datasets (``mix.py``). With ``MODEL_IMPORT=<name>`` instead of ``DATASET_ID`` the task mirrors a LeRobot
checkpoint from the Hub into ``models/hub/<name>/`` (``model_import.py``).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from robots_sim_contracts.dataset import (DATASET_ITEM, DATASET_PREFIX, dataset_s3_prefix, dataset_spec,
                                          features_summary, scoring_instance)
from robots_sim_contracts.packages import load_robot

from . import __version__
from .bag import read_streams
from .episode import EpisodeError, build_episode, episode_from_recording
from .lerobot_v3 import LeRobotV3Writer
from .sources import (LocalStore, S3Store, Store, episode_instance, fetch_robot_package, list_episodes, make_tar,
                      read_trace, run_prefix)

TERMINAL = {"succeeded", "failed", "cancelled"}


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str) -> None:
    print(f"[dataset {time.strftime('%H:%M:%S')}] {msg}", flush=True)


LABELS_DOC = {
    "next.reward": "ground-truth progress in [0, 1] at the frame: items in the container / items (manipulation), "
                   "waypoints reached / waypoints (navigation)",
    "next.success": "the episode's ground-truth success has been reached by this frame (all false in a failed episode)",
    "next.done": "last frame of the episode",
    "success": "meta/episodes: the episode's ground-truth verdict (the run's scorer); failure_reason says why not",
    "action": "joint arm: the joint target being played at the frame time; mobile base: /cmd_vel held until stale",
}


class DatasetGone(Exception):
    """The dataset was deleted while converting: stop, write nothing more."""


def run_robot(source: Store, robot: str, run_id: str, work: Path, fallback: Path | None) -> tuple[Any, str]:
    """The robot package a run used: the snapshot the runner uploads at the start of a run
    (``runs/<id>/package/``), else the current packages (``fallback`` or the source's ``packages/``)."""
    base = run_prefix(run_id) + "package/"
    data = {n: source.read_bytes(base + n) for n in ("robot.yaml", "contract.yaml")}
    if all(data.values()):
        d = work / f"snapshot-{abs(hash(run_id))}" / "robots" / robot
        d.mkdir(parents=True, exist_ok=True)
        for n, b in data.items():
            (d / n).write_bytes(b)
        return load_robot(robot, d.parent.parent), "run snapshot"
    root = fallback or fetch_robot_package(source, robot, work / "packages")
    return load_robot(robot, root), "current packages"


def convert(source: Store, robot: str, runs: list[str], out_dir: Path, *, only_success: bool = False,
            fps: int | None = None, vcodec: str = "libsvtav1", trim_idle: bool = True, packages: Path | None = None,
            progress: Callable[[dict], None] | None = None, writer_opts: dict | None = None,
            deadline: float | None = None) -> dict[str, Any]:
    """Convert every scored episode of ``runs`` into a LeRobot v3 dataset at ``out_dir``; returns a summary.

    The dataset's layout comes from the robot package the first run used; a later run whose package declares a
    different dataset layout (the package changed between runs) is skipped. An episode that cannot be converted,
    for whatever reason, is skipped with that reason; nothing of it reaches the dataset."""
    work = Path(tempfile.mkdtemp(prefix="robots-sim-dataset-"))
    try:
        spec = writer = None
        topics: list[str] = []
        episodes: list[dict[str, Any]] = []
        packages_used: dict[str, str] = {}
        for run_id in runs:
            run_rob, origin = run_robot(source, robot, run_id, work, packages)
            packages_used[run_id] = origin
            run_spec = dataset_spec(run_rob.doc)
            if spec is None:
                if run_spec is None:
                    raise ValueError(f"robot {robot!r} has no dataset section in robot.yaml ({origin} of run {run_id}): "
                                     "it does not export datasets")
                spec = run_spec
                fps = int(fps or spec["fps"])
                writer = LeRobotV3Writer(out_dir, spec, fps=fps, vcodec=vcodec, **(writer_opts or {}))
                topics = [spec["state"]["topic"], spec["action"]["topic"], *(c["topic"] for c in spec["cameras"])]
            run_mismatch = run_spec != spec
            run_instances = source.read_json(f"{run_prefix(run_id)}instances.json")
            refs = list_episodes(source, run_id)
            if not refs:
                log(f"run {run_id}: no episode artefacts")
            for ref in refs:
                if deadline is not None and time.time() > deadline:
                    raise TimeoutError("the conversion exceeded its time limit (JOB_TIMEOUT_S)")
                rec: dict[str, Any] = {"run": run_id, "episode": ref.episode_id}
                episodes.append(rec)
                try:
                    _convert_episode(source, ref, rec, run_instances, run_rob, spec, writer, topics, work,
                                     only_success=only_success, fps=fps, trim_idle=trim_idle, mismatch=run_mismatch)
                except (DatasetGone, TimeoutError):
                    raise
                except Exception as e:  # noqa: BLE001 - one bad episode (truncated bag, encoder error...) is skipped
                    rec.pop("index", None)
                    rec["skipped"] = f"conversion failed: {e!r}"[:400]
                if "skipped" in rec:
                    log(f"{run_id}/{ref.episode_id}: skipped: {rec['skipped']}")
                if progress:
                    progress({"episodesDone": sum(1 for e in episodes if "index" in e),
                              "episodesSkipped": sum(1 for e in episodes if "skipped" in e)})
        converted = [e for e in episodes if "index" in e]
        if not converted or writer is None:
            reasons = sorted({e["skipped"] for e in episodes if "skipped" in e})
            raise ValueError(f"no episode could be converted ({len(episodes)} found): {'; '.join(reasons)[:600]}")
        extra = {"converter": f"robots_sim_dataset {__version__}", "createdAt": now_iso(), "robot": robot,
                 "runs": runs, "packages": packages_used, "fps": fps, "onlySuccess": only_success,
                 "trimIdle": trim_idle, "labels": LABELS_DOC, "episodes": episodes}
        info = writer.finalize(extra)
        return {"episodes": len(converted), "frames": info["total_frames"], "tasks": info["total_tasks"],
                "successes": sum(1 for e in converted if e.get("success")), "skipped": [e for e in episodes if "skipped" in e],
                "fps": fps, "vcodec": info["features"][spec["cameras"][0]["key"]]["info"]["video.codec"],
                "robotType": spec["robot_type"], "packages": packages_used,
                **features_summary(info["features"]),
                "bytes": sum(p.stat().st_size for p in Path(out_dir).rglob("*") if p.is_file())}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _convert_episode(source: Store, ref, rec: dict, run_instances, rob, spec: dict, writer: LeRobotV3Writer,
                     topics: list[str], work: Path, *, only_success: bool, fps: int, trim_idle: bool,
                     mismatch: bool) -> None:
    verdict = source.read_json(ref.verdict) if ref.verdict else None
    if verdict is None:
        rec["skipped"] = "not scored (no verdict)"
        return
    rec["success"] = bool(verdict.get("success"))
    if only_success and not verdict.get("success"):
        rec["skipped"] = "failed episode (only successful episodes requested)"
        return
    if mismatch:
        rec["skipped"] = "this run's robot package declares another dataset layout than the first run's"
        return
    if not ref.mcap and not ref.recording:
        rec["skipped"] = "no MCAP bag"
        return
    inst = episode_instance(source, ref, run_instances)
    if inst is None:
        rec["skipped"] = "task instance not found"
        return
    events = read_trace(source, ref.trace, ref.episode_id)
    if not events:
        rec["skipped"] = "no ground-truth trace"
        return
    if not ref.mcap:                                # a MuJoCo engine episode: its own recording (design §5.13)
        from robots_sim_contracts.recording import load as load_recording

        path = work / "rec" / f"{ref.run_id.strip('.') or 'local'}-{ref.episode_id}.npz"
        try:
            source.download(ref.recording, path)
            ep = episode_from_recording(spec, load_recording(path), events, scoring_instance(inst, rob.doc), verdict,
                                        fps=fps)
        except EpisodeError as e:
            rec["skipped"] = str(e)
            return
        finally:
            path.unlink(missing_ok=True)
    else:
        bag = work / "bag" / f"{ref.run_id.strip('.') or 'local'}-{ref.episode_id}.mcap"
        try:
            source.download(ref.mcap, bag)
            streams = read_streams(bag, topics)
            ep = build_episode(spec, streams, events, scoring_instance(inst, rob.doc), verdict, fps=fps,
                               trim_idle=trim_idle)
        except EpisodeError as e:
            rec["skipped"] = str(e)
            return
        finally:
            bag.unlink(missing_ok=True)
    if len(ep) / fps > 2048:
        log(f"{ref.run_id}/{ref.episode_id}: {len(ep) / fps:.0f} s long; LeRobot's float32 timestamps lose "
            "sub-0.1 ms precision beyond ~2048 s")
    rec["index"] = writer.add_episode(ep, {"run_id": ref.run_id, "episode_id": ref.episode_id, "seed": inst.get("seed"),
                                           "controller": verdict.get("controller") or "", "model": verdict.get("model") or ""})
    rec["frames"] = len(ep)
    log(f"{ref.run_id}/{ref.episode_id}: {len(ep)} frames ({len(ep) / fps:.1f} s), "
        f"{'success' if ep.meta['success'] else 'failure'} -> episode {rec['index']}")


# ----------------------------------------------------------------------------- job mode (the API's datasets)


class DatasetItem:
    """The dataset's item in the runs table (the API created it; this job owns its status from here on)."""

    def __init__(self, table_name: str, dataset_id: str) -> None:
        import boto3

        self.table = boto3.resource("dynamodb").Table(table_name)
        self.key = {"runId": DATASET_PREFIX + dataset_id, "itemId": DATASET_ITEM}

    def get(self) -> dict:
        item = self.table.get_item(Key=self.key).get("Item")
        if not item:
            raise KeyError(f"dataset item {self.key} not found")
        return item

    def update(self, **attrs: Any) -> None:
        from decimal import Decimal

        def ddb(v: Any) -> Any:
            if isinstance(v, float):
                return Decimal(str(round(v, 6)))
            if isinstance(v, dict):
                return {k: ddb(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [ddb(x) for x in v]
            return v

        attrs["updatedAt"] = now_iso()
        names = {f"#k{i}": k for i, k in enumerate(attrs)}
        values = {f":v{i}": ddb(v) for i, v in enumerate(attrs.values())}
        names["#del"], values[":no"] = "deleting", False
        try:   # never recreate or update a dataset that has been deleted (or is being deleted) meanwhile
            self.table.update_item(
                Key=self.key, UpdateExpression="SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(attrs))),
                ConditionExpression="attribute_exists(runId) AND (attribute_not_exists(#del) OR #del = :no)",
                ExpressionAttributeNames=names, ExpressionAttributeValues=values)
        except self.table.meta.client.exceptions.ConditionalCheckFailedException as e:
            raise DatasetGone(f"dataset {self.key['runId']} was deleted") from e


def run_job(dataset_id: str, bucket: str, table: str) -> int:
    item = DatasetItem(table, dataset_id)
    try:
        cfg = item.get()
        item.update(status="running", startedAt=now_iso())
    except (KeyError, DatasetGone) as e:
        log(f"dataset {dataset_id}: {e!r}; nothing to do")
        return 0
    if cfg.get("origin") == "huggingface":
        return run_import_job(dataset_id, bucket, item, cfg)
    if cfg.get("origin") == "mix":
        return run_mix_job(dataset_id, bucket, item, cfg)
    source = S3Store(bucket)
    prefix = dataset_s3_prefix(dataset_id)
    deadline = time.time() + float(os.environ.get("JOB_TIMEOUT_S", str(6 * 3600)))
    name = str(cfg.get("name") or dataset_id)
    out = Path(tempfile.mkdtemp(prefix="dataset-out-")) / name
    try:
        summary = convert(source, str(cfg["robot"]), [str(r) for r in cfg["runs"]], out,
                          only_success=bool(cfg.get("onlySuccess")), fps=int(cfg["fps"]) if cfg.get("fps") else None,
                          vcodec=str(cfg.get("vcodec") or "libsvtav1"), trim_idle=bool(cfg.get("trimIdle", True)),
                          progress=lambda p: item.update(**p), deadline=deadline)
        item.update(phase="uploading")             # raises DatasetGone if it was deleted meanwhile: upload nothing
        if len(summary["skipped"]) > 100:            # keep the item well under DynamoDB's 400 KB
            summary["skippedTruncated"] = len(summary["skipped"])
            summary["skipped"] = summary["skipped"][:100]
        n = source.upload_dir(out, prefix + "dataset")
        tar = make_tar(out, out.parent / f"{name}.tar", name)
        source.upload_file(tar, prefix + tar.name, "application/x-tar")
        item.update(status="succeeded", finishedAt=now_iso(), summary=summary, files=n,
                    datasetPrefix=prefix + "dataset/", archiveKey=prefix + tar.name, failureReason=None)
        log(f"dataset {dataset_id}: {summary['episodes']} episodes, {summary['frames']} frames -> s3://{bucket}/{prefix}")
        return 0
    except DatasetGone as e:
        log(f"{e}: stopping")
        return 0
    except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
        log("FAILED " + repr(e) + "\n" + traceback.format_exc())
        try:
            item.update(status="failed", finishedAt=now_iso(), failureReason=str(e)[:2000])
        except DatasetGone:
            pass
        return 1
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def run_import_job(dataset_id: str, bucket: str, item: "DatasetItem", cfg: dict) -> int:
    """An imported dataset: mirror ``cfg.source`` (Hugging Face Hub, pinned to the commit the API resolved) into
    ``datasets/<id>/dataset/``. No archive: the dataset is one download away on the Hub already."""
    from .hub_import import import_dataset

    src = cfg.get("source") or {}
    prefix = dataset_s3_prefix(dataset_id)
    deadline = time.time() + float(os.environ.get("JOB_TIMEOUT_S", str(6 * 3600)))
    out = Path(tempfile.mkdtemp(prefix="dataset-import-")) / "dataset"
    try:
        # the commit the API resolved, so the mirror is what the user was shown even if the branch moved since
        summary = import_dataset(str(src["hub"]), str(src.get("commit") or src.get("revision") or "main"), out,
                                 progress=lambda p: item.update(**p), deadline=deadline)
        item.update(phase="uploading")             # raises DatasetGone if it was deleted meanwhile: upload nothing
        n = source_upload(bucket, out, prefix + "dataset")
        item.update(status="succeeded", finishedAt=now_iso(), summary=summary, files=n, phase=None,
                    datasetPrefix=prefix + "dataset/", tasks=summary.get("taskNames") or [], fps=summary["fps"],
                    failureReason=None)
        log(f"dataset {dataset_id}: imported {src.get('hub')}@{summary['commit'][:10]}: {summary['episodes']} "
            f"episodes, {summary['frames']} frames -> s3://{bucket}/{prefix}")
        return 0
    except DatasetGone as e:
        log(f"{e}: stopping")
        return 0
    except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
        log("FAILED " + repr(e) + "\n" + traceback.format_exc())
        try:
            item.update(status="failed", finishedAt=now_iso(), failureReason=str(e)[:2000])
        except DatasetGone:
            pass
        return 1
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def run_mix_job(dataset_id: str, bucket: str, item: "DatasetItem", cfg: dict) -> int:
    """A mixture: download each source dataset (the API checked they exist and fit together), mix them
    (robots_sim_dataset.mix) into ``datasets/<id>/dataset/``."""
    import boto3

    from robots_sim_contracts.fetch import sync_prefix

    from .mix import mix_datasets

    prefix = dataset_s3_prefix(dataset_id)
    work = Path(tempfile.mkdtemp(prefix="dataset-mix-"))
    try:
        s3, sources = boto3.client("s3"), []
        for i, src in enumerate(cfg["sources"]):
            root = work / f"src-{i}"
            item.update(phase=f"downloading {src.get('name') or src['datasetId']}")
            n = sync_prefix(s3, bucket, str(src["datasetPrefix"]), root)
            log(f"dataset {dataset_id}: source {src['datasetId']}: {n} files")
            sources.append({"root": root, "name": str(src.get("name") or src["datasetId"]), "episodes": src.get("episodes")})
        item.update(phase="mixing")
        summary = mix_datasets(sources, work / "dataset", provenance={
            "converter": f"robots_sim_dataset {__version__}", "createdAt": now_iso(), "origin": "mix",
            "sources": [{k: s.get(k) for k in ("datasetId", "name", "episodes")} for s in cfg["sources"]]})
        item.update(phase="uploading")             # raises DatasetGone if it was deleted meanwhile: upload nothing
        n = source_upload(bucket, work / "dataset", prefix + "dataset")
        item.update(status="succeeded", finishedAt=now_iso(), summary=summary, files=n, phase=None,
                    datasetPrefix=prefix + "dataset/", fps=summary["fps"], failureReason=None)
        log(f"dataset {dataset_id}: mixed {len(sources)} datasets: {summary['episodes']} episodes, "
            f"{summary['frames']} frames -> s3://{bucket}/{prefix}")
        return 0
    except DatasetGone as e:
        log(f"{e}: stopping")
        return 0
    except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
        log("FAILED " + repr(e) + "\n" + traceback.format_exc())
        try:
            item.update(status="failed", finishedAt=now_iso(), failureReason=str(e)[:2000])
        except DatasetGone:
            pass
        return 1
    finally:
        shutil.rmtree(work, ignore_errors=True)


def source_upload(bucket: str, local: Path, prefix: str) -> int:
    return S3Store(bucket).upload_dir(local, prefix)


def main(argv: list[str] | None = None) -> int:
    if (argv if argv is not None else sys.argv[1:])[:1] == ["repair"]:          # python -m ...job repair <datasetId>...
        from .repair import main as repair

        return repair((argv if argv is not None else sys.argv[1:])[1:])
    if argv is None and len(sys.argv) == 1 and os.environ.get("MODEL_IMPORT"):
        from .model_import import main as model_import

        return model_import()
    if argv is None and len(sys.argv) == 1 and os.environ.get("DATASET_ID"):
        return run_job(os.environ["DATASET_ID"], os.environ["DATA_BUCKET"], os.environ["RUNS_TABLE"])
    ap = argparse.ArgumentParser(prog="python -m robots_sim_dataset.job", description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", required=True, help="s3://bucket[/prefix] or a local directory with runs/ (+ packages/)")
    ap.add_argument("--robot", required=True, help="robot package name (its robot.yaml has the dataset section)")
    ap.add_argument("--run", action="append", required=True, help="run id (repeatable); '.' = episodes directly in --source")
    ap.add_argument("--out", required=True, help="output directory (must be empty or absent), or s3://bucket/prefix")
    ap.add_argument("--packages", help="local packages directory (default: packages/ of the source)")
    ap.add_argument("--only-success", action="store_true", help="convert ground-truth successes only")
    ap.add_argument("--fps", type=int, help="dataset frame rate (default: robot.yaml dataset.fps)")
    ap.add_argument("--vcodec", default="libsvtav1", choices=["libsvtav1", "h264"])
    ap.add_argument("--keep-idle", action="store_true", help="keep the frames before the first command")
    a = ap.parse_args(argv)
    source = Store.open(a.source)
    to_s3 = a.out.startswith("s3://")
    out = Path(tempfile.mkdtemp(prefix="dataset-out-")) / "dataset" if to_s3 else Path(a.out)
    summary = convert(source, a.robot, a.run, out, only_success=a.only_success, fps=a.fps, vcodec=a.vcodec,
                      trim_idle=not a.keep_idle, packages=Path(a.packages) if a.packages else None)
    if to_s3:
        dest = Store.open(a.out)
        assert isinstance(dest, S3Store)
        dest.upload_dir(out, "")
        shutil.rmtree(out.parent, ignore_errors=True)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["convert", "run_job", "main", "DatasetGone", "LocalStore", "S3Store"]
