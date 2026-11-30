"""The MuJoCo engine of a run (``ENGINE=mujoco``): the run's episodes in strands-robots' MuJoCo world, on Fargate.

One task per run, no GPU: the run's packages (robot, scene, task, model) and component are fetched, each episode of
``runs/<id>/instances.json`` runs through ``robots_sim_contracts.mujoco_world`` (the policy through ``Robot.run``; the
task's success test on the simulation's own state), and the run's items are updated as the simulation task's runner
updates them (status, phase, verdicts), so suites, comparisons and experiments read MuJoCo runs like Isaac ones.

The policy is a component of kind policy (a privileged one gets the world's true object poses: a scripted expert), a
model a recipe component trained, or a catalog model of a LeRobot control stack (SmolVLA, ACT, Diffusion Policy): its
checkpoint runs on the CPU (the mujoco image's /opt/vla), on camera frames MuJoCo renders with OSMesa. The simulation
waits for every inference (it steps once per control step), so a slow CPU changes the wall time, not the verdict.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import traceback
from decimal import Decimal
from pathlib import Path
from typing import Any

HEADER = "#run"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def to_ddb(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, float):
        return Decimal(str(round(v, 6))) if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: to_ddb(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [to_ddb(x) for x in v]
    return v


class Items:
    def __init__(self, run_id: str, table=None) -> None:
        self.run_id = run_id
        if table is None:
            import boto3

            table = boto3.resource("dynamodb").Table(os.environ["RUNS_TABLE"])
        self.table = table

    def update(self, item_id: str, **attrs: Any) -> None:
        attrs["updatedAt"] = now_iso()
        print(f"[engine] {item_id} {json.dumps(attrs, default=str)[:300]}", flush=True)
        names = {f"#k{i}": k for i, k in enumerate(attrs)}
        values = {f":v{i}": to_ddb(v) for i, v in enumerate(attrs.values())}
        self.table.update_item(Key={"runId": self.run_id, "itemId": item_id},
                               UpdateExpression="SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(attrs))),
                               ExpressionAttributeNames=names, ExpressionAttributeValues=values)

    def status(self) -> str | None:
        item = self.table.get_item(Key={"runId": self.run_id, "itemId": HEADER}).get("Item") or {}
        return item.get("status")


def component_factory(robot_doc: dict):
    """``(instruction, world=None) -> Policy`` from the run's component (and a trained model's files, ``MODEL``); a
    privileged component's factory gets the world."""
    from . import component_source as cs

    root = cs.fetch(os.environ["COMPONENT_BUNDLE"], Path(tempfile.mkdtemp(prefix="component-")))
    cs.install_requirements(root)
    for p in (root / ".deps", root):
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    factory = cs.load_factory(root, os.environ["COMPONENT_ENTRY"])
    params = json.loads(os.environ.get("COMPONENT_PARAMS") or "{}")
    if os.environ.get("MODEL"):
        params["model_dir"] = str(Path(os.environ.get("PACKAGES_DIR", "/packages")) / "models" / os.environ["MODEL"])
    privileged = os.environ.get("COMPONENT_PRIVILEGED") == "1"
    info = {"name": robot_doc["name"], "joints": list(robot_doc["base"]["joints"]),
            "cameras": [c["name"] for c in (robot_doc.get("sensors") or {}).get("cameras") or []], "doc": robot_doc}

    def make(instruction, world=None):
        kw = {"world": world} if privileged else {}
        return factory(robot=info, params=params, instruction=instruction, **kw)
    return make


def model_factory(robot_doc: dict, packages: Path):
    """``(instruction) -> Policy`` for a catalog model (``MODEL``): the LeRobot checkpoint, loaded once for the run, as
    a chunk policy in the robot's motor units (the Isaac policy runner's ``ChunkPolicy``)."""
    from robots_sim_contracts.packages import load_model

    from .lerobot_model import LeRobotPolicy
    from .policies import ChunkPolicy
    from .units import MotorUnits

    model = load_model(os.environ["MODEL"], packages)
    backend = LeRobotPolicy(model)
    infer, stats = backend.infer, {"n": 0, "s": 0.0}

    def timed(frames, task):                         # progress in the log: a CPU inference takes seconds
        t0 = time.time()
        out = infer(frames, task)
        stats["n"] += 1
        stats["s"] += time.time() - t0
        if stats["n"] % 10 == 0:
            print(f"[engine] {stats['n']} inferences, {stats['s'] / stats['n']:.2f} s each", flush=True)
        return out
    backend.infer = timed
    units = MotorUnits(list(robot_doc["base"]["joints"]), robot_doc["base"].get("motor_units") or {})
    delay = float(os.environ.get("POLICY_DELAY_S") or 0)

    def make(instruction):
        return ChunkPolicy(backend, units, len(robot_doc["base"]["joints"]), delay)
    make.prompt = backend.prompt
    return make


def seed_inference(inst: dict) -> None:
    """The policy runner's seeding: a stochastic policy samples the same actions on a repeated episode."""
    import random

    import numpy as np

    seed = (int(inst.get("seed") or 0) * 1000 + int(inst.get("index") or 0)) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def upload_episode(s3, bucket: str, run_id: str, eid: str, rec, trace: list[dict], verdict: dict, video=None) -> dict[str, str]:
    """An episode's artefacts. Every episode: ``runs/<id>/<episode>/{trace.jsonl, verdict.json, camera.mp4}`` (the
    rollout video when ``video`` has frames); a recorded one (``rec``) also the dataset converter's
    ``mujoco_episode.npz``, where an Isaac episode has its bag. Returns the keys by the names the web app shows."""
    from robots_sim_contracts.recording import FILE

    prefix = f"runs/{run_id}/{eid}/"
    keys: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="mujoco-rec-") as tmp:
        if rec is not None:
            path = rec.save(Path(tmp) / FILE)
            s3.upload_file(str(path), bucket, prefix + FILE)
            print(f"[engine] {eid}: recorded {len(rec)} frames -> s3://{bucket}/{prefix}{FILE}", flush=True)
        mp4 = video.save(Path(tmp) / "camera.mp4") if video is not None else None
        if mp4 is not None:
            s3.upload_file(str(mp4), bucket, prefix + "camera.mp4", ExtraArgs={"ContentType": "video/mp4"})
            keys["video"] = prefix + "camera.mp4"
    s3.put_object(Bucket=bucket, Key=prefix + "trace.jsonl", ContentType="application/x-ndjson",
                  Body="".join(json.dumps({**e, "episode": eid}) + "\n" for e in trace).encode())
    s3.put_object(Bucket=bucket, Key=prefix + "verdict.json", ContentType="application/json",
                  Body=json.dumps(verdict, default=str).encode())
    keys.update(trace=prefix + "trace.jsonl", verdict=prefix + "verdict.json")
    return keys


def env_float(name: str) -> float | None:
    v = os.environ.get(name)
    return float(v) if v not in (None, "") else None


def main() -> int:
    import boto3

    from robots_sim_contracts.fetch import fetch_run_packages
    from robots_sim_contracts.mujoco_world import goal_of, run_episode, supports
    from robots_sim_contracts.packages import load_robot, load_scene, load_task

    run_id, bucket = os.environ["RUN_ID"], os.environ["DATA_BUCKET"]
    items = Items(run_id)
    packages = Path(os.environ.get("PACKAGES_DIR", tempfile.mkdtemp(prefix="packages-")))
    os.environ["PACKAGES_DIR"] = str(packages)
    try:
        items.update(HEADER, status="running", phase="provisioning", startedAt=now_iso(), engine="mujoco")
        s3 = boto3.client("s3")
        fetch_run_packages(s3, bucket, packages, dict(os.environ), ["robots", "scenes", "tasks", "models"])
        robot, task = load_robot(os.environ["ROBOT"], packages), load_task(os.environ["TASK"], packages)
        scene = load_scene(os.environ["SCENE"], packages) if goal_of(task.doc) == "place" else None
        why = supports(robot.doc, task.doc, scene.doc if scene else None)
        if why:
            raise RuntimeError(why)
        instances = json.loads(s3.get_object(Bucket=bucket, Key=f"runs/{run_id}/instances.json")["Body"].read())
        make = component_factory(robot.doc) if os.environ.get("COMPONENT_BUNDLE") else model_factory(robot.doc, packages)
        record = os.environ.get("RECORD_DATASET") == "1"
        watch = os.environ.get("RECORD_VIDEO", "1") != "0" and scene is not None       # a rollout video of every episode
        scale = env_float("EPISODE_TIMEOUT_SCALE") or 1.0
        stall_s, visual = env_float("STALL_STOP_S"), env_float("VISUAL_RANDOMISATION") or 0.0
        prompt = getattr(make, "prompt", "task")
        items.update(HEADER, phase="episodes", episodesStartedAt=now_iso())
        for inst in instances:
            if items.status() == "cancelled":
                break
            eid = f"ep-{inst['index'] + 1:03d}"
            items.update(eid, status="running", startedAt=now_iso(), phase="episode")
            items.update(HEADER, currentEpisode=eid)
            try:
                seed_inference(inst)
                if prompt != "task":                      # a model trained on a fixed prompt gets that prompt
                    inst = {**inst, "instruction": str(prompt)}
                if scale != 1.0:                          # shorter episodes for a search (the scorer uses this timeout)
                    inst = {**inst, "timeout_s": float(inst["timeout_s"]) * scale}
                rec, video, trace = None, None, []
                from .mujoco_record import Recorder, Tee, VideoTap

                if record and scene is not None:
                    spec = robot.doc.get("dataset") or {}
                    rec = Recorder(float(spec.get("fps") or 30), list(spec.get("cameras") or []))
                if watch:
                    video = VideoTap()
                v = run_episode(inst, robot.doc, task.doc, make, scene_doc=scene.doc if scene else None,
                                scene_dir=scene.dir if scene else None, packages=packages,
                                on_step=Tee(rec, video) if (rec is not None or video is not None) else None,
                                trace=trace, stall_s=stall_s, visual_level=visual)
                keys = upload_episode(s3, bucket, run_id, eid, rec, trace, v, video) if (rec is not None or video is not None) else {}
                items.update(eid, status="succeeded" if v["success"] else "failed", verdict=v, finishedAt=now_iso(),
                             phase="done", failureReason=v["failureReason"], **({"artifacts": keys} if keys else {}))
            except Exception as e:  # noqa: BLE001 - the candidate's error ends its episode, not the run
                traceback.print_exc()
                items.update(eid, status="failed", finishedAt=now_iso(), phase="done",
                             failureReason=f"controller exception: {e!r}"[:500])
        final = "cancelled" if items.status() == "cancelled" else "succeeded"
        items.update(HEADER, status=final, phase="done" if final == "succeeded" else "cancelled", finishedAt=now_iso(),
                     currentEpisode=None)
        return 0
    except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
        traceback.print_exc()
        items.update(HEADER, status="failed", phase="error", finishedAt=now_iso(),
                     failureReason=f"MuJoCo engine: {e!r}"[:1000])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
