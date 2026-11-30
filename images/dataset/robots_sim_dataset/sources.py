"""Where run artefacts are read from and datasets written to: the data bucket (``s3://bucket[/prefix]``) or a local
directory with the same layout (``runs/<runId>/ep-NNN/{bag_0.mcap, trace.jsonl, verdict.json}``, ``packages/``).

A local source may also be a dev-box artefacts directory (``/artifacts/ep-NNN/...``, docker compose): use run id
``.`` for it.
"""
from __future__ import annotations

import json
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EP_RE = re.compile(r"^ep-\d{3,}$")


class Store:
    def read_bytes(self, key: str) -> bytes | None:
        raise NotImplementedError

    def list(self, prefix: str) -> list[str]:
        raise NotImplementedError

    def download(self, key: str, dest: Path) -> Path:
        raise NotImplementedError

    def read_json(self, key: str) -> Any | None:
        b = self.read_bytes(key)
        return None if b is None else json.loads(b)

    @staticmethod
    def open(uri: str) -> "Store":
        if uri.startswith("s3://"):
            bucket, _, prefix = uri[5:].partition("/")
            return S3Store(bucket, prefix)
        return LocalStore(Path(uri))


class LocalStore(Store):
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def read_bytes(self, key: str) -> bytes | None:
        p = self.root / key
        return p.read_bytes() if p.is_file() else None

    def list(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.is_dir():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file())

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / key, dest)
        return dest


class S3Store(Store):
    def __init__(self, bucket: str, prefix: str = "", client: Any = None) -> None:
        self.bucket, self.prefix = bucket, prefix.strip("/")
        self._s3 = client

    @property
    def s3(self) -> Any:
        if self._s3 is None:
            import boto3

            self._s3 = boto3.client("s3")
        return self._s3

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def read_bytes(self, key: str) -> bytes | None:
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=self._key(key))["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def list(self, prefix: str) -> list[str]:
        out, cut = [], len(self.prefix) + 1 if self.prefix else 0
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self._key(prefix)):
            out += [o["Key"][cut:] for o in page.get("Contents", [])]
        return sorted(out)

    def download(self, key: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, self._key(key), str(dest))
        return dest

    def upload_dir(self, local: Path, prefix: str) -> int:
        n = 0
        ctype = {".json": "application/json", ".parquet": "application/vnd.apache.parquet", ".mp4": "video/mp4",
                 ".tar": "application/x-tar", ".md": "text/markdown"}
        for p in sorted(Path(local).rglob("*")):
            if p.is_file():
                extra = {"ContentType": ctype[p.suffix]} if p.suffix in ctype else {}
                rel = p.relative_to(local).as_posix()
                key = f"{prefix.strip('/')}/{rel}" if prefix.strip("/") else rel
                self.s3.upload_file(str(p), self.bucket, self._key(key), ExtraArgs=extra)
                n += 1
        return n

    def upload_file(self, local: Path, key: str, content_type: str) -> None:
        self.s3.upload_file(str(local), self.bucket, self._key(key), ExtraArgs={"ContentType": content_type})


@dataclass
class EpisodeRef:
    run_id: str
    episode_id: str
    prefix: str                  # key prefix of the episode's artefacts
    mcap: str | None
    trace: str | None
    verdict: str | None
    instance: str | None         # the control supervisor's instance.json (dev box) if present
    recording: str | None = None  # a MuJoCo engine episode's recording (mujoco_episode.npz) instead of a bag


def run_prefix(run_id: str) -> str:
    return "" if run_id in (".", "") else f"runs/{run_id}/"


def list_episodes(store: Store, run_id: str) -> list[EpisodeRef]:
    base = run_prefix(run_id)
    by_ep: dict[str, list[str]] = {}
    for key in store.list(base):
        rest = key[len(base):].split("/")
        if len(rest) >= 2 and EP_RE.match(rest[0]):
            by_ep.setdefault(rest[0], []).append(key)
    out = []
    for ep, keys in sorted(by_ep.items()):
        pick = lambda name: next((k for k in keys if k.endswith("/" + name)), None)  # noqa: E731
        out.append(EpisodeRef(run_id=run_id, episode_id=ep, prefix=f"{base}{ep}/",
                              mcap=next((k for k in keys if k.endswith(".mcap")), None), trace=pick("trace.jsonl"),
                              verdict=pick("verdict.json"), instance=pick("instance.json"),
                              recording=pick("mujoco_episode.npz")))
    return out


def episode_instance(store: Store, ref: EpisodeRef, run_instances: list[dict] | None) -> dict | None:
    if ref.instance:
        inst = store.read_json(ref.instance)
        if inst:
            return inst
    index = int(ref.episode_id.split("-")[1]) - 1
    return next((i for i in run_instances or [] if int(i.get("index", -1)) == index), None)


def read_trace(store: Store, key: str | None, episode_id: str) -> list[dict]:
    b = store.read_bytes(key) if key else None
    if not b:
        return []
    events = [json.loads(line) for line in b.decode().splitlines() if line.strip()]
    return [e for e in events if e.get("episode") in (None, episode_id)]


def fetch_robot_package(store: Store, robot: str, dest_root: Path) -> Path:
    """robots/<robot>/{robot.yaml, contract.yaml} of the published packages, into ``dest_root/robots/<robot>/``."""
    for name in ("robot.yaml", "contract.yaml"):
        data = store.read_bytes(f"packages/robots/{robot}/{name}")
        if data is None:
            raise FileNotFoundError(f"robot package {robot!r}: packages/robots/{robot}/{name} not found in the source")
        p = dest_root / "robots" / robot / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return dest_root


def make_tar(src: Path, out: Path, arcname: str) -> Path:
    with tarfile.open(out, "w") as t:
        t.add(src, arcname=arcname)
    return out
