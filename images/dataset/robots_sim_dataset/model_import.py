"""Mirror a LeRobot checkpoint from the Hugging Face Hub into ``models/hub/<name>/`` (``POST /v1/models``).

The API wrote the import's item (``model#<name>``): its ``model.yaml`` document and every file with the Hub's
SHA-256 (LFS files) or git blob id (small files), at the commit it resolved. Each file is downloaded to local disk,
checked, and uploaded to ``fetched/<file>``; ``model.yaml`` goes last, so a package with a ``model.yaml`` is complete.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from robots_sim_contracts.hub_model import MODEL_ITEM, MODEL_KEY_PREFIX, verify


def log(msg: str) -> None:
    print(f"[model-import {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ModelItem:
    def __init__(self, table: str, name: str, resource: Any = None) -> None:
        import boto3

        self.table = (resource or boto3.resource("dynamodb")).Table(table)
        self.key = {"runId": MODEL_KEY_PREFIX + name, "itemId": MODEL_ITEM}

    def get(self) -> dict[str, Any]:
        item = self.table.get_item(Key=self.key, ConsistentRead=True).get("Item")
        if item is None:
            raise KeyError("no such model import")
        return item

    def update(self, **attrs: Any) -> None:
        attrs["updatedAt"] = now_iso()
        names = {f"#k{i}": k for i, k in enumerate(attrs)}
        values = {f":v{i}": v for i, v in enumerate(attrs.values())}
        self.table.update_item(Key=self.key, UpdateExpression="SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(attrs))),
                               ConditionExpression="attribute_exists(runId)", ExpressionAttributeNames=names,
                               ExpressionAttributeValues=values)


def plain(v: Any) -> Any:
    """DynamoDB's numbers (Decimal) as int or float, so the document dumps as YAML."""
    from decimal import Decimal

    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() else float(v)
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v


def download(url: str, path: Path) -> tuple[str, str | None, int]:
    """(sha256, git blob id for a file under 64 MiB, bytes)."""
    h, n, blob = hashlib.sha256(), 0, None
    req = urllib.request.Request(url, headers={"User-Agent": "robots-sim-model-import"})
    with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:  # noqa: S310 - https://huggingface.co
        for block in iter(lambda: r.read(8 << 20), b""):
            f.write(block)
            h.update(block)
            n += len(block)
    if n < 64 << 20:
        from robots_sim_contracts.hub_model import git_blob_id

        blob = git_blob_id(path.read_bytes())
    return h.hexdigest(), blob, n


def mirror(s3: Any, bucket: str, prefix: str, doc: dict[str, Any], files: list[dict[str, Any]], work: Path,
           fetch=download) -> int:
    total = 0
    for f in files:
        local = work / f["name"]
        sha, blob, n = fetch(f["url"], local)
        verify(f, sha, blob)
        s3.upload_file(str(local), bucket, f"{prefix}/fetched/{f['name']}",
                       ExtraArgs={"Metadata": {"sha256": sha, "source": f["url"][:1000]},
                                  "ContentType": "application/json" if f["name"].endswith(".json") else "application/octet-stream"})
        local.unlink()
        total += n
        log(f"{f['name']}: {n / 1e6:.1f} MB verified")
    s3.put_object(Bucket=bucket, Key=f"{prefix}/model.yaml", ContentType="text/yaml",
                  Body=yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=110).encode())
    return total


def run_model_import(name: str, bucket: str, table: str) -> int:
    import boto3

    item = ModelItem(table, name)
    try:
        cfg = plain(item.get())
        item.update(status="running", startedAt=now_iso())
    except Exception as e:  # noqa: BLE001 - deleted meanwhile
        log(f"model {name}: {e!r}; nothing to do")
        return 0
    prefix = str(cfg["packagePrefix"]).rstrip("/")
    try:
        with tempfile.TemporaryDirectory(prefix="model-import-") as d:
            n = mirror(boto3.client("s3"), bucket, prefix, cfg["model"], list(cfg["files"]), Path(d))
        item.update(status="succeeded", finishedAt=now_iso(), bytes=n, failureReason=None)
        log(f"model {name}: {len(cfg['files'])} files, {n / 1e9:.2f} GB -> s3://{bucket}/{prefix}/")
        return 0
    except Exception as e:  # noqa: BLE001 - every failure ends as a reported, terminal state
        log("FAILED " + repr(e) + "\n" + traceback.format_exc())
        try:
            item.update(status="failed", finishedAt=now_iso(), failureReason=str(e)[:2000])
        except Exception:  # noqa: BLE001
            pass
        return 1


def main() -> int:
    return run_model_import(os.environ["MODEL_IMPORT"], os.environ["DATA_BUCKET"], os.environ["RUNS_TABLE"])
