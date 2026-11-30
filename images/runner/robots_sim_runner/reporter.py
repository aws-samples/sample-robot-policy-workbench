"""Run/episode status in DynamoDB (table: runId + itemId; "#run" = header) and artefacts in S3.

The API wrote the header and the episode rows; from here on this container owns every update. Without
``RUNS_TABLE`` / ``DATA_BUCKET`` (local docker-compose runs) the reporter only logs and keeps files on disk.
"""
from __future__ import annotations

import json
import math
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

HEADER = "#run"
CHAT = "chat#"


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


class Reporter:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.table_name, self.bucket = os.environ.get("RUNS_TABLE"), os.environ.get("DATA_BUCKET")
        self._table = self._s3 = None
        if self.table_name:
            import boto3

            self._table = boto3.resource("dynamodb").Table(self.table_name)
        if self.bucket:
            import boto3

            self._s3 = boto3.client("s3")

    def update(self, item_id: str, **attrs: Any) -> None:
        attrs["updatedAt"] = now_iso()
        print(f"[report] {item_id} {json.dumps(attrs, default=str)[:400]}", flush=True)
        if self._table is None:
            return
        names = {f"#k{i}": k for i, k in enumerate(attrs)}
        values = {f":v{i}": to_ddb(v) for i, v in enumerate(attrs.values())}
        self._table.update_item(Key={"runId": self.run_id, "itemId": item_id},
                                UpdateExpression="SET " + ", ".join(f"#k{i} = :v{i}" for i in range(len(attrs))),
                                ExpressionAttributeNames=names, ExpressionAttributeValues=values)

    def header(self, **attrs: Any) -> None:
        self.update(HEADER, **attrs)

    def append(self, item_id: str, attr: str, values: list[Any]) -> None:
        """Append to a list attribute (created if missing): e.g. the run's task ARNs, which the API also writes."""
        print(f"[report] {item_id} {attr} += {values}", flush=True)
        if self._table is None:
            return
        self._table.update_item(Key={"runId": self.run_id, "itemId": item_id},
                                UpdateExpression="SET #a = list_append(if_not_exists(#a, :empty), :v)",
                                ExpressionAttributeNames={"#a": attr},
                                ExpressionAttributeValues={":empty": [], ":v": to_ddb(list(values))})

    def header_status(self) -> str | None:
        """The run's status as stored now (the API may have cancelled it meanwhile)."""
        if self._table is None:
            return None
        item = self._table.get_item(Key={"runId": self.run_id, "itemId": HEADER},
                                    ProjectionExpression="#s", ExpressionAttributeNames={"#s": "status"}).get("Item")
        return (item or {}).get("status")

    def episodes(self) -> dict[str, dict]:
        if self._table is None:
            return {}
        from boto3.dynamodb.conditions import Key

        items = self._table.query(KeyConditionExpression=Key("runId").eq(self.run_id))["Items"]
        return {i["itemId"]: i for i in items if i["itemId"] != HEADER and not i["itemId"].startswith(CHAT)}

    # ---- chat (operator <-> agent); items "chat#<epoch ms>#<suffix>" ----
    def pending_messages(self) -> list[dict]:
        if self._table is None:
            return []
        from boto3.dynamodb.conditions import Attr, Key

        r = self._table.query(KeyConditionExpression=Key("runId").eq(self.run_id) & Key("itemId").begins_with(CHAT),
                              FilterExpression=Attr("role").eq("user") & Attr("status").eq("pending"))
        return sorted(r["Items"], key=lambda i: i["itemId"])

    def add_chat(self, role: str, seq: int, **fields: Any) -> None:
        item = {"runId": self.run_id, "itemId": f"{CHAT}{int(time.time() * 1000):013d}#a{seq:05d}", "role": role,
                "createdAt": now_iso(), **fields}
        print(f"[chat] {role} {json.dumps(fields, default=str)[:300]}", flush=True)
        if self._table is not None:
            self._table.put_item(Item=to_ddb(item))

    def get_json(self, key: str) -> Any | None:
        if self._s3 is None:
            return None
        try:
            return json.loads(self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read())
        except self._s3.exceptions.NoSuchKey:
            return None

    def upload(self, local: Path, key: str, content_type: str | None = None) -> str | None:
        if self._s3 is None or not Path(local).exists():
            return None
        extra = {"ContentType": content_type} if content_type else {}
        self._s3.upload_file(str(local), self.bucket, key, ExtraArgs=extra)
        return key

    def put_bytes(self, data: bytes, key: str, content_type: str) -> str | None:
        if self._s3 is None:
            return None
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return key
