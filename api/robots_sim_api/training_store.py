"""The training table and the SageMaker backend of model training (trainings.py): records, the backend interface, its
stub and its live implementation.
"""
from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from typing import Any

from robots_sim_contracts.dataset import DATASET_ITEM, DATASET_PREFIX
from robots_sim_contracts.training import TRAINING_ITEM, TRAINING_PREFIX

from . import fleet
from .runs import RunStore
from .serialization import to_json_safe


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class TrainingNotFound(Exception):
    pass


class TrainingBackend(ABC):
    """What the state machine needs from AWS. ``config`` = the training stack's SSM document (or {} when absent)."""

    mode = "stub"

    @abstractmethod
    def config(self) -> dict[str, Any]: ...

    @abstractmethod
    def image_uri(self) -> str | None: ...

    def rl_image_uri(self) -> str | None:
        """The Isaac Lab RL image (``robots-sim/rl``), digest-pinned; None until built."""
        return None

    def simvla_image_uri(self) -> str | None:
        """The SimVLA image (``robots-sim/simvla``, design §5.10), digest-pinned; None until built."""
        return None

    @abstractmethod
    def create_job(self, spec: dict[str, Any]) -> None:
        """Submit a training job; raise JobExists if one of that name exists already."""

    @abstractmethod
    def describe(self, name: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def stop(self, name: str) -> None: ...

    @abstractmethod
    def read_json(self, key: str) -> Any | None: ...

    @abstractmethod
    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None: ...

    # -- observability (training_monitor.py); empty unless a live backend can answer --------------------------------
    def log_events(self, job: str, pattern: str | None = None, max_events: int = 5000) -> list[tuple[int, str]]:
        """(timestamp ms, message) of the job's CloudWatch log, oldest first; ``pattern``: a CloudWatch filter."""
        return []

    def log_tail(self, job: str, limit: int = 200) -> list[tuple[int, str]]:
        return []

    def metric_data(self, job: str, names: list[str], start: float, end: float, period: int = 60) -> dict[str, list]:
        """SageMaker host metrics of the job's instance: name -> [[epoch s, value], ...]."""
        return {}

    def list_objects(self, prefix: str) -> list[dict[str, Any]]:
        return []

    def presign(self, key: str, expires_s: int = 3600) -> str | None:
        """A time-limited GET link to an object in the bucket (demo media); None without a live bucket."""
        return None


class JobExists(Exception):
    pass


class StubTrainingBackend(TrainingBackend):
    def config(self) -> dict[str, Any]:
        return {}

    def image_uri(self) -> str | None:
        return None

    def create_job(self, spec: dict[str, Any]) -> None:
        raise RuntimeError("stub: no training stack on this deployment (deploy RobotsSimTraining)")

    def describe(self, name: str) -> dict[str, Any] | None:
        return None

    def stop(self, name: str) -> None:
        pass

    def read_json(self, key: str) -> Any | None:
        return None

    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None:
        pass


class SageMakerBackend(TrainingBackend):
    """The live backend: the training stack's config from SSM (``TRAINING_CONFIG_PARAM``), SageMaker, the bucket."""

    def __init__(self, cfg: fleet.FleetConfig, bucket: str | None, sm: Any = None, s3: Any = None, ssm: Any = None) -> None:
        self._cfg, self.bucket = cfg, bucket
        self._sm, self._s3, self._ssm = sm, s3, ssm

    @property
    def mode(self) -> str:  # type: ignore[override]
        return "live" if self.config().get("roleArn") else "stub"

    def config(self) -> dict[str, Any]:
        return self._cfg.get() or {}

    def _client(self, name: str) -> Any:
        attr = f"_{name}"
        if getattr(self, attr) is None:
            import boto3  # lazy

            setattr(self, attr, boto3.client({"sm": "sagemaker"}.get(name, name)))
        return getattr(self, attr)

    def _image_param(self, key: str) -> str | None:
        param = self.config().get(key)
        if not param:
            return None
        try:
            v = self._client("ssm").get_parameter(Name=param)["Parameter"]["Value"]
        except Exception:  # noqa: BLE001 - not built yet
            return None
        return v if "@sha256:" in v else None

    def image_uri(self) -> str | None:
        return self._image_param("imageParam")

    def rl_image_uri(self) -> str | None:
        return self._image_param("rlImageParam")

    def simvla_image_uri(self) -> str | None:
        return self._image_param("simvlaImageParam")

    def create_job(self, spec: dict[str, Any]) -> None:
        sm = self._client("sm")
        try:
            sm.create_training_job(**spec)
        except sm.exceptions.ResourceInUse as e:
            raise JobExists(spec["TrainingJobName"]) from e
        except Exception as e:  # noqa: BLE001
            if "already exists" in str(e) or "ResourceInUse" in str(e):
                raise JobExists(spec["TrainingJobName"]) from e
            raise

    def describe(self, name: str) -> dict[str, Any] | None:
        sm = self._client("sm")
        try:
            return sm.describe_training_job(TrainingJobName=name)
        except Exception as e:  # noqa: BLE001
            if "ValidationException" in type(e).__name__ or "not found" in str(e).lower() or "Requested resource not found" in str(e):
                return None
            raise

    def stop(self, name: str) -> None:
        try:
            self._client("sm").stop_training_job(TrainingJobName=name)
        except Exception:  # noqa: BLE001 - already stopped or finished
            pass

    def read_json(self, key: str) -> Any | None:
        s3 = self._client("s3")
        try:
            return json.loads(s3.get_object(Bucket=self.bucket, Key=key)["Body"].read())
        except Exception:  # noqa: BLE001 - missing (NoSuchKey) or unreadable
            return None

    def put_text(self, key: str, text: str, content_type: str = "text/yaml") -> None:
        self._client("s3").put_object(Bucket=self.bucket, Key=key, Body=text.encode(), ContentType=content_type)

    LOG_GROUP = "/aws/sagemaker/TrainingJobs"

    def _logs(self) -> Any:
        if getattr(self, "_logs_client", None) is None:
            import boto3  # lazy

            self._logs_client = boto3.client("logs")
        return self._logs_client

    def log_events(self, job: str, pattern: str | None = None, max_events: int = 5000) -> list[tuple[int, str]]:
        logs, out, token = self._logs(), [], None
        kw: dict[str, Any] = {"logGroupName": self.LOG_GROUP, "logStreamNamePrefix": f"{job}/"}
        if pattern:
            kw["filterPattern"] = pattern
        try:
            for _ in range(50):                        # bounded: a Lambda has 29 s
                page = logs.filter_log_events(**kw, **({"nextToken": token} if token else {}))
                out += [(e["timestamp"], e["message"]) for e in page.get("events", [])]
                token = page.get("nextToken")
                if not token or len(out) >= max_events:
                    break
        except Exception as e:  # noqa: BLE001 - no log yet (the job is starting) or no access: nothing to show
            print(f"[trainings] logs of {job}: {e!r}", flush=True)
        return sorted(out)[:max_events]

    def log_tail(self, job: str, limit: int = 200) -> list[tuple[int, str]]:
        logs = self._logs()
        try:
            streams = logs.describe_log_streams(logGroupName=self.LOG_GROUP, logStreamNamePrefix=f"{job}/").get("logStreams", [])
            if not streams:
                return []
            page = logs.get_log_events(logGroupName=self.LOG_GROUP, logStreamName=streams[0]["logStreamName"],
                                       limit=min(10000, limit), startFromHead=False)
            return [(e["timestamp"], e["message"]) for e in page.get("events", [])]
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] log tail of {job}: {e!r}", flush=True)
            return []

    def metric_data(self, job: str, names: list[str], start: float, end: float, period: int = 60) -> dict[str, list]:
        import datetime as dt

        if getattr(self, "_cw", None) is None:
            import boto3  # lazy

            self._cw = boto3.client("cloudwatch")
        queries = [{"Id": f"m{i}", "Label": n, "ReturnData": True, "MetricStat": {
            "Metric": {"Namespace": "/aws/sagemaker/TrainingJobs", "MetricName": n,
                       "Dimensions": [{"Name": "Host", "Value": f"{job}/algo-1"}]},
            "Period": period, "Stat": "Average"}} for i, n in enumerate(names)]
        try:
            r = self._cw.get_metric_data(MetricDataQueries=queries, ScanBy="TimestampAscending",
                                         StartTime=dt.datetime.fromtimestamp(start, dt.timezone.utc),
                                         EndTime=dt.datetime.fromtimestamp(end, dt.timezone.utc))
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] metrics of {job}: {e!r}", flush=True)
            return {}
        return {m["Label"]: [[ts.timestamp(), round(v, 2)] for ts, v in zip(m["Timestamps"], m["Values"])]
                for m in r.get("MetricDataResults", [])}

    def presign(self, key: str, expires_s: int = 3600) -> str | None:
        if not self.bucket:
            return None
        try:
            return self._client("s3").generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                                              ExpiresIn=expires_s)
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] presign {key}: {e!r}", flush=True)
            return None

    def list_objects(self, prefix: str) -> list[dict[str, Any]]:
        s3, out = self._client("s3"), []
        try:
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
                out += [{"key": o["Key"], "size": o["Size"], "modified": o["LastModified"].timestamp()}
                        for o in page.get("Contents", [])]
        except Exception as e:  # noqa: BLE001
            print(f"[trainings] list {prefix}: {e!r}", flush=True)
        return out


_default_backend: TrainingBackend | None = None


def default_backend() -> TrainingBackend:
    global _default_backend
    if _default_backend is None:
        param = os.environ.get("TRAINING_CONFIG_PARAM")
        _default_backend = SageMakerBackend(fleet.FleetConfig(param), os.environ.get("DATA_BUCKET")) if param \
            else StubTrainingBackend()
    return _default_backend


def _key(training_id: str) -> str:
    return TRAINING_PREFIX + training_id


def _get(store: RunStore, training_id: str) -> dict[str, Any]:
    item = next((i for i in store.get_run(_key(training_id)) if i.get("itemId") == TRAINING_ITEM), None)
    if item is None:
        raise TrainingNotFound(training_id)
    return to_json_safe(item)


def _set(store: RunStore, training_id: str, attrs: dict[str, Any]) -> None:
    store.update(_key(training_id), TRAINING_ITEM, {**attrs, "updatedAt": _now_iso()})


def _dataset(store: RunStore, dataset_id: str) -> dict[str, Any] | None:
    item = next((i for i in store.get_run(DATASET_PREFIX + dataset_id) if i.get("itemId") == DATASET_ITEM), None)
    return to_json_safe(item) if item else None


DATASET_PREFIX_S3 = "datasets/"          # robots_sim_contracts.dataset.dataset_s3_prefix
