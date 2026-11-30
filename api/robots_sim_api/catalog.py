"""The package catalog the API serves: ``catalog.json`` published to S3 by ``infrastructure/scripts/publish_packages.py``.

Read from ``s3://$PACKAGES_BUCKET/$CATALOG_KEY`` (cached for a minute per Lambda container), or built from a local
packages directory when ``PACKAGES_DIR`` is set (tests, local development).
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

from robots_sim_contracts.dataset import dataset_spec
from robots_sim_contracts.packages import PackageError, Scene, Task, firmware_fits, full_catalog, model_fits

from .router import ApiError

_CACHE: dict[str, Any] = {"at": 0.0, "data": None}
TTL_S = 60.0
# trained models (design §5.10) live in the runs table, not in catalog.json: a provider set by the app lists them
_TRAINED: dict[str, Any] = {"fn": None, "at": float("-inf"), "data": []}
TRAINED_TTL_S = 15.0


def set_trained_models(fn) -> None:
    """``fn() -> [model catalog item]``: the registered trained models (trainings.trained_models)."""
    _TRAINED.update(fn=fn, at=float("-inf"), data=[])


def invalidate() -> None:
    _TRAINED["at"] = float("-inf")


def _trained_models() -> list[dict[str, Any]]:
    if _TRAINED["fn"] is None:
        return []
    if time.time() - _TRAINED["at"] > TRAINED_TTL_S:
        try:
            _TRAINED["data"] = list(_TRAINED["fn"]())
        except Exception as exc:  # noqa: BLE001 - the packaged catalog still works without them
            print(f"[catalog] trained models unavailable: {exc!r}", flush=True)
        _TRAINED["at"] = time.time()
    return _TRAINED["data"]


def load_catalog() -> dict[str, Any]:
    """The published package catalog plus the trained models (each listed under the control stacks that run it)."""
    base = _load_packages()
    extra = [m for m in _trained_models() if m["name"] not in {p["name"] for p in base.get("models", [])}]
    if not extra:
        return base
    controllers, robots = base.get("controllers", []), base.get("robots", [])
    models = [*base.get("models", []),
              *({**m, "control_stacks": [c["name"] for c in controllers if model_fits(c["doc"], m["doc"])],
                 "firmware_robots": [r["name"] for r in robots if firmware_fits(r["doc"], m["doc"])]} for m in extra)]
    ctls = [{**c, "models": [*(c.get("models") or []), *(m["name"] for m in extra if model_fits(c["doc"], m["doc"]))]}
            for c in controllers]
    rbts = [{**r, "firmware_models": [*(r.get("firmware_models") or []),
                                      *(m["name"] for m in extra if firmware_fits(r["doc"], m["doc"]))]} for r in robots]
    return {**base, "models": models, "controllers": ctls, "robots": rbts}


def _load_packages() -> dict[str, Any]:
    if _CACHE["data"] is not None and time.time() - _CACHE["at"] < TTL_S:
        return _CACHE["data"]
    if os.environ.get("PACKAGES_DIR"):
        data = full_catalog(Path(os.environ["PACKAGES_DIR"]))
    else:
        bucket = os.environ.get("PACKAGES_BUCKET")
        if not bucket:
            raise ApiError(503, "No package catalog configured (PACKAGES_BUCKET unset)")
        import boto3  # lazy

        try:
            obj = boto3.client("s3").get_object(Bucket=bucket, Key=os.environ.get("CATALOG_KEY", "packages/catalog.json"))
        except Exception as exc:  # noqa: BLE001
            raise ApiError(503, f"Package catalog not published yet: {exc}") from exc
        data = json.loads(obj["Body"].read())
    _CACHE.update(at=time.time(), data=data)
    return data


def get(kind: str, name: str) -> dict[str, Any]:
    for item in load_catalog().get(kind, []):
        if item["name"] == name:
            return item
    raise ApiError(400, f"unknown {kind[:-1]} {name!r}")


def scene_obj(name: str) -> Scene:
    return Scene(name=name, dir=Path("/nonexistent"), doc=get("scenes", name)["doc"])


def task_obj(name: str) -> Task:
    return Task(name=name, dir=Path("/nonexistent"), doc=get("tasks", name)["doc"])


def summaries(kind: str) -> list[dict[str, Any]]:
    """Catalog entries without the bulky manifest, plus the bits the UI shows."""
    out = []
    for item in load_catalog().get(kind, []):
        s = {k: v for k, v in item.items() if k not in ("doc", "contract", "model_key", "package_prefix")}
        s["has_model"] = bool(item.get("model_key"))
        doc = item["doc"]
        if kind == "robots":
            s["namespace"] = doc.get("namespace")
            s["asset_note"] = doc.get("asset_note", "")
            b = doc["base"]
            s["base"] = {k: b.get(k) for k in ("type", "kinematics", "max_linear", "max_angular", "joints", "gripper_joint",
                                               "wheel_radius", "track_width", "left_joints", "right_joints",
                                               "init_joint_positions", "rest_pose_deg", "drive")}
            s["sensors"] = _sensor_summary(doc.get("sensors", {}))
            s["cameras"] = [{k: c.get(k) for k in ("name", "parent", "frame", "width", "height", "rate_hz")}
                            for c in doc.get("sensors", {}).get("cameras", [])]
            s["footprint"] = doc.get("footprint")
            s["safety"] = doc.get("safety")
            s["simulation"] = {k: doc["sim"].get(k) for k in ("physics_dt", "render_dt", "physics_device", "usd", "base_link_prim")}
            s["simulation"]["policy"] = (doc["sim"].get("policy") or {}).get("spec")
            io = item.get("contract", {}).get("robot_io", {})
            s["topics"] = [t["name"] for t in io.get("provides", [])]
            s["io"] = {k: [{"name": t["name"], "type": t.get("type")} for t in io.get(k, [])]
                       for k in ("provides", "consumes", "services")}
            s["dataset"] = dataset_summary(doc)
        if kind == "scenes":
            s["bounds"] = doc.get("bounds")
            s["obstacles"] = len(doc.get("obstacles", []))
            s["location_poses"] = doc.get("locations", {})
            s["spawn_poses"] = doc.get("spawns", {})
            s["preview_key"] = item.get("preview_key")
            s["kind"] = doc.get("kind", "navigation")
            s["objects"] = [{k: o.get(k) for k in ("name", "role", "mass", "pose")} for o in doc.get("objects") or []]
            s["asset_note"] = doc.get("asset_note", "")
            s["stage"] = doc.get("stage")
        if kind == "tasks":
            s["kind"] = doc.get("kind", "navigation")
            s["instruction"] = doc.get("instruction")
            s["success"] = doc.get("success")
            s["instances"] = doc.get("instances")
            s["interactive"] = bool(doc.get("interactive"))
            s["requires_llm"] = bool(doc.get("requires_llm"))
            s["randomisation"] = doc.get("randomisation")     # ranges at level 1 (design §5.7)
        if kind == "controllers":
            s["requires"] = doc.get("requires", [])
            s["model_id_default"] = doc.get("model_id_default")
            s["runtime"] = doc.get("runtime", "default")
            from robots_sim_contracts.hosts import control_host

            try:
                h = control_host(doc)          # where its control task runs (design §3.8)
                s["host"] = {"family": h["family"], "label": h["label"], "memory_mib": h["memory_mib"],
                             "gpu_memory_gb": h["gpu_memory_gb"]}
            except ValueError:
                s["host"] = None
            s["entrypoint"] = doc.get("entrypoint")
            s["policy_types"] = list((doc.get("models") or {}).get("policy_types") or [])
            s["models_optional"] = bool((doc.get("models") or {}).get("optional"))
            s["restricted_to"] = list(doc.get("robots") or [])
        if kind == "models":
            s["source"] = doc.get("source") or {}
            s["licence"] = doc.get("licence")
            s["tasks"] = list(doc.get("tasks") or [])
            s["interface"] = doc.get("interface") or {}
            s["inference"] = doc.get("inference") or {}
            s["training"] = doc.get("training") or {}
            s["reported"] = doc.get("reported") or {}
            s["size_bytes"] = item.get("size_bytes")
        out.append(s)
    return out


def dataset_summary(doc: dict) -> dict[str, Any] | None:
    """The robot's LeRobot export (robot.yaml ``dataset``), or None if it exports none."""
    try:
        spec = dataset_spec(doc)
    except PackageError:
        return None
    if spec is None:
        return None
    return {"robot_type": spec["robot_type"], "fps": spec["fps"], "state": spec["state"]["names"],
            "action": spec["action"]["names"], "cameras": [c["key"] for c in spec["cameras"]],
            # an arm's bag holds its cameras only in runs recorded for a dataset (recordDataset)
            "needs_record_dataset": doc["base"]["type"] == "arm"}


def _sensor_summary(sensors: dict) -> list[dict[str, Any]]:
    out = []
    if sensors.get("lidar"):
        lid = sensors["lidar"]
        out.append({"type": "2D lidar", "detail": f"{lid['beams']} beams, {lid['range_max']} m, {lid['rate_hz']} Hz"})
    for cam in sensors.get("cameras", []):
        if "hfov_deg" in cam:
            fov = float(cam["hfov_deg"])
        else:                                    # pinhole intrinsics: horizontal FOV from aperture and focal length
            fov = math.degrees(2 * math.atan(float(cam["horizontal_aperture"]) / (2 * float(cam["focal_length"]))))
        where = f", on {cam['parent']}" if cam.get("parent") else ""
        out.append({"type": f"camera ({cam['name']})", "detail": f"{cam['width']}x{cam['height']}, {fov:.0f} deg, {cam['rate_hz']} Hz{where}"})
    if sensors.get("imu"):
        out.append({"type": "IMU", "detail": f"{sensors['imu']['rate_hz']} Hz"})
    return out


def model_url(item: dict[str, Any], expires_s: int = 3600) -> str | None:
    """Presigned URL of the package's 3D preview (GLB written by the publish step), if it has one."""
    key, bucket = item.get("model_key"), os.environ.get("PACKAGES_BUCKET")
    if not key or not bucket:
        return None
    return _presign(bucket, key, expires_s)


def preview_url(item: dict[str, Any], expires_s: int = 3600) -> str | None:
    key, bucket = item.get("preview_key"), os.environ.get("PACKAGES_BUCKET")
    if not key or not bucket:
        return None
    return _presign(bucket, key, expires_s)


def _presign(bucket: str, key: str, expires_s: int) -> str:
    import boto3  # lazy
    from botocore.config import Config

    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    s3 = boto3.client("s3", region_name=region, config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}))
    return s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=expires_s)
