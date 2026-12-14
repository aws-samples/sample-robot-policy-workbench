"""What the API returns for a training (trainings.py): the public record, its media links, and the shipped policy shown
beside a trained one.
"""
from __future__ import annotations

import os
from typing import Any

from robots_sim_contracts import trainers
from robots_sim_contracts.pricing import training_cost
from robots_sim_contracts.training import RL_RECIPES, TRAINING_ITEM

from .runs import RunStore
from .serialization import to_json_safe
from .training_store import TrainingBackend


SHIPPED_KEYS = ("episodes", "tracking_score", "fall_rate", "rms_lin", "rms_ang", "peak_current_a", "action_rate")


def _shipped_reference(store: RunStore, t: dict[str, Any], media: dict[str, Any]) -> dict[str, Any]:
    """A Sprout training's evaluation beside Fauna's shipped policy of the same family (the ``<recipe>_example`` training), when
    both were scored by the same harness (episodes, seed, terrain): the result page's reference column."""
    r = RL_RECIPES[t["recipe"]]
    ev = media.get("evaluation") or {}
    if not trainers.supports(r, "shipped_reference") or not (ev.get("ours") or {}).get("tracking_score"):
        return media
    # DynamoDB returns numbers as Decimal: compared with the float harness of a training read through _get, Decimal('0.4')
    # is not 0.4, and the reference never showed
    shipped = [to_json_safe(x) for x in store.list_items(TRAINING_ITEM)
               if x.get("recipe") == f"{t['recipe']}_example" and x.get("status") == "succeeded"]
    ev = to_json_safe(ev)
    if not shipped:
        return media
    src = max(shipped, key=lambda x: x.get("finishedAt", ""))
    sev = ((src.get("media") or {}).get("evaluation") or {})
    same = (sev.get("seed"), (sev.get("ours") or {}).get("episodes")) == (ev.get("seed"), (ev["ours"]).get("episodes"))
    if not same or (sev.get("harness") or {}) != (ev.get("harness") or {}):
        return media
    ref = {k: sev["ours"][k] for k in SHIPPED_KEYS if k in sev["ours"]}
    note = f"Fauna's shipped policy ({RL_RECIPES[src['recipe']].get('imported_iterations')} iterations), model {src.get('modelName')}"
    return {**media, "reference": {"kind": "shipped", "available": True, "note": note},
            "evaluation": {**ev, "reference": ref}}


def _media_urls(media: dict[str, Any] | None, backend: TrainingBackend) -> dict[str, Any] | None:
    """Presigned links to a job's demo media (reel, clips, reference), keyed like ``media.videos``."""
    if not media or not media.get("prefix"):
        return None
    pre = media["prefix"]
    vids = media.get("videos") or {}
    urls: dict[str, Any] = {}
    for k, v in vids.items():
        urls[k] = [backend.presign(pre + x) for x in v] if isinstance(v, list) else backend.presign(pre + v)
    urls["reel_clips"] = [backend.presign(pre + e["clip"]) if e.get("clip") else None for e in media.get("reel") or []]
    return urls


def _public(t: dict[str, Any], backend: TrainingBackend) -> dict[str, Any]:
    out = {k: v for k, v in t.items() if k not in ("runId", "itemId")}
    if not isinstance(out.get("controlStacks"), list):                 # recipe-component jobs written without it
        out["controlStacks"] = ["component"] if out.get("kind") == "component" else []
    if out.get("kind") == "component":
        out.setdefault("policyType", "component")
    home = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    for stage, s in (out.get("stages") or {}).items():
        job = s.get("job")
        region = s.get("region") or home                    # a job in a GPU region is read in that region's console
        if job and region:
            s["consoleUrl"] = f"https://{region}.console.aws.amazon.com/sagemaker/home?region={region}#/jobs/{job}"
            s["logsUrl"] = (f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/"
                            f"log-group/$252Faws$252Fsagemaker$252FTrainingJobs$3FlogStreamNameFilter$3D{job}")
    if t.get("recipe") in RL_RECIPES:              # what the page may offer (Record Demo, ...): the recipe's trainer decides
        out["capabilities"] = sorted(trainers.capabilities(RL_RECIPES[t["recipe"]]))
    demo = t.get("demo") or {}
    out["cost"] = training_cost({**t, "stages": {**(t.get("stages") or {}), **({"demo": demo} if demo.get("instanceType") else {})}})
    for holder in (out, out.get("smokeResult") or {}):
        if holder.get("media"):
            holder["media"] = {**holder["media"], "urls": _media_urls(holder["media"], backend)}
    return out
