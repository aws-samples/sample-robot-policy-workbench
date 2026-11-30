"""The fleet stack's configuration document, read from SSM at run time (``FLEET_CONFIG_PARAM``).

The fleet stack is deployed after the platform and writes its cluster, task definition, network and live-view
channels to one SSM parameter; the API reads it on demand, so neither stack references the other's resources at
deploy time. Cached per Lambda container: 5 minutes when found, 60 seconds while absent.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

TTL_FOUND_S, TTL_ABSENT_S = 300.0, 60.0


def load_ssm(param: str) -> dict[str, Any] | None:
    import boto3  # lazy

    ssm = boto3.client("ssm")
    try:
        return json.loads(ssm.get_parameter(Name=param)["Parameter"]["Value"])
    except ssm.exceptions.ParameterNotFound:
        return None


class FleetConfig:
    def __init__(self, param: str | None, loader: Callable[[str], dict | None] = load_ssm) -> None:
        self.param, self.loader = param, loader
        self._value: dict | None = None
        self._at = float("-inf")

    def get(self) -> dict[str, Any] | None:
        if not self.param:
            return None
        now = time.monotonic()
        if now - self._at > (TTL_FOUND_S if self._value else TTL_ABSENT_S):
            try:
                self._value = self.loader(self.param)
            except Exception as exc:  # noqa: BLE001 - keep the last good value on a transient error
                print(f"[fleet] could not read {self.param}: {exc}", flush=True)
            self._at = now
        return self._value

    def live_view(self) -> dict[str, Any]:
        """{"viewerRoleArn": str, "channels": {slot: arn}} or {} when the fleet has no live view."""
        return dict((self.get() or {}).get("liveView") or {})


_default: FleetConfig | None = None


def default() -> FleetConfig:
    global _default
    if _default is None or _default.param != os.environ.get("FLEET_CONFIG_PARAM"):
        _default = FleetConfig(os.environ.get("FLEET_CONFIG_PARAM"))
    return _default
