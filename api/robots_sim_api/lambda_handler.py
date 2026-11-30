"""AWS Lambda entrypoints: the HTTP API and the ECS stopped-task watcher. The router is built once per container."""
from __future__ import annotations

from typing import Any

from .app import build_app
from .watcher import on_task_stopped  # noqa: F401 - re-exported as a handler

_APP = build_app()


def handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    return _APP.dispatch(event)
