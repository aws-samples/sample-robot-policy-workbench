"""A tiny router for API Gateway HTTP API (payload format 2.0) proxy integration.

Pure and testable: ``dispatch(event)`` takes the event dict API Gateway sends and returns the response dict API
Gateway expects. No web framework, no AWS SDK — handlers are plain callables.

Route patterns use ``{name}`` path parameters, e.g. ``/v1/runs/{runId}``. A handler receives a ``Request`` and returns
either a ``(status, body)`` tuple or a plain body (defaults to 200).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .serialization import to_json_safe


def _cors_headers() -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": os.environ.get("ALLOWED_ORIGIN", "*"),
        "Access-Control-Allow-Headers": "Content-Type,Authorization",
        "Access-Control-Allow-Methods": "GET,POST,PUT,DELETE,OPTIONS",
    }


@dataclass
class Request:
    method: str
    path: str
    path_params: dict[str, str] = field(default_factory=dict)
    query: dict[str, str] = field(default_factory=dict)
    body: Any = None
    claims: dict[str, Any] = field(default_factory=dict)

    @property
    def user(self) -> str:
        return self.claims.get("cognito:username") or self.claims.get("email") or self.claims.get("sub") or "anonymous"

    @property
    def groups(self) -> list[str]:
        """The caller's Cognito groups. API Gateway passes a list claim as the string ``[a b]``."""
        g = self.claims.get("cognito:groups") or []
        if isinstance(g, str):
            g = g.strip("[]").replace(",", " ").split()
        return [str(x) for x in g]


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


Handler = Callable[[Request], Any]


class Router:
    def __init__(self) -> None:
        self._routes: list[tuple[str, re.Pattern[str], list[str], Handler]] = []
        # called with every request before its handler; raise ApiError to refuse it
        self.guards: list[Handler] = []

    def add(self, method: str, pattern: str, handler: Handler) -> None:
        names: list[str] = []

        def _repl(match: re.Match[str]) -> str:
            names.append(match.group(1))
            return r"(?P<%s>[^/]+)" % match.group(1)

        regex = re.sub(r"\{([^}]+)\}", _repl, pattern)
        self._routes.append((method.upper(), re.compile(f"^{regex}$"), names, handler))

    def route(self, method: str, pattern: str) -> Callable[[Handler], Handler]:
        def _decorator(handler: Handler) -> Handler:
            self.add(method, pattern, handler)
            return handler

        return _decorator

    def dispatch(self, event: dict[str, Any]) -> dict[str, Any]:
        method = (event.get("requestContext", {}).get("http", {}).get("method") or event.get("httpMethod") or "GET").upper()
        path = event.get("rawPath") or event.get("path") or "/"
        if method == "OPTIONS":
            return _response(204, None)
        for route_method, regex, _names, handler in self._routes:
            if route_method != method:
                continue
            match = regex.match(path)
            if not match:
                continue
            request = Request(method=method, path=path, path_params=match.groupdict(),
                              query=event.get("queryStringParameters") or {}, body=_parse_body(event),
                              claims=_extract_claims(event))
            from .isolation import CURRENT              # who is asking: owner and scope of what the handler creates

            token = CURRENT.set(request)
            try:
                for guard in self.guards:
                    guard(request)
                result = handler(request)
            except ApiError as exc:
                return _response(exc.status, {"error": exc.message})
            except ValueError as exc:
                return _response(400, {"error": str(exc)})
            finally:
                CURRENT.reset(token)
            if isinstance(result, tuple):
                status, body = result
                return _response(status, body)
            return _response(200, result)
        return _response(404, {"error": f"No route for {method} {path}"})


def _parse_body(event: dict[str, Any]) -> Any:
    raw = event.get("body")
    if not raw:
        return None
    if event.get("isBase64Encoded"):
        import base64

        raw = base64.b64decode(raw).decode("utf-8")
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None


def _extract_claims(event: dict[str, Any]) -> dict[str, Any]:
    authorizer = event.get("requestContext", {}).get("authorizer", {})
    jwt = authorizer.get("jwt", {}) if isinstance(authorizer, dict) else {}
    return jwt.get("claims", {}) if isinstance(jwt, dict) else {}


def _response(status: int, body: Any) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", **_cors_headers()}
    if body is None:
        return {"statusCode": status, "headers": headers, "body": ""}
    return {"statusCode": status, "headers": headers, "body": json.dumps(to_json_safe(body), separators=(",", ":"))}
