"""The openpi policy-server protocol (design §5.9): msgpack messages over one WebSocket.

On connect the server sends its metadata (a msgpack map); then each request is an observation map and each reply an
action map (``actions``: an (H, D) array, plus whatever the server adds, e.g. ``server_timing``). A text frame from the
server is an error (its traceback). NumPy arrays travel as maps with ``__ndarray__``, ``data``, ``dtype`` and
``shape``, the encoding of ``openpi_client.msgpack_numpy``, so this client talks to openpi's
``serve_policy.py`` and openpi clients talk to ``serve_policy`` here. Object arrays are refused (no pickle).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _pack(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"unsupported dtype {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_pack)


def unpackb(data: bytes) -> Any:
    import msgpack

    return msgpack.unpackb(data, object_hook=_unpack)


class Client:
    """A synchronous openpi client: ``Client(url).infer(obs) -> dict``."""

    def __init__(self, url: str, *, api_key: str | None = None, timeout_s: float = 300.0) -> None:
        import time

        from websockets.sync.client import connect

        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        t0, last = time.time(), None
        while True:            # the server may still be loading its model
            try:
                self.ws = connect(url, compression=None, max_size=None, additional_headers=headers, open_timeout=30)
                break
            except (OSError, TimeoutError) as e:
                last = e
                if time.time() - t0 > timeout_s:
                    raise ConnectionError(f"policy server {url} unreachable for {timeout_s:.0f}s: {last!r}") from e
                time.sleep(5)
        self.metadata = unpackb(self.ws.recv())

    def infer(self, obs: dict) -> dict:
        self.ws.send(packb(obs))
        reply = self.ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"policy server error:\n{reply[-2000:]}")
        return unpackb(reply)

    def close(self) -> None:
        try:
            self.ws.close()
        except Exception:  # noqa: BLE001
            pass


def serve(infer, *, host: str = "0.0.0.0", port: int = 8000, metadata: dict | None = None) -> None:  # pragma: no cover
    """Serve ``infer(obs) -> dict`` with the openpi protocol until interrupted (GET /healthz answers OK)."""
    import http
    import traceback

    from websockets.sync.server import serve as ws_serve

    def handler(ws) -> None:
        ws.send(packb(metadata or {}))
        while True:
            try:
                obs = unpackb(ws.recv())
            except Exception:  # noqa: BLE001 - closed connection
                return
            try:
                ws.send(packb(infer(obs)))
            except Exception:  # noqa: BLE001 - the protocol's error frame, then close
                ws.send(traceback.format_exc())
                ws.close()
                return

    def health(conn, request):
        if request.path == "/healthz":
            return conn.respond(http.HTTPStatus.OK, "OK\n")
        return None

    with ws_serve(handler, host, port, compression=None, max_size=None, process_request=health) as server:
        server.serve_forever()
