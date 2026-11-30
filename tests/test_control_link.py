"""Runner -> control stack link (design §3.8): the runner's requests carry the run's CONTROL_TOKEN, to the control
API only (never to the simulator's health endpoint)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from robots_sim_runner import lifecycle


@pytest.fixture()
def server():
    seen: list[dict] = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append({"path": self.path, "auth": self.headers.get("Authorization")})
            body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()


def test_token_goes_to_the_control_api_only(server, monkeypatch):
    base, seen = server
    monkeypatch.setattr(lifecycle, "CTL", f"{base}/ctl")
    monkeypatch.setattr(lifecycle, "CONTROL_TOKEN", "tok-123")
    assert lifecycle.http("GET", f"{base}/ctl/healthz") == (200, {"ok": True})
    lifecycle.http("GET", f"{base}/healthz")                   # e.g. the simulator's
    lifecycle.http("GET", f"{base}/ctlx/healthz")              # a prefix of the control URL is not the control API
    assert [s["auth"] for s in seen] == ["Bearer tok-123", None, None]


def test_no_token_no_header(server, monkeypatch):
    base, seen = server
    monkeypatch.setattr(lifecycle, "CTL", base)
    monkeypatch.setattr(lifecycle, "CONTROL_TOKEN", "")
    lifecycle.http("GET", f"{base}/episode/status")
    assert seen[0]["auth"] is None


def test_a_control_stack_that_never_gets_ready_is_restarted_once(monkeypatch):
    """Nav2's bring-up stalled in 2 of ~20 runs; the runner starts one fresh control task before failing."""
    calls = {"wait": [], "stop": [], "start": 0}
    monkeypatch.setattr(lifecycle, "CTL", "")
    monkeypatch.setattr(lifecycle, "set_control_url", lambda u: monkeypatch.setattr(lifecycle, "CTL", u))

    def fake_wait(name, url, timeout, **kw):
        calls["wait"].append(timeout)
        if len(calls["wait"]) == 1:
            raise TimeoutError("control stack did not become ready within 300s")
        return {"ready": True}

    class FakeControl:
        def wait_url(self, *a, **k):
            return "http://10.0.0.2:8082"

        def stop(self, reason):
            calls["stop"].append(reason)
            monkeypatch.setattr(lifecycle, "CTL", "")           # start_control_task clears the url
        status = describe = lambda self, *a, **k: {}

    class FakeRep:
        def header(self, **kw):
            calls.setdefault("header", []).append(kw)

    run = lifecycle.Run.__new__(lifecycle.Run)
    run.control, run.rep = FakeControl(), FakeRep()
    run.start_control_task = lambda meta: calls.__setitem__("start", calls["start"] + 1)
    monkeypatch.setattr(lifecycle, "wait_ready", fake_wait)
    monkeypatch.setattr(lifecycle, "CONTROL_READY_TIMEOUT_S", 600.0)
    run.await_control_ready({})
    assert calls["wait"] == [300.0, 600.0] and len(calls["stop"]) == 1 and calls["start"] == 1
    assert {"controlRestarts": 1} in calls["header"]
    # a second stall fails the run
    calls.update(wait=[], stop=[], start=0)
    monkeypatch.setattr(lifecycle, "CTL", "")
    monkeypatch.setattr(lifecycle, "wait_ready", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("again")))
    with pytest.raises(TimeoutError):
        run.await_control_ready({})
    assert calls["start"] == 1
