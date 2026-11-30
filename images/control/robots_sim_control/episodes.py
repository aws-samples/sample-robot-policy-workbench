"""Drive episodes on a standalone control stack (design §3.8; docs/standalone.md) — the runner's job, minus
the simulator: no reset. What an episode achieved is what the control stack claims (and what its recordings show);
with ``--events`` (the ground truth of a stand-in world: ``kinematic_robot --events``, the MuJoCo practice world
included) each episode is also scored by the fleet's scorer (``robots_sim_contracts.scoring``).

    python3 -m robots_sim_control.episodes --url http://127.0.0.1:8082 --task waypoint_nav --count 2 --seed 7
    python3 -m robots_sim_control.episodes --url http://edge:8082 --token "$CONTROL_TOKEN" --instance my_episode.json

Episodes come from the task package and the scene package (``robots_sim_contracts.instances``, the same seeded
instances a simulation run would get), or from a JSON file. Only the first episode sets the robot's start pose
(AMCL's initial pose): a real robot is wherever the previous episode left it, so the following episodes keep the
current localisation (``--set-start always`` re-localises every time, ``never`` not even the first). The robot
must physically be at the first episode's start pose (``--print-instances`` shows it).

Dependency-free (stdlib + robots_sim_contracts): runs in the control image or on a laptop
(``PYTHONPATH=contracts:images/control``). Exit code 0 when every episode ended with the claim ``done``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class Control:
    """The control stack's HTTP API (supervisor.py)."""

    def __init__(self, url: str, token: str = "") -> None:
        self.url, self.token = url.rstrip("/"), token

    def call(self, method: str, path: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.token}"} if self.token else {})}
        req = urllib.request.Request(self.url + path, method=method, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - the operator's own endpoint
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            return 0, {"error": repr(e)}


def log(msg: str) -> None:
    print(f"[episodes {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def build_instances(packages: Path, task: str, scene: str, seed: int, count: int) -> list[dict]:
    from robots_sim_contracts.instances import make_instances
    from robots_sim_contracts.packages import load_scene, load_task

    return make_instances(load_task(task, packages), load_scene(scene, packages), seed=seed, count=count)


def plan_starts(instances: list[dict], mode: str) -> list[dict]:
    """``first``: only the first episode carries a start pose; ``never``: none; ``always``: all."""
    out = []
    for i, inst in enumerate(instances):
        keep = mode == "always" or (mode == "first" and i == 0)
        out.append(inst if keep else {**inst, "start": None})
    return out


def wait_ready(ctl: Control, timeout: float) -> dict:
    t0, last = time.time(), 0.0
    while time.time() - t0 < timeout:
        code, h = ctl.call("GET", "/healthz", timeout=10)
        if code == 401:
            raise SystemExit("the control stack refused the token (401)")
        if code == 200 and h.get("ready"):
            return h
        if time.time() - last > 30:
            log(f"waiting for the control stack ({time.time() - t0:.0f}s): {code} {json.dumps(h)[:200]}")
            last = time.time()
        time.sleep(3)
    raise SystemExit(f"the control stack was not ready within {timeout:.0f}s")


def audit(ctl: Control) -> dict:
    """The live graph against the robot's contract. Ground truth or simulator control visible is fatal; a missing
    provided topic is reported (a real robot has no /clock, a stripped-down driver may lack a sensor)."""
    _, a = ctl.call("GET", "/audit", timeout=30)
    rt = a.get("runtime") or {}
    if rt.get("forbidden_visible"):
        raise SystemExit(f"contract audit: forbidden interfaces visible: {rt['forbidden_visible']}")
    if not (a.get("static") or {}).get("ok", True):
        raise SystemExit(f"contract audit: the control-stack code failed the static audit: {a.get('static')}")
    if rt.get("missing_topics") or rt.get("missing_services"):
        log(f"contract audit: missing {rt.get('missing_topics')} {rt.get('missing_services')}")
    return a


def episode_events(path: Path, t0: float, t1: float) -> list[dict]:
    """The ground-truth events between the episode's start and end (wall time), between episode markers."""
    out = [{"type": "episode_start", "t": t0}]
    with open(path) as f:
        for line in f:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if t0 <= float(ev.get("t", -1)) <= t1:
                out.append(ev)
    return out + [{"type": "episode_end", "t": t1}]


def score(path: Path, inst: dict, t0: float, t1: float, claim: dict | None) -> dict:
    from robots_sim_contracts.scoring import score_episode

    return score_episode(episode_events(path, t0, t1), inst, claim=claim)


def run_episode(ctl: Control, eid: str, inst: dict, *, controller: str | None, timeout_scale: float,
                ready_timeout: float = 300.0, poll_s: float = 1.0, events: Path | None = None) -> dict:
    code, r = ctl.call("POST", "/episode/start", {"episode_id": eid, "instance": inst,
                                                  **({"controller": controller} if controller else {})}, timeout=120)
    if code != 200:
        return {"episode": eid, "error": f"start refused: {code} {r}"}
    log(f"{eid}: started (localised={r.get('localised')}): {inst.get('instruction', '')[:120]}")
    w = time.time()                     # the episode's clock starts once the stack is ready (a VLA loads first)
    while time.time() - w < ready_timeout:
        _, st = ctl.call("GET", "/episode/status", timeout=10)
        if st.get("ready") or st.get("claim") or st.get("running") is False:
            break
        time.sleep(poll_s)
    timeout = float(inst.get("timeout_s") or 300) * timeout_scale     # wall time: no simulator clock here
    t0, end = time.time(), "timeout"
    while time.time() - t0 < timeout:
        _, st = ctl.call("GET", "/episode/status", timeout=10)
        if st.get("claim"):
            end = "claim"
            break
        if st.get("running") is False:
            end = f"controller exited ({st.get('exit_code')})"
            break
        time.sleep(poll_s)
    t_end = time.time()
    _, stopped = ctl.call("POST", "/episode/stop", {}, timeout=900)
    _, up = ctl.call("POST", "/episode/upload", {"episode_id": eid}, timeout=900)
    claim = stopped.get("claim") or {}
    out = {"episode": eid, "end": end, "claim": claim.get("status"), "claimDetail": claim,
           "wallS": round(time.time() - t0, 1), "files": stopped.get("files") or {},
           "uploaded": up.get("artifacts") or {}, **({"uploadErrors": up["upload_errors"]} if up.get("upload_errors") else {})}
    if events is not None:
        # the fleet's scorer on the stand-in world's ground truth (timeouts in wall time, the instance's own)
        out["verdict"] = score(events, {**inst, "timeout_s": timeout}, t0, t_end, claim)
    log(f"{eid}: {end}, claim={out['claim']} after {out['wallS']} s"
        + (f", verdict success={out['verdict'].get('success')}" if events is not None else ""))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Drive episodes on a standalone control stack")
    ap.add_argument("--url", default=os.environ.get("CONTROL_URL", "http://127.0.0.1:8082"))
    ap.add_argument("--token", default=os.environ.get("CONTROL_TOKEN", ""))
    ap.add_argument("--packages", default=os.environ.get("PACKAGES_DIR", "packages"))
    ap.add_argument("--task", help="task package (episodes from its instance generator)")
    ap.add_argument("--scene", default=os.environ.get("SCENE"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--instance", help="a JSON file: one instance or a list (instead of --task)")
    ap.add_argument("--controller", help="control stack (default: the stack's CONTROLLER)")
    ap.add_argument("--set-start", choices=("first", "always", "never"), default="first")
    ap.add_argument("--timeout-scale", type=float, default=1.0, help="episode timeout = task timeout_s x this (wall time)")
    ap.add_argument("--ready-timeout", type=float, default=600.0, help="wait this long for the stack's /healthz")
    ap.add_argument("--print-instances", action="store_true", help="print the episodes and exit")
    ap.add_argument("--no-audit", action="store_true")
    ap.add_argument("--out", help="write the summary JSON here (default: stdout)")
    ap.add_argument("--events", type=Path, help="a stand-in world's ground truth (kinematic_robot --events): score "
                                                "each episode; exit 0 when every verdict is a success")
    a = ap.parse_args(argv)
    if a.instance:
        doc = json.loads(Path(a.instance).read_text())
        instances = doc if isinstance(doc, list) else [doc]
        for i, inst in enumerate(instances):
            inst.setdefault("index", i)
    elif a.task and a.scene:
        instances = build_instances(Path(a.packages), a.task, a.scene, a.seed, a.count)
    else:
        ap.error("give --task and --scene (or SCENE), or --instance")
    if a.print_instances:
        print(json.dumps(instances, indent=1))
        return 0
    ctl = Control(a.url, a.token)
    health = wait_ready(ctl, a.ready_timeout)
    log(f"control stack ready: robot={health.get('robot')} bridge={json.dumps(health.get('bridge'))}")
    summary: dict[str, Any] = {"url": a.url, "robot": health.get("robot"), "episodes": []}
    if not a.no_audit:
        summary["audit"] = (audit(ctl).get("runtime") or {})
    for inst in plan_starts(instances, a.set_start):
        summary["episodes"].append(run_episode(ctl, f"ep-{int(inst.get('index', 0)) + 1:03d}", inst,
                                               controller=a.controller, timeout_scale=a.timeout_scale,
                                               events=a.events))
    summary["done"] = sum(1 for e in summary["episodes"] if e.get("claim") == "done")
    if a.events is not None:
        summary["successes"] = sum(1 for e in summary["episodes"] if (e.get("verdict") or {}).get("success"))
    text = json.dumps(summary, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    if a.events is not None:
        return 0 if summary["successes"] == len(summary["episodes"]) else 1
    return 0 if summary["done"] == len(summary["episodes"]) else 1


if __name__ == "__main__":
    sys.exit(main())
