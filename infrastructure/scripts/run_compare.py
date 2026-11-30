#!/usr/bin/env python3
"""Start the same run (scene, task, controller, seed, episodes) for several robots, wait, print verdicts side by side.

    run_compare.py quadruped quadruped:spot_flat_4000 [--episodes 3] [--seed 42] [--scene warehouse_demo] [--task waypoint_nav]

Each argument is ``robot`` or ``robot:model`` (a model the robot's firmware or control stack runs, §5.9 / §5.11),
optionally ``@controller`` (``so101:lift_smolvla_60ok@smolvla``), and optionally ``=label``.

``--suite`` starts them as one run suite (``POST /v1/suites``, design §1.1 F18) and prints the suite's pairwise table.

Signs in with a throw-away Cognito user (deleted at the end), like smoke_test_api.py. Used by design §5.11
(a retrained Spot locomotion policy against the bundled one). Runs start together; the fleet runs them in parallel
when it has capacity, otherwise one waits (capacity_wait).
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import sys
import time

import boto3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from smoke_test_api import call  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("robots", nargs="+")
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--controller", default="nav2_waypoints")
    ap.add_argument("--scene", default="warehouse_demo")
    ap.add_argument("--task", default="waypoint_nav")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout-min", type=int, default=90)
    ap.add_argument("--suite", action="store_true", help="start the variants as one run suite (POST /v1/suites)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--param", action="append", default=[], help="a run parameter K=V (e.g. SIM_DEBUG=1)")
    ap.add_argument("--retry", action="store_true", help="the arguments are run ids: retry them (POST /v1/runs/<id>/retry)")
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"cmp-{secrets.token_hex(4)}@example.invalid"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                          UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api = out["ApiUrl"]
        if a.suite:
            return suite(a, api, lambda: idp.initiate_auth(
                AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"], tok)
        ids = {}
        for spec in (a.robots if not a.retry else []):
            r, _, model = spec.partition(":")
            code, run = call(api, tok, "POST", "/v1/runs", {"robot": r, "scene": a.scene, "task": a.task,
                             "controller": a.controller, "episodes": a.episodes, "seed": a.seed, "name": f"compare {spec}",
                             **({"model": model} if model else {}),
                             **({"params": dict(p.split("=", 1) for p in a.param)} if a.param else {})})
            print(spec, code, run.get("runId"), run.get("status"), run.get("failureReason") or run.get("error") or "")
            if code == 202:
                ids[spec] = run["runId"]
        for rid in (a.robots if a.retry else []):
            code, run = call(api, tok, "POST", f"/v1/runs/{rid}/retry")
            print("retry", rid, code, run.get("status"), run.get("error") or "")
            if code in (200, 202):
                ids[rid] = rid
        deadline = time.time() + a.timeout_min * 60
        last = {}
        signed_in = time.time()
        while ids and time.time() < deadline:
            if time.time() - signed_in > 45 * 60:        # the Cognito id token lasts an hour: sign in again
                tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                        AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
                signed_in = time.time()
            done = []
            for r, rid in ids.items():
                _, d = call(api, tok, "GET", f"/v1/runs/{rid}")
                st = d.get("status")
                if st != last.get(r):
                    print(time.strftime("%H:%M:%S"), r, st, d.get("failureReason") or "")
                    last[r] = st
                if st in ("succeeded", "failed", "cancelled"):
                    done.append(r)
            if len(done) == len(ids):
                break
            time.sleep(30)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        if len(ids) == 2:
            _, cmp = call(api, tok, "GET", "/v1/compare?runs=" + ",".join(ids.values()))
            print("\ncompare:", json.dumps({k: cmp.get(k) for k in ("verdict", "summary", "pValue", "test", "a", "b")},
                                           default=str)[:1500])
        for r, rid in ids.items():
            _, d = call(api, tok, "GET", f"/v1/runs/{rid}")
            print(f"\n== {r} {rid} {d.get('status')} {d.get('failureReason') or ''}")
            print(json.dumps({k: d.get(k) for k in ("metrics",)}, default=str)[:600])
            for e in d.get("episodes", []):
                print("  ", json.dumps({k: e.get(k) for k in ("id", "success", "verdict", "waypointsReached", "durationS",
                                                               "collisions", "falls", "failureReason")}, default=str)[:300])
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
        print("deleted test user")
    return 0


def parse_variant(spec: str) -> dict:
    """robot[:model][@controller][+K=V[,K=V]][=label]; ``+`` params are this variant's own run parameters (e.g. a
    randomisation level per variant: ``so101:m@smolvla+RANDOMISATION=0.5=half``)."""
    own: dict = {}
    if "+" in spec:
        spec, _, rest = spec.partition("+")
        # K=V[,K=V...] then an optional =label: one "=" per pair, one more before a label
        kv, label_tail = rest, ""
        if rest.count("=") > rest.count(",") + 1:
            kv, _, label_tail = rest.rpartition("=")
        for p in kv.split(","):
            k, _, val = p.partition("=")
            own[k] = val
        spec = spec + (f"={label_tail}" if label_tail else "")
    spec, _, label = spec.partition("=")
    spec, _, ctl = spec.partition("@")
    robot, _, model = spec.partition(":")
    v = {"robot": robot}
    if model:
        v["model"] = model
    if ctl:
        v["controller"] = ctl
    if label:
        v["label"] = label
    if own:
        v["params"] = own
    return v


def suite(a, api: str, sign_in, tok: str) -> int:
    body = {"scene": a.scene, "task": a.task, "controller": a.controller, "episodes": a.episodes, "seed": a.seed,
            "name": a.name or f"suite {' vs '.join(a.robots)}", "variants": [parse_variant(s) for s in a.robots]}
    if a.param:                      # the same run parameters for every variant (e.g. REPLAY_DATASET: same starts)
        for v in body["variants"]:
            v["params"] = {**dict(p.split("=", 1) for p in a.param), **(v.get("params") or {})}
    code, s = call(api, tok, "POST", "/v1/suites", body)
    print("POST /v1/suites:", code, json.dumps(s, default=str)[:800])
    if code != 202:
        return 1
    sid, signed_in, last = s["suiteId"], time.time(), {}
    deadline = time.time() + a.timeout_min * 60
    while time.time() < deadline:
        if time.time() - signed_in > 45 * 60:
            tok, signed_in = sign_in(), time.time()
        _, s = call(api, tok, "GET", f"/v1/suites/{sid}")
        for r in s.get("runs", []):
            m = r.get("metrics") or {}
            st = (r.get("status"), m.get("done"))
            if st != last.get(r["label"]):
                print(time.strftime("%H:%M:%S"), r["label"], r.get("status"), f"{m.get('done')}/{m.get('total')}",
                      f"success {m.get('successes')}", flush=True)
                last[r["label"]] = st
        if s.get("status") == "done":
            break
        time.sleep(60)
    print("\nsuite", sid, s.get("status"), "cost", s.get("costUsd"))
    for r in s.get("runs", []):
        print(" ", r["label"], r["runId"], r.get("status"), json.dumps(r.get("metrics"), default=str))
    for p in s.get("pairs", []):
        print("  pair", json.dumps(p, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
