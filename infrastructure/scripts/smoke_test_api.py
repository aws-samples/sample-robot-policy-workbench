#!/usr/bin/env python3
"""End-to-end smoke test of a deployment: a throw-away Cognito user signs in exactly as the web app does
(USER_PASSWORD_AUTH), then exercises the catalog and run APIs; the user is deleted afterwards.

    smoke_test_api.py [--stack RobotsSimPlatform] [--region eu-west-2] [--start-run [--robot R] [--controller C] [--episodes N]]
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import sys
import urllib.error
import urllib.request

import boto3


def call(api: str, token: str | None, method: str, path: str, body=None):
    req = urllib.request.Request(api + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310 - our own API
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--start-run", action="store_true", help="also POST a run (launches a GPU task if the fleet is live)")
    ap.add_argument("--robot", default="rover")
    ap.add_argument("--controller", default="nav2_waypoints")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--scene", default="warehouse_demo")
    ap.add_argument("--task", default="waypoint_nav")
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"smoke-{secrets.token_hex(4)}@example.invalid"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                          UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
    ok = True
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api = out["ApiUrl"]
        checks = []
        code, _ = call(api, None, "GET", "/v1/catalog")
        checks.append(("anonymous request rejected", code == 401, code))
        code, me = call(api, tok, "GET", "/v1/me")
        checks.append(("signed-in /v1/me", code == 200, me))
        code, cat = call(api, tok, "GET", "/v1/catalog")
        checks.append(("catalog", code == 200 and len(cat["robots"]) >= 2,
                       {k: [i["name"] for i in v] for k, v in (cat or {}).items()} if code == 200 else cat))
        if code == 200:
            r = {x["name"]: x["control_stacks"] for x in cat["robots"]}
            checks.append(("robot control stacks", all(r.values()), r))
        code, prev = call(api, tok, "GET", "/v1/catalog/scenes/warehouse_demo/preview")
        checks.append(("scene preview URL", code == 200 and prev["url"].startswith("https://"), code))
        code, bad = call(api, tok, "POST", "/v1/runs", {"robot": "rover", "scene": "warehouse_demo", "task": "waypoint_nav",
                                                       "controller": "no_such_stack", "episodes": 1})
        checks.append(("invalid run rejected", code == 400, bad))
        if a.start_run:
            code, run = call(api, tok, "POST", "/v1/runs", {"robot": a.robot, "scene": a.scene, "task": a.task,
                                                           "controller": a.controller, "episodes": a.episodes,
                                                           "name": "smoke test"})
            checks.append(("run accepted", code == 202, {k: run.get(k) for k in ("runId", "status", "mode", "failureReason")}))
        code, runs = call(api, tok, "GET", "/v1/runs")
        checks.append(("list runs", code == 200, len(runs.get("items", [])) if code == 200 else runs))
        for name, passed, detail in checks:
            ok &= passed
            print(f"{'PASS' if passed else 'FAIL'}  {name}: {json.dumps(detail, default=str)[:300]}")
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
        print(f"deleted test user {user}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
