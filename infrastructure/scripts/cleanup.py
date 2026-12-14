#!/usr/bin/env python3
"""Delete throw-away training jobs and runs through the API, and report what the bucket stores (design §8).

    cleanup.py --trainings 'm1_*' 'm2_*' 'rltest_*'           # dry run: lists what would go
    cleanup.py --trainings 'm1_*' --runs 'compare *' --yes    # deletes (checkpoints, outputs, models, run artefacts)
    cleanup.py --report                                       # storage per top-level prefix and its monthly cost

Trainings are matched on their model name, runs on their name (shell-style patterns). Only finished ones are deleted
(the API refuses active ones). Datasets are never deleted here. Signs in as a throw-away Cognito user (deleted at the end),
like the other scripts.
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import secrets
import string
import sys

import boto3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from smoke_test_api import call  # noqa: E402

S3_STANDARD_GB_MONTH = 0.024          # S3 Standard list price, first 50 TB (one region's; others differ slightly)


def report(bucket: str, region: str) -> None:
    s3 = boto3.client("s3", region_name=region)
    sizes: dict[str, int] = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents", []):
            top = o["Key"].split("/", 2)
            key = "/".join(top[:2]) if top[0] in ("training", "datasets", "runs") else top[0]
            sizes[key.split("/")[0] if top[0] == "runs" else key] = sizes.get(key, 0) + o["Size"]
    total = sum(sizes.values())
    for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])[:25]:
        print(f"{v / 1e9:8.2f} GB  {k}")
    print(f"{total / 1e9:8.2f} GB total, about ${total / 1e9 * S3_STANDARD_GB_MONTH:.2f} per month (S3 Standard list price)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION"))
    ap.add_argument("--trainings", nargs="*", default=[], help="model-name patterns")
    ap.add_argument("--runs", nargs="*", default=[], help="run-name patterns")
    ap.add_argument("--yes", action="store_true", help="delete (default: dry run)")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    if a.report:
        report(next(v for k, v in out.items() if k.startswith("DataBucket")), a.region)
        if not (a.trainings or a.runs):
            return 0
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"cleanup-{secrets.token_hex(4)}@example.invalid"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                          UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api = out["ApiUrl"]
        n = 0
        if a.trainings:
            _, ts = call(api, tok, "GET", "/v1/trainings?limit=200")
            for t in ts.get("items", []):
                name = t.get("modelName") or ""
                if not any(fnmatch.fnmatch(name, p) for p in a.trainings):
                    continue
                if t.get("status") not in ("succeeded", "failed", "cancelled"):
                    print(f"skip   training {t['trainingId']} {name}: {t.get('status')}")
                    continue
                if a.yes:
                    code, r = call(api, tok, "DELETE", f"/v1/trainings/{t['trainingId']}")
                    print(f"delete training {t['trainingId']} {name}: {code} {r.get('objects', r.get('error', ''))} objects")
                else:
                    print(f"would delete training {t['trainingId']} {name} ({t.get('status')}, ${(t.get('cost') or {}).get('usd')})")
                n += 1
        if a.runs:
            _, rs = call(api, tok, "GET", "/v1/runs?limit=200")
            for r in rs.get("items", []):
                name = r.get("name") or ""
                if not any(fnmatch.fnmatch(name, p) for p in a.runs):
                    continue
                if r.get("status") not in ("succeeded", "failed", "cancelled"):
                    print(f"skip   run {r['runId']} {name}: {r.get('status')}")
                    continue
                if a.yes:
                    code, d = call(api, tok, "DELETE", f"/v1/runs/{r['runId']}")
                    print(f"delete run {r['runId']} {name}: {code}")
                else:
                    print(f"would delete run {r['runId']} {name} ({r.get('status')})")
                n += 1
        print(f"{n} item(s) {'deleted' if a.yes else 'matched (dry run; pass --yes to delete)'}")
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
    return 0


if __name__ == "__main__":
    sys.exit(main())
