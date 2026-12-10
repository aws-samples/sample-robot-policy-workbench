#!/usr/bin/env python3
"""Stamp ``scope: isolated`` on the items that automated clients created before the API recorded it (api isolation.py).

An item (a run, suite, dataset, imported model or training job, and a pushed component's ``_provenance.json``) is isolated when its
creator is in the Cognito group ``automation`` now, or was: the users an autoresearch project creates are named with the
extension's prefix (``ar-``, integrations/autoresearch/extension.template.json) and are deleted with their project, so the prefix
also covers deleted ones. Without ``--apply`` it only reports what it would change.

    AWS_PROFILE=robots python infrastructure/scripts/backfill_item_scope.py [--apply]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "api"), str(ROOT / "contracts")]
TEMPLATE = ROOT / "integrations" / "autoresearch" / "extension.template.json"



def scoped_items() -> tuple[str, ...]:
    """The sort keys of the records that carry an owner: run headers, suites, datasets, imported models, training jobs."""
    from robots_sim_contracts.dataset import DATASET_ITEM
    from robots_sim_contracts.hub_model import MODEL_ITEM
    from robots_sim_contracts.training import TRAINING_ITEM

    return ("#run", "#suite", DATASET_ITEM, MODEL_ITEM, TRAINING_ITEM)       # runs.HEADER and suites.SUITE_ITEM: "#run", "#suite"


def isolated_users(cognito, pool: str) -> set[str]:
    out, kw = set(), {"UserPoolId": pool, "GroupName": "automation"}
    while True:
        page = cognito.list_users_in_group(**kw)
        out |= {u["Username"] for u in page.get("Users", [])}
        if not page.get("NextToken"):
            return out
        kw["NextToken"] = page["NextToken"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION") or "eu-west-2")
    a = ap.parse_args()
    import boto3

    s = boto3.Session(region_name=a.region)
    outs = {o["OutputKey"]: o["OutputValue"] for o in
            s.client("cloudformation").describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    pool, bucket, table = outs["UserPoolId"], outs["DataBucketName"], outs["RunsTableName"]
    prefix = json.loads(TEMPLATE.read_text())["provider"]["username_prefix"]
    members = isolated_users(s.client("cognito-idp"), pool)

    def isolated(user: str | None) -> bool:
        return bool(user) and (user in members or user.startswith(prefix))

    scoped = scoped_items()
    ddb = s.resource("dynamodb").Table(table)
    todo, kw = [], {}
    while True:
        page = ddb.scan(**kw)
        for it in page.get("Items", []):
            if it.get("itemId") in scoped and it.get("scope") != "isolated" and isolated(it.get("createdBy")):
                todo.append((it["runId"], it["itemId"], it.get("createdBy")))
        if not page.get("LastEvaluatedKey"):
            break
        kw["ExclusiveStartKey"] = page["LastEvaluatedKey"]
    s3 = s.client("s3")
    bundles = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="sources/", Delimiter="/"):
        for p in page.get("CommonPrefixes", []):
            key = p["Prefix"] + "_provenance.json"
            try:
                prov = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
            except Exception:  # noqa: BLE001 - an incomplete bundle has none
                continue
            if prov.get("scope") != "isolated" and isolated(prov.get("pushedBy")):
                bundles.append((key, prov))
    print(f"{len(members)} users in the automation group; prefix {prefix!r}")
    print(f"{len(todo)} items and {len(bundles)} component bundles to stamp")
    for run_id, item_id, who in todo:
        print(f"  {item_id:10s} {run_id:45s} {who}")
    for key, prov in bundles:
        print(f"  bundle     {key:45s} {prov.get('pushedBy')}")
    if not a.apply:
        print("dry run: nothing changed (--apply to stamp them)")
        return 0
    for run_id, item_id, _ in todo:
        ddb.update_item(Key={"runId": run_id, "itemId": item_id}, UpdateExpression="SET #s = :s",
                        ExpressionAttributeNames={"#s": "scope"}, ExpressionAttributeValues={":s": "isolated"})
    for key, prov in bundles:
        s3.put_object(Bucket=bucket, Key=key, Body=json.dumps({**prov, "scope": "isolated"}).encode(),
                      ContentType="application/json")
    print(f"stamped {len(todo)} items and {len(bundles)} bundles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
