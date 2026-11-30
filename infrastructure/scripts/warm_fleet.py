#!/usr/bin/env python3
"""Keep a GPU fleet instance warm for a demo, and let the fleet scale back to zero afterwards (design §8).

    warm_fleet.py up      # one instance running and registered with ECS (about 5 min from cold); runs start in ~1-2 min
    warm_fleet.py down    # back to scale-from-zero (the instance stops when the capacity provider scales in)
    warm_fleet.py status

Sets the simulation ASG's minimum (and desired) capacity outside CloudFormation: a later ``cdk deploy RobotsSimFleet``
puts the deployed minimum back (0, or ``-c minInstances=1`` for a permanent warm instance). A warm g4dn.2xlarge costs
about $0.88 per hour (pricing.py) whether or not it runs anything. The first run on a fresh instance still pulls the
images (2-3 min); a second run on the same instance starts in about a minute.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import boto3


def fleet_config(region: str) -> dict:
    ssm = boto3.client("ssm", region_name=region)
    names = [p["Name"] for p in ssm.describe_parameters(ParameterFilters=[
        {"Key": "Name", "Option": "BeginsWith", "Values": ["/robots-sim/fleet"]}])["Parameters"]]
    for n in names:
        doc = json.loads(ssm.get_parameter(Name=n)["Parameter"]["Value"])
        if doc.get("asgName"):
            return doc
    raise SystemExit("no fleet config with asgName under /robots-sim/fleet* (deploy RobotsSimFleet)")


def status(asg_client, ecs, cfg: dict) -> dict:
    g = asg_client.describe_auto_scaling_groups(AutoScalingGroupNames=[cfg["asgName"]])["AutoScalingGroups"][0]
    cis = ecs.list_container_instances(cluster=cfg["cluster"]).get("containerInstanceArns", [])
    inst = [{"id": i["InstanceId"], "type": i.get("InstanceType"), "state": i["LifecycleState"]} for i in g["Instances"]]
    return {"min": g["MinSize"], "desired": g["DesiredCapacity"], "max": g["MaxSize"], "instances": inst,
            "registeredWithEcs": len(cis)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["up", "down", "status"])
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--timeout-min", type=int, default=15)
    a = ap.parse_args()
    cfg = fleet_config(a.region)
    asg, ecs = boto3.client("autoscaling", region_name=a.region), boto3.client("ecs", region_name=a.region)
    if a.action == "up":
        asg.update_auto_scaling_group(AutoScalingGroupName=cfg["asgName"], MinSize=1,
                                      DesiredCapacity=max(1, status(asg, ecs, cfg)["desired"]))
        t0 = time.time()
        while time.time() - t0 < a.timeout_min * 60:
            s = status(asg, ecs, cfg)
            print(time.strftime("%H:%M:%S"), json.dumps(s), flush=True)
            if s["registeredWithEcs"] >= 1:
                print("warm: an instance is registered with the cluster")
                return 0
            time.sleep(30)
        print("timed out waiting for an instance (EC2 capacity? see the ASG's activities)")
        return 1
    if a.action == "down":
        asg.update_auto_scaling_group(AutoScalingGroupName=cfg["asgName"], MinSize=0)
        print("minimum back to 0: the capacity provider scales the instance in when no task needs it")
    print(json.dumps(status(asg, ecs, cfg), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
