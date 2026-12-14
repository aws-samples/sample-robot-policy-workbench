#!/usr/bin/env python3
"""Add a GPU region to the platform: what SageMaker jobs need there (idempotent; re-run to update).

The home region (where the CDK stacks live) keeps the API, the data bucket and the images. A second region gets:

  * ECR: the registry's replication rule copies every ``robots-sim/*`` image pushed in the home region (done once, here);
  * S3: a regional bucket for the job's own channels (code, output) and the dev bench;
  * IAM: a SageMaker execution role for the region (the home role's trust names the home region only), with the home role's
    permissions, the regional bucket, and the regional ECR and log group;
  * SSM: ``/robots-sim/training/config`` and the image parameters in the region, so ``dev_job.py`` and the API read the region
    like the home one.

    export AWS_PROFILE=<profile> ROBOTS_SIM_REGION=<home region>
    python infrastructure/scripts/add_region.py <gpu region>                 # create or update
    python infrastructure/scripts/add_region.py <gpu region> --check         # report what exists
    python infrastructure/scripts/add_region.py <gpu region> --sync-images   # point the image parameters at the replicas

Then add the region to the CDK context ``gpuRegions`` (``infrastructure/cdk/cdk.context.json``, not under version control) and
deploy RobotsSimTraining.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import boto3

HOME = os.environ.get("ROBOTS_SIM_REGION") or boto3.Session().region_name   # the platform's home region
CONFIG_PARAM = "/robots-sim/training/config"
IMAGE_KEYS = ("imageParam", "rlImageParam", "simvlaImageParam")
REPLICATED = ("robots-sim/rl", "robots-sim/train", "robots-sim/simvla")
TAGS = [{"Key": "project", "Value": "robots-sim"}]


def home_config(ssm) -> dict:
    return json.loads(ssm.get_parameter(Name=CONFIG_PARAM)["Parameter"]["Value"])


def ensure_replication(ecr_home, region: str, account: str) -> None:
    cur = ecr_home.describe_registry()["replicationConfiguration"]["rules"]
    dest = {"region": region, "registryId": account}
    for rule in cur:
        if dest in rule["destinations"] and any(f["filter"] == "robots-sim/" for f in rule["repositoryFilters"]):
            return
    rules = [dict(r) for r in cur]
    rules.append({"destinations": [dest], "repositoryFilters": [{"filter": "robots-sim/", "filterType": "PREFIX_MATCH"}]})
    ecr_home.put_replication_configuration(replicationConfiguration={"rules": rules[:10]})
    print(f"replication rule robots-sim/* -> {region}")


def ensure_bucket(s3, name: str, region: str) -> None:
    try:
        s3.head_bucket(Bucket=name)
        return
    except Exception:  # noqa: BLE001 - absent
        pass
    s3.create_bucket(Bucket=name, CreateBucketConfiguration={"LocationConstraint": region})
    s3.put_public_access_block(Bucket=name, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    s3.put_bucket_encryption(Bucket=name, ServerSideEncryptionConfiguration={
        "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
    s3.put_bucket_lifecycle_configuration(Bucket=name, LifecycleConfiguration={"Rules": [
        {"ID": "dev-30d", "Status": "Enabled", "Filter": {"Prefix": "dev/"}, "Expiration": {"Days": 30}}]})
    s3.put_bucket_tagging(Bucket=name, Tagging={"TagSet": TAGS})
    print(f"bucket {name}")


def regional_policy(iam, home_role: str, home_bucket: str, bucket: str, region: str, account: str) -> dict:
    """The home role's inline policy with the region swapped, plus access to the regional bucket."""
    name = iam.list_role_policies(RoleName=home_role)["PolicyNames"][0]
    doc = iam.get_role_policy(RoleName=home_role, PolicyName=name)["PolicyDocument"]
    text = json.dumps(doc).replace(f":{HOME}:", f":{region}:")
    doc = json.loads(text)
    doc["Statement"] += [
        {"Effect": "Allow", "Action": ["s3:GetObject*", "s3:PutObject", "s3:AbortMultipartUpload", "s3:DeleteObject"],
         "Resource": f"arn:aws:s3:::{bucket}/*", "Sid": "RegionalBucketObjects"},
        {"Effect": "Allow", "Action": ["s3:ListBucket", "s3:GetBucketLocation"], "Resource": f"arn:aws:s3:::{bucket}",
         "Sid": "RegionalBucketList"}]
    return doc


def ensure_role(iam, name: str, region: str, account: str, policy: dict) -> str:
    trust = {"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole",
        "Condition": {"StringEquals": {"aws:SourceAccount": account},
                      "ArnLike": {"aws:SourceArn": f"arn:aws:sagemaker:{region}:{account}:*"}}}]}
    try:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
        iam.update_assume_role_policy(RoleName=name, PolicyDocument=json.dumps(trust))
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust), Tags=TAGS,
                              Description=f"robots-sim SageMaker execution role for {region}")["Role"]["Arn"]
        print(f"role {name}")
    iam.put_role_policy(RoleName=name, PolicyName="TrainingRegional", PolicyDocument=json.dumps(policy))
    return arn


def home_image(ssm_home, param: str) -> str | None:
    try:
        return ssm_home.get_parameter(Name=param)["Parameter"]["Value"]
    except Exception:  # noqa: BLE001 - that image has not been built
        return None


def ensure_event_forwarding(sess, account: str, region: str, home: str) -> None:
    """Training job state changes in the region go to the home region's default event bus, where the platform's rule
    (RobotsSimTraining, ``TrainingJobStateChange``) hands them to the watcher Lambda: the jobs' state is then pushed, not only polled."""
    iam, events = sess.client("iam"), sess.client("events")
    name = f"RobotsSimEventForward-{region}"
    bus = f"arn:aws:events:{home}:{account}:event-bus/default"
    trust = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Principal": {"Service": "events.amazonaws.com"},
                                                     "Action": "sts:AssumeRole"}]}
    try:
        arn = iam.get_role(RoleName=name)["Role"]["Arn"]
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(RoleName=name, AssumeRolePolicyDocument=json.dumps(trust), Tags=TAGS)["Role"]["Arn"]
    iam.put_role_policy(RoleName=name, PolicyName="PutEventsToHome", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "events:PutEvents", "Resource": bus}]}))
    events.put_rule(Name="robots-sim-training-events", State="ENABLED", Tags=TAGS,
                    Description="robots-sim training job state changes -> the home region's event bus",
                    EventPattern=json.dumps({"source": ["aws.sagemaker"], "detail-type": ["SageMaker Training Job State Change"],
                                             "detail": {"TrainingJobName": [{"prefix": "rs-"}]}}))
    events.put_targets(Rule="robots-sim-training-events", Targets=[{"Id": "home-bus", "Arn": bus, "RoleArn": arn}])
    print(f"event forwarding {region} -> {home}")


def usable_types(sess, types: list[str]) -> list[str]:
    """The instance types with a training quota of at least 1 in the region (a type without one fails at CreateTrainingJob)."""
    sq = sess.client("service-quotas")
    have: dict[str, float] = {}
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        for q in page["Quotas"]:
            if q["QuotaName"].endswith(" for training job usage"):
                have[q["QuotaName"].split(" ")[0]] = q["Value"]
    return [t for t in types if have.get(t, 0) >= 1]


def image_in_region(ecr_region, account: str, region: str, home_uri: str | None) -> str | None:
    """The replica of a digest-pinned home image URI, or None until replicated."""
    if not home_uri or "@sha256:" not in home_uri:
        return None
    repo, _, digest = home_uri.split("/", 1)[1].partition("@")
    try:
        ecr_region.describe_images(repositoryName=repo, imageIds=[{"imageDigest": digest}])
    except Exception:  # noqa: BLE001 - repository or image not replicated yet
        return None
    return f"{account}.dkr.ecr.{region}.amazonaws.com/{repo}@{digest}"


def sync_images(ssm_home, ssm_reg, ecr_reg, account: str, region: str, cfg: dict) -> dict:
    out = {}
    for key in IMAGE_KEYS:
        param = cfg.get(key)
        if not param:
            continue
        uri = image_in_region(ecr_reg, account, region, home_image(ssm_home, param))
        out[key] = uri
        if uri:
            ssm_reg.put_parameter(Name=param, Type="String", Overwrite=True, Value=uri)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("region")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sync-images", action="store_true", help="only (re)point the regional image parameters")
    a = ap.parse_args()
    region = a.region
    sess_home, sess = boto3.Session(region_name=HOME), boto3.Session(region_name=region)
    account = sess.client("sts").get_caller_identity()["Account"]
    ssm_home, ssm = sess_home.client("ssm"), sess.client("ssm")
    cfg = home_config(ssm_home)
    bucket = f"robots-sim-training-{account}-{region}"
    role = f"RobotsSimTrainingRegional-{region}"
    if a.check:
        for what, fn in (("bucket", lambda: sess.client("s3").head_bucket(Bucket=bucket)),
                         ("role", lambda: sess.client("iam").get_role(RoleName=role)),
                         ("config", lambda: ssm.get_parameter(Name=CONFIG_PARAM))):
            try:
                fn()
                print(f"{what}: yes")
            except Exception as e:  # noqa: BLE001
                print(f"{what}: no ({type(e).__name__})")
        ecr = sess.client("ecr")
        print("images:", {k: bool(image_in_region(ecr, account, region, home_image(ssm_home, cfg[k])))
                          for k in IMAGE_KEYS if cfg.get(k)})
        return 0
    if not a.sync_images:
        ensure_replication(sess_home.client("ecr"), region, account)
        ensure_bucket(sess.client("s3"), bucket, region)
        iam = sess.client("iam")
        home_role = cfg["roleArn"].split("/")[-1]
        arn = ensure_role(iam, role, region, account, regional_policy(iam, home_role, cfg["bucket"], bucket, region, account))
        new = {**cfg, "roleArn": arn, "bucket": bucket, "homeBucket": cfg["bucket"], "homeRegion": HOME, "region": region,
               "repository": f"{account}.dkr.ecr.{region}.amazonaws.com/robots-sim/train",
               "instanceTypes": usable_types(sess, cfg.get("instanceTypes") or []), "regions": []}
        ssm.put_parameter(Name=CONFIG_PARAM, Type="String", Overwrite=True, Value=json.dumps(new))
        print(f"config {CONFIG_PARAM} in {region}")
        ensure_event_forwarding(sess, account, region, HOME)
    imgs = sync_images(ssm_home, ssm, sess.client("ecr"), account, region, cfg)
    for k, v in imgs.items():
        print(f"{k}: {v or 'not replicated yet'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
