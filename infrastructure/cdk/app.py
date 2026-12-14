#!/usr/bin/env python3
"""robots-sim CDK app.

    cd infrastructure/cdk && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
    (cd ../../web && npm ci && npm run build)
    cdk deploy RobotsSimPlatform -c account=<id> -c region=<region>
    cdk deploy RobotsSimFleet    -c account=<id> -c region=<region>   # GPU fleet; the AMI build takes ~30 min

Deployment settings are CDK context, never in version control: ``-c key=value`` or ``cdk.context.json`` (git-ignored): ``region``,
``account``, ``gpuRegions`` (comma-separated, after infrastructure/scripts/add_region.py), ``trainingNotOffered`` (comma-separated
instance-type prefixes SageMaker training does not offer in the region, e.g. ``ml.g6e.``), ``trainingInstanceTypes``, ...
    infrastructure/scripts/build_images.sh                               # build + push the images in-account
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import aws_cdk as cdk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stacks.fleet_stack import FleetStack  # noqa: E402
from stacks.platform_stack import PlatformStack  # noqa: E402
from stacks.training_stack import TrainingStack  # noqa: E402
from solution import UserAgentAspect, description  # noqa: E402

app = cdk.App()
region = app.node.try_get_context("region") or os.environ.get("CDK_DEFAULT_REGION")
if not region:
    sys.exit("no region: -c region=<region>, cdk.context.json, or the profile's default region")
account = app.node.try_get_context("account") or os.environ.get("CDK_DEFAULT_ACCOUNT")
env = cdk.Environment(account=account, region=region)
retain = str(app.node.try_get_context("retainData") or "true").lower() == "true"
# smallest single-GPU instance that passes Isaac Sim's requirements (32 GB RAM) first; the rest are capacity fallbacks
instance_types = (app.node.try_get_context("instanceTypes") or "g4dn.2xlarge,g6.2xlarge,g5.2xlarge,g4dn.4xlarge").split(",")
max_instances = int(app.node.try_get_context("maxInstances") or 2)
# a warm instance for a demo (min 1) and pinned image tags (the source hash build_images.sh prints) for reproducible runs
# (design §8; design S4/S5). Defaults keep the deployed fleet as it is: scale from zero, ":latest".
min_instances = int(app.node.try_get_context("minInstances") or 0)
image_tag = app.node.try_get_context("imageTag") or "latest"
# pin the GPU AMI's parent (the ECS GPU AMI) to keep the fleet AMI as built; default: the latest recommended one
gpu_parent_ami = app.node.try_get_context("gpuParentAmi") or None
# the control GPU host family (design §3.8): its own single-GPU instances, scaled from zero
control_gpu_types = (app.node.try_get_context("controlGpuInstanceTypes") or "g4dn.xlarge,g6.xlarge,g5.xlarge").split(",")
control_gpu_max = int(app.node.try_get_context("controlGpuMaxInstances") or 2)

platform = PlatformStack(app, "RobotsSimPlatform", env=env, retain_data=retain,
                         description=description())
fleet = FleetStack(app, "RobotsSimFleet", platform=platform, instance_types=instance_types, max_instances=max_instances,
                   min_instances=min_instances, image_tag=image_tag,
                   gpu_parent_ami=gpu_parent_ami, control_gpu_types=control_gpu_types, control_gpu_max=control_gpu_max,
                   env=env, description=description("F", "GPU Fleet"))
fleet.add_dependency(platform)
# model training on SageMaker (design §5.10): independent of the fleet; deploy and destroy it on its own
training_types = app.node.try_get_context("trainingInstanceTypes")
gpu_regions = app.node.try_get_context("gpuRegions")        # GPU regions for RL jobs, set up first by add_region.py
not_offered = app.node.try_get_context("trainingNotOffered") or ""
training = TrainingStack(app, "RobotsSimTraining", platform=platform, env=env,
                         instance_types=training_types.split(",") if training_types else None,
                         gpu_regions=[r for r in gpu_regions.split(",") if r] if gpu_regions else None,
                         not_offered=tuple(p for p in not_offered.split(",") if p),
                         description=description("T", "Model Training"))
training.add_dependency(platform)
cdk.Tags.of(app).add("project", "robots-sim")
cdk.Aspects.of(app).add(UserAgentAspect())   # USER_AGENT_STRING on every Lambda function and ECS container
app.synth()
