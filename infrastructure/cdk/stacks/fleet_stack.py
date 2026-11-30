"""Fleet: the GPU capacity that runs simulations, and everything a run's ECS task needs.

  * AMI          EC2 Image Builder: ECS-optimized AL2023 GPU AMI + NVIDIA driver pinned to the version Isaac Sim
                 was tested on (infrastructure/ami/install_nvidia_driver.sh). Built during `cdk deploy`.
  * images       ECR robots-sim/{sim,control,control-cpu,runner,dataset}; a CodeBuild project builds them in-account from a source
                 zip (infrastructure/scripts/build_images.sh uploads it and starts the build).
  * network      VPC: private subnets for instances and tasks (no public IPs, no ingress), one NAT gateway, S3 +
                 DynamoDB gateway endpoints (ECR image layers are served from S3, so the ~20 GB sim image bypasses NAT).
  * capacity     ECS cluster + ASG of single-GPU instances (prioritised list, 0 -> max), capacity provider with
                 managed scaling: a RunTask on an empty cluster waits in PROVISIONING while an instance starts. A second
                 ASG + capacity provider (robots-sim-control-gpu, g4dn.xlarge first) for GPU control tasks.
  * task         awsvpc (the containers share the task's loopback, design §5.3 T1): init -> sim (1 GPU) + bridge +
                 runner. Ground truth (/trace) is mounted by sim + runner only.
  * control      the run's control stack is its own task (design §3.8), started by the runner: robots-sim-control-cpu
                 (Fargate) or robots-sim-control-gpu (the control GPU provider); its own role and security group.
  * datasets     the LeRobot v3 converter job (design §5.8): a Fargate task on the same cluster (CPU only), started
                 by the API per dataset; reads runs/ + packages/, writes datasets/<id>/, updates its dataset item.
  * live view    one KVS WebRTC signaling channel per concurrent run (the control task publishes as MASTER) and a
                 viewer-only role the API hands to the browser as 15-minute credentials.
  * API wiring   SSM parameter with the fleet config (the platform API reads it at run time: no cross-stack cycle),
                 IAM for the API to run/stop tasks, EventBridge rule -> the platform's stopped-task watcher.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_autoscaling as autoscaling,
    aws_codebuild as codebuild,
    aws_ec2 as ec2,
    aws_ecr as ecr,
    aws_ecs as ecs,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_imagebuilder as imagebuilder,
    aws_kinesisvideo as kinesisvideo,
    aws_lambda as lambda_,
    aws_logs as logs,
    aws_ssm as ssm,
)
from constructs import Construct

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "contracts"))
from robots_sim_contracts.hosts import FAMILIES as HOST_FAMILIES, TASK_FAMILY as CONTROL_TASK_FAMILY

REPO = Path(__file__).resolve().parents[3]
DRIVER_SCRIPT = REPO / "infrastructure" / "ami" / "install_nvidia_driver.sh"
NVIDIA_DRIVER_VERSION = "595.58.03"        # Isaac Sim 6.2.0 tested driver (docs: installation/requirements)
ISAAC_SIM_IMAGE = "nvcr.io/nvidia/isaac-sim:6.2.0"
FLEET_PARAM = "/robots-sim/fleet/config"
IMAGES = ("sim", "control", "control-cpu", "control-mujoco", "runner", "dataset", "bridge")  # control-<t>: images/control --target <t>
# also built for arm64 (native CodeBuild ARM, tagged <tag>-arm64): what an edge device or a robot runs (design §3.8)
ARM64_IMAGES = ("control-cpu", "bridge")
CACHE_DIRS = {"main": "/isaac-sim/.cache", "computecache": "/isaac-sim/.nv/ComputeCache", "kit": "/isaac-sim/kit/cache"}
# plane 1 across the bridge (design §3.8): the robot's DDS domain is 0, the control stack's its own; plane 2 is 77
CONTROL_DOMAIN_ID = 1
BRIDGE_PORT = 7447
CONTROL_PORT = 8082
# policy servers (design §5.9): a run whose model names one (model.yaml server.image) gets it as its own task on the
# control GPU capacity, started by the runner; image name -> ECR repository (built by the training stack)
POLICY_SERVERS = {"simvla": "robots-sim/simvla"}
POLICY_SERVER_PORT = 8000


def _cid(name: str) -> str:
    """A construct / output id for an image name ("control-cpu" -> "ControlCpu")."""
    return "".join(p.title() for p in name.split("-"))


class FleetStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, platform, instance_types: list[str],
                 max_instances: int = 2, min_instances: int = 0, image_tag: str = "latest",
                 gpu_parent_ami: str | None = None, control_gpu_types: list[str] | None = None,
                 control_gpu_max: int = 2, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        control_gpu_types = control_gpu_types or ["g4dn.xlarge", "g6.xlarge", "g5.xlarge"]
        data_bucket, runs_table = platform.data_bucket, platform.runs_table

        # ------------------------------------------------------------------ network
        vpc = ec2.Vpc(
            self, "Vpc", max_azs=3, nat_gateways=1,
            subnet_configuration=[ec2.SubnetConfiguration(name="public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24),
                                  ec2.SubnetConfiguration(name="private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS, cidr_mask=20)],
            gateway_endpoints={"S3": ec2.GatewayVpcEndpointOptions(service=ec2.GatewayVpcEndpointAwsService.S3),
                               "DynamoDB": ec2.GatewayVpcEndpointOptions(service=ec2.GatewayVpcEndpointAwsService.DYNAMODB)},
        )
        vpc.add_flow_log("FlowLogs", traffic_type=ec2.FlowLogTrafficType.REJECT,
                         destination=ec2.FlowLogDestination.to_cloud_watch_logs(
                             logs.LogGroup(self, "FlowLogGroup", retention=logs.RetentionDays.ONE_MONTH,
                                           removal_policy=RemovalPolicy.DESTROY)))
        private = ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS)

        # ------------------------------------------------------------------ images: ECR + in-account CodeBuild
        self.repos = {
            name: ecr.Repository(self, f"Repo{_cid(name)}", repository_name=f"robots-sim/{name}",
                                 image_scan_on_push=name != "sim",          # the 20 GB sim image: Isaac Sim base, nothing to learn
                                 removal_policy=RemovalPolicy.DESTROY, empty_on_delete=True,
                                 lifecycle_rules=[ecr.LifecycleRule(
                                     description="keep the last 5 images (10 with the arm64 builds)",
                                     max_image_count=10 if name in ARM64_IMAGES else 5)])
            for name in IMAGES
        }
        build_role = iam.Role(self, "ImageBuildRole", assumed_by=iam.ServicePrincipal("codebuild.amazonaws.com"))
        for r in self.repos.values():
            r.grant_pull_push(build_role)
        data_bucket.grant_read(build_role, "builds/*")
        build_logs = logs.LogGroup(self, "ImageBuildLogs", retention=logs.RetentionDays.ONE_MONTH, removal_policy=RemovalPolicy.DESTROY)
        registry = f"{self.account}.dkr.ecr.{self.region}.amazonaws.com"
        self.build_project = codebuild.Project(
            self, "ImageBuild", project_name="robots-sim-images", role=build_role,
            description="Build robots-sim/{sim,control,control-cpu,runner,dataset} from the source zip, push to ECR",
            source=codebuild.Source.s3(bucket=data_bucket, path="builds/source.zip"),
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                                                   compute_type=codebuild.ComputeType.LARGE, privileged=True),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=build_logs)),
            environment_variables={"REGISTRY": codebuild.BuildEnvironmentVariable(value=registry),
                                   "IMAGE_TAG": codebuild.BuildEnvironmentVariable(value=image_tag),
                                   "IMAGES": codebuild.BuildEnvironmentVariable(value=" ".join(IMAGES)),
                                   "ISAAC_SIM_IMAGE": codebuild.BuildEnvironmentVariable(value=ISAAC_SIM_IMAGE)},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {"commands": [
                        "aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $REGISTRY",
                        "df -h /",
                    ]},
                    "build": {"commands": [
                        # each image: pull the previous one as cache, build, tag with the source hash and IMAGE_TAG, push
                        "SRC_HASH=$(cat SOURCE_HASH 2>/dev/null || echo manual)",
                        "for img in $IMAGES; do "
                        "  repo=$REGISTRY/robots-sim/$img; docker pull -q $repo:$IMAGE_TAG || true; "
                        "  extra=''; [ \"$img\" = sim ] && extra=\"--build-arg ISAAC_SIM_IMAGE=$ISAAC_SIM_IMAGE\"; "
                        # control-<target>: that target of images/control/Dockerfile (robots-sim/control-cpu, -mujoco)
                        "  dir=$img; case $img in control-*) dir=control; extra=\"--target ${img#control-} --cache-from $REGISTRY/robots-sim/control:$IMAGE_TAG\";; esac; "
                        # the control image's kvs builder stage is not in the pushed image: it is pushed as its own
                        # cache tag, and every image carries BuildKit's inline cache, so a code-only change rebuilds
                        # nothing but the last layers
                        "  if [ \"$dir\" = control ]; then kc=$REGISTRY/robots-sim/control:kvs-cache; docker pull -q $kc || true; "
                        "    docker build --target kvs --cache-from $kc --build-arg BUILDKIT_INLINE_CACHE=1 -t $kc -f images/control/Dockerfile . "
                        "    && docker push -q $kc; extra=\"$extra --cache-from $kc\"; fi; "
                        "  docker build --build-arg BUILDKIT_INLINE_CACHE=1 --cache-from $repo:$IMAGE_TAG $extra -t $repo:$IMAGE_TAG -t $repo:$SRC_HASH -f images/$dir/Dockerfile . || exit 1; "
                        "  docker push -q $repo:$IMAGE_TAG && docker push -q $repo:$SRC_HASH || exit 1; "
                        "  docker image prune -f >/dev/null; df -h / | tail -1; "
                        "done",
                    ]},
                },
            }),
        )

        # arm64 (design §3.8): the CPU control image and the robot-side bridge, built natively on Graviton and
        # pushed as <tag>-arm64 / <source hash>-arm64 next to the amd64 images. The standalone check
        # (infrastructure/scripts/standalone_check.sh) runs on this project too: an arm64 host with Docker is an edge
        # device stand-in.
        self.arm_build_project = codebuild.Project(
            self, "ImageBuildArm64", project_name="robots-sim-images-arm64", role=build_role,
            description="Build the arm64 robots-sim/{control-cpu,bridge} images; run the standalone check",
            source=codebuild.Source.s3(bucket=data_bucket, path="builds/source.zip"),
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxArmBuildImage.AMAZON_LINUX_2023_STANDARD_4_0,
                                                   compute_type=codebuild.ComputeType.LARGE, privileged=True),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=build_logs)),
            environment_variables={"REGISTRY": codebuild.BuildEnvironmentVariable(value=registry),
                                   "IMAGE_TAG": codebuild.BuildEnvironmentVariable(value=image_tag),
                                   "IMAGES": codebuild.BuildEnvironmentVariable(value=" ".join(ARM64_IMAGES))},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {"commands": [
                        "aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $REGISTRY",
                        "uname -m; docker version --format '{{.Server.Arch}}'",
                    ]},
                    "build": {"commands": [
                        "SRC_HASH=$(cat SOURCE_HASH 2>/dev/null || echo manual)",
                        "for img in $IMAGES; do "
                        "  repo=$REGISTRY/robots-sim/$img; docker pull -q $repo:$IMAGE_TAG-arm64 || true; "
                        "  dir=$img; extra=''; case $img in control-*) dir=control; extra=\"--target ${img#control-}\";; esac; "
                        "  if [ \"$dir\" = control ]; then kc=$REGISTRY/robots-sim/control-cpu:kvs-cache-arm64; docker pull -q $kc || true; "
                        "    docker build --build-arg TARGETARCH=arm64 --target kvs --cache-from $kc --build-arg BUILDKIT_INLINE_CACHE=1 "
                        "      -t $kc -f images/control/Dockerfile . && docker push -q $kc; extra=\"$extra --cache-from $kc\"; fi; "
                        "  docker build --build-arg TARGETARCH=arm64 --build-arg BUILDKIT_INLINE_CACHE=1 --cache-from $repo:$IMAGE_TAG-arm64 $extra "
                        "    -t $repo:$IMAGE_TAG-arm64 -t $repo:$SRC_HASH-arm64 -f images/$dir/Dockerfile . || exit 1; "
                        "  docker push -q $repo:$IMAGE_TAG-arm64 && docker push -q $repo:$SRC_HASH-arm64 || exit 1; "
                        "done",
                    ]},
                },
            }),
        )

        # ------------------------------------------------------------------ asset mirror (model weights, in-account)
        # publish_packages.py uploads infrastructure/scripts/mirror_assets.py and a request (which local: false assets,
        # e.g. model checkpoints, the bucket lacks) to builds/, then starts this project: it downloads each file from
        # its pinned URL, checks the SHA-256 and writes it under packages/ — large files never reach the laptop.
        mirror_role = iam.Role(self, "AssetMirrorRole", assumed_by=iam.ServicePrincipal("codebuild.amazonaws.com"),
                               description="mirror pinned package assets (model weights) into packages/ of the data bucket")
        data_bucket.grant_read(mirror_role, "builds/mirror*")
        data_bucket.grant_read_write(mirror_role, "packages/*")
        mirror_logs = logs.LogGroup(self, "AssetMirrorLogs", retention=logs.RetentionDays.ONE_MONTH,
                                    removal_policy=RemovalPolicy.DESTROY)
        self.mirror_project = codebuild.Project(
            self, "AssetMirror", project_name="robots-sim-mirror", role=mirror_role,
            description="Mirror local: false package assets (model weights) from their pinned URLs into the data bucket",
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                                                   compute_type=codebuild.ComputeType.MEDIUM),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=mirror_logs)),
            environment_variables={"BUCKET": codebuild.BuildEnvironmentVariable(value=data_bucket.bucket_name),
                                   "REQUEST_KEY": codebuild.BuildEnvironmentVariable(value="builds/mirror-request.json")},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {"build": {"commands": [
                    "aws s3 cp --only-show-errors s3://$BUCKET/builds/mirror_assets.py /tmp/mirror_assets.py",
                    "python3 /tmp/mirror_assets.py --bucket $BUCKET --request s3://$BUCKET/$REQUEST_KEY",
                ]}},
            }),
        )

        # ------------------------------------------------------------------ AMI: ECS GPU AMI + pinned NVIDIA driver
        script = DRIVER_SCRIPT.read_text()
        digest = hashlib.sha256((script + NVIDIA_DRIVER_VERSION).encode()).hexdigest()[:8]
        component = imagebuilder.CfnComponent(
            self, "NvidiaDriverComponent", name=f"robots-sim-nvidia-{NVIDIA_DRIVER_VERSION.replace('.', '-')}-{digest}",
            platform="Linux", version="1.0.0",
            description=f"Pin the NVIDIA driver to {NVIDIA_DRIVER_VERSION} on the ECS GPU AMI",
            data=json.dumps({
                "schemaVersion": 1.0,
                "phases": [
                    {"name": "build", "steps": [{
                        "name": "InstallDriver", "action": "ExecuteBash",
                        "inputs": {"commands": [
                            "cat > /tmp/install_nvidia_driver.sh <<'ROBOTS_SIM_EOF'\n" + script + "\nROBOTS_SIM_EOF",
                            f"NVIDIA_DRIVER_VERSION={NVIDIA_DRIVER_VERSION} bash /tmp/install_nvidia_driver.sh",
                        ]}}]},
                    {"name": "validate", "steps": [{
                        "name": "CheckDkms", "action": "ExecuteBash",
                        "inputs": {"commands": [f"dkms status | grep -q 'nvidia.*{NVIDIA_DRIVER_VERSION}.*installed'",
                                                f"rpm -q nvidia-driver-{NVIDIA_DRIVER_VERSION}",
                                                "systemctl is-enabled robots-sim-cdi.service"]}}]},
                ],
            }),
        )
        # the newest ECS GPU AMI, unless pinned (-c gpuParentAmi=ami-...): a new parent AMI replaces the recipe and
        # rebuilds the fleet AMI on the next deploy (the recipe name does not include the parent AMI id)
        parent = gpu_parent_ami or ssm.StringParameter.value_for_string_parameter(
            self, "/aws/service/ecs/optimized-ami/amazon-linux-2023/gpu/recommended/image_id")
        recipe = imagebuilder.CfnImageRecipe(
            self, "GpuAmiRecipe", name=f"robots-sim-ecs-gpu-{digest}", version="1.0.0", parent_image=parent,
            components=[imagebuilder.CfnImageRecipe.ComponentConfigurationProperty(component_arn=component.attr_arn)],
            block_device_mappings=[imagebuilder.CfnImageRecipe.InstanceBlockDeviceMappingProperty(
                device_name="/dev/xvda", ebs=imagebuilder.CfnImageRecipe.EbsInstanceBlockDeviceSpecificationProperty(
                    volume_size=60, volume_type="gp3", delete_on_termination=True, encrypted=True))],
        )
        ib_role = iam.Role(self, "ImageBuilderInstanceRole", assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"),
                           managed_policies=[iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore"),
                                             iam.ManagedPolicy.from_aws_managed_policy_name("EC2InstanceProfileForImageBuilder")])
        ib_profile = iam.CfnInstanceProfile(self, "ImageBuilderInstanceProfile", roles=[ib_role.role_name])
        ib_sg = ec2.SecurityGroup(self, "ImageBuilderSg", vpc=vpc, allow_all_outbound=True,
                                  description="Image Builder build instance: no ingress")
        infra = imagebuilder.CfnInfrastructureConfiguration(
            self, "GpuAmiInfra", name=f"robots-sim-ami-build-{digest}", instance_profile_name=ib_profile.ref,
            # the DKMS module builds without a GPU; a CPU instance avoids GPU capacity shortages at build time
            instance_types=["m6i.2xlarge", "m5.2xlarge", "m6a.2xlarge"],
            subnet_id=vpc.private_subnets[0].subnet_id, security_group_ids=[ib_sg.security_group_id],
            terminate_instance_on_failure=True,
            instance_metadata_options=imagebuilder.CfnInfrastructureConfiguration.InstanceMetadataOptionsProperty(http_tokens="required"),
        )
        infra.add_dependency(ib_profile)
        ami = imagebuilder.CfnImage(
            self, "GpuAmi", image_recipe_arn=recipe.attr_arn, infrastructure_configuration_arn=infra.attr_arn,
            image_tests_configuration=imagebuilder.CfnImage.ImageTestsConfigurationProperty(image_tests_enabled=False),
            enhanced_image_metadata_enabled=True,
        )
        ami_id = ami.attr_image_id
        # the build instance downloads the driver through the NAT gateway: wait for the private route to exist
        ami.node.add_dependency(vpc.private_subnets[0].internet_connectivity_established)

        # ------------------------------------------------------------------ cluster + GPU capacity
        self.cluster = ecs.Cluster(self, "Cluster", vpc=vpc, cluster_name="robots-sim",
                                   container_insights_v2=ecs.ContainerInsights.ENABLED)
        instance_sg = ec2.SecurityGroup(self, "InstanceSg", vpc=vpc, allow_all_outbound=True,
                                        description="GPU fleet instances: no ingress (SSM for debugging)")
        instance_role = iam.Role(self, "InstanceRole", assumed_by=iam.ServicePrincipal("ec2.amazonaws.com"), managed_policies=[
            iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonEC2ContainerServiceforEC2Role"),
            iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSSMManagedInstanceCore")])
        self.repos["sim"].grant_pull(instance_role)
        self.repos["control"].grant_pull(instance_role)
        user_data = ec2.UserData.for_linux()
        sim_uri = f"{self.repos['sim'].repository_uri}:{image_tag}"
        control_uri = f"{self.repos['control'].repository_uri}:{image_tag}"
        user_data.add_commands(
            "set -euxo pipefail",
            f"cat >> /etc/ecs/ecs.config <<'EOF'\nECS_CLUSTER={self.cluster.cluster_name}\nECS_ENABLE_GPU_SUPPORT=true\n"
            "ECS_IMAGE_PULL_INACTIVITY_TIMEOUT=30m\nECS_DISABLE_IMAGE_CLEANUP=true\nECS_CONTAINER_STOP_TIMEOUT=120s\n"
            "ECS_ENABLE_TASK_IAM_ROLE=true\nECS_AWSVPC_BLOCK_IMDS=true\nEOF",
            # Isaac Sim caches (RTX shaders are keyed by GPU + driver + Isaac version): shared by every run on this host
            "mkdir -p " + " ".join(f"/var/robots-sim/cache/{d}" for d in CACHE_DIRS) + " && chown -R 1234:1234 /var/robots-sim",
            f"echo \"driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader || echo none)\" > /var/log/robots-sim-driver.log",
            # nvidia as Docker's default runtime: ECS gives the instance's one GPU to the sim container (gpu_count=1).
            # Containers that do not ask (init, bridge, runner) still get no GPU. (The control stack runs in its own
            # task, design §3.8.)
            "(nvidia-ctk runtime configure --runtime=docker --set-as-default && systemctl restart docker) "
            "> /var/log/robots-sim-nvidia-runtime.log 2>&1 || echo 'nvidia default runtime not set' >> /var/log/robots-sim-nvidia-runtime.log",
            # warm the 20 GB sim image while the agent registers (a task arriving mid-pull shares the layers)
            f"nohup bash -c 'aws ecr get-login-password --region {self.region} | docker login --username AWS --password-stdin "
            f"{self.account}.dkr.ecr.{self.region}.amazonaws.com && docker pull {sim_uri}' "
            "> /var/log/robots-sim-prepull.log 2>&1 &",
            "set +e",
        )
        lt = ec2.LaunchTemplate(
            self, "GpuLaunchTemplate", machine_image=ec2.MachineImage.generic_linux({self.region: ami_id}),
            security_group=instance_sg, role=instance_role, user_data=user_data, require_imdsv2=True,
            http_put_response_hop_limit=2,
            block_devices=[ec2.BlockDevice(device_name="/dev/xvda", volume=ec2.BlockDeviceVolume.ebs(
                200, volume_type=ec2.EbsDeviceVolumeType.GP3, throughput=500, iops=6000, encrypted=True, delete_on_termination=True))],
        )
        asg = autoscaling.AutoScalingGroup(
            self, "GpuAsg", vpc=vpc, vpc_subnets=private, min_capacity=min_instances, max_capacity=max_instances,
            mixed_instances_policy=autoscaling.MixedInstancesPolicy(
                launch_template=lt,
                launch_template_overrides=[autoscaling.LaunchTemplateOverrides(instance_type=ec2.InstanceType(t)) for t in instance_types],
                instances_distribution=autoscaling.InstancesDistribution(
                    on_demand_base_capacity=0, on_demand_percentage_above_base_capacity=100,   # a spot reclaim is a lost run
                    on_demand_allocation_strategy=autoscaling.OnDemandAllocationStrategy.PRIORITIZED)),
            new_instances_protected_from_scale_in=True, cooldown=Duration.minutes(5),
        )
        capacity = ecs.AsgCapacityProvider(
            self, "GpuCapacity", auto_scaling_group=asg, capacity_provider_name="robots-sim-gpu",
            enable_managed_scaling=True, target_capacity_percent=100, enable_managed_termination_protection=True,
            enable_managed_draining=True, instance_warmup_period=600)
        self.cluster.add_asg_capacity_provider(capacity)
        self.cluster.add_default_capacity_provider_strategy(
            [ecs.CapacityProviderStrategy(capacity_provider=capacity.capacity_provider_name, weight=1)])

        # ------------------------------------------------------------------ control GPU capacity (design §3.8)
        # Control tasks of the gpu host family (a VLA stack) get their own single-GPU instances, scaled from zero like
        # the simulation fleet; never the simulator's (the cluster's default strategy is the simulation fleet's, and
        # the runner names this provider explicitly).
        ctl_user_data = ec2.UserData.for_linux()
        ctl_user_data.add_commands(
            "set -euxo pipefail",
            f"cat >> /etc/ecs/ecs.config <<'EOF'\nECS_CLUSTER={self.cluster.cluster_name}\nECS_ENABLE_GPU_SUPPORT=true\n"
            "ECS_IMAGE_PULL_INACTIVITY_TIMEOUT=30m\nECS_DISABLE_IMAGE_CLEANUP=true\nECS_CONTAINER_STOP_TIMEOUT=120s\n"
            "ECS_ENABLE_TASK_IAM_ROLE=true\nECS_AWSVPC_BLOCK_IMDS=true\nEOF",
            # warm the 8.6 GB control image while the agent registers
            f"nohup bash -c 'aws ecr get-login-password --region {self.region} | docker login --username AWS --password-stdin "
            f"{self.account}.dkr.ecr.{self.region}.amazonaws.com && docker pull {control_uri}' "
            "> /var/log/robots-sim-prepull.log 2>&1 &",
            "set +e",
        )
        ctl_lt = ec2.LaunchTemplate(
            self, "ControlGpuLaunchTemplate", machine_image=ec2.MachineImage.generic_linux({self.region: ami_id}),
            security_group=instance_sg, role=instance_role, user_data=ctl_user_data, require_imdsv2=True,
            http_put_response_hop_limit=2,
            block_devices=[ec2.BlockDevice(device_name="/dev/xvda", volume=ec2.BlockDeviceVolume.ebs(
                100, volume_type=ec2.EbsDeviceVolumeType.GP3, throughput=500, iops=6000, encrypted=True,
                delete_on_termination=True))],
        )
        ctl_asg = autoscaling.AutoScalingGroup(
            self, "ControlGpuAsg", vpc=vpc, vpc_subnets=private, min_capacity=0, max_capacity=control_gpu_max,
            mixed_instances_policy=autoscaling.MixedInstancesPolicy(
                launch_template=ctl_lt,
                launch_template_overrides=[autoscaling.LaunchTemplateOverrides(instance_type=ec2.InstanceType(t))
                                           for t in control_gpu_types],
                instances_distribution=autoscaling.InstancesDistribution(
                    on_demand_base_capacity=0, on_demand_percentage_above_base_capacity=100,
                    on_demand_allocation_strategy=autoscaling.OnDemandAllocationStrategy.PRIORITIZED)),
            new_instances_protected_from_scale_in=True, cooldown=Duration.minutes(5),
        )
        ctl_capacity = ecs.AsgCapacityProvider(
            self, "ControlGpuCapacity", auto_scaling_group=ctl_asg, capacity_provider_name="robots-sim-control-gpu",
            enable_managed_scaling=True, target_capacity_percent=100, enable_managed_termination_protection=True,
            enable_managed_draining=True, instance_warmup_period=300)
        self.cluster.add_asg_capacity_provider(ctl_capacity)

        # ------------------------------------------------------------------ the run task
        task_role = iam.Role(self, "TaskRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
                             description="one simulation run (init, sim, bridge, runner): packages in, artefacts out, "
                                         "its run rows, its control task")
        data_bucket.grant_read(task_role, "packages/*")
        # a trained locomotion policy the robot's simulated firmware runs (design §5.11): fetched by the init container
        data_bucket.grant_read(task_role, "training/*/published/*")
        data_bucket.grant_read(task_role, "models/hub/*")             # models imported from the Hub (POST /v1/models)
        # NVIDIA's pretrained policy registered next to ours (<model>_isaaclab, design §5.11)
        data_bucket.grant_read(task_role, "training/*/reference_bundle/*")
        # a dataset's replay file: the runner places the objects where each recorded episode started (design §5.11)
        data_bucket.grant_read(task_role, "datasets/*/dataset/meta/replay.json")
        data_bucket.grant_read_write(task_role, "runs/*")
        task_role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[data_bucket.bucket_arn]))
        runs_table.grant(task_role, "dynamodb:Query", "dynamodb:GetItem", "dynamodb:UpdateItem", "dynamodb:PutItem")
        # the control task (design §3.8): its own role, narrower than this one. It reads packages and models and
        # writes recordings; it never reads runs/ (traces, verdicts) and never touches the runs table.
        control_role = iam.Role(self, "ControlTaskRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
                                description="a run's control stack: packages + models in, its recordings out, Bedrock, "
                                            "its live-view channel")
        data_bucket.grant_read(control_role, "packages/*")
        data_bucket.grant_read(control_role, "sources/*")      # a run's component bundle (contracts/component.py)
        data_bucket.grant_read_write(control_role, "cache/deps/*")   # installed wheels of components (component_source.py)
        # a trained model (design §5.10) is a package directory where its training job published it
        data_bucket.grant_read(control_role, "training/*/published/*")
        data_bucket.grant_read(control_role, "models/hub/*")
        # the replay stack reads a dataset's recorded actions (and nothing else of the dataset)
        data_bucket.grant_read(control_role, "datasets/*/dataset/meta/replay.json")
        # its own recordings and the live still only: never the runner's ground truth (trace, verdict, instances)
        for pattern in ("runs/*/ep-*/*.mp4", "runs/*/ep-*/*.mcap", "runs/*/ep-*/controller.log",
                        "runs/*/ep-*/transcript.jsonl", "runs/*/ep-*/agent_trace.json", "runs/*/ep-*/nav2.log",
                        "runs/*/live/front.jpg"):
            data_bucket.grant_put(control_role, pattern)
        control_role.add_to_policy(iam.PolicyStatement(
            actions=["s3:ListBucket"], resources=[data_bucket.bucket_arn],
            conditions={"StringLike": {"s3:prefix": ["packages/*", "training/*"]}}))
        control_role.add_to_policy(iam.PolicyStatement(
            sid="AgentBedrock", actions=["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
            resources=[f"arn:{self.partition}:bedrock:*::foundation-model/*",
                       f"arn:{self.partition}:bedrock:*:{self.account}:inference-profile/*"]))

        # ------------------------------------------------------------------ live view: one KVS WebRTC channel per concurrent run
        # The API hands a free slot to each run (KVS_CHANNEL); the control container publishes the robot camera to it as
        # MASTER (images/control/robots_sim_control/live_view.py); the web app joins as VIEWER with 15-minute
        # credentials of LiveViewViewerRole. One simulation task per GPU instance -> max_instances slots.
        live_slots = [f"robots-sim-live-{i}" for i in range(max_instances)]
        self.live_channels = {
            name: kinesisvideo.CfnSignalingChannel(self, f"LiveViewSlot{i}", name=name, type="SINGLE_MASTER",
                                                   message_ttl_seconds=60)
            for i, name in enumerate(live_slots)
        }
        channel_arns = {name: ch.attr_arn for name, ch in self.live_channels.items()}
        # kvsplugin describes (and, if missing, creates) a KVS *stream* of the channel's name even with
        # enable-streaming=false. Own those streams here (nothing is ever ingested; retention 0), so no resource
        # outlives the stack and the publisher needs no CreateStream permission.
        for i, name in enumerate(live_slots):
            kinesisvideo.CfnStream(self, f"LiveViewSlotStream{i}", name=name, data_retention_in_hours=0)
        control_role.add_to_policy(iam.PolicyStatement(
            sid="LiveViewPublishAsMaster",
            actions=["kinesisvideo:DescribeSignalingChannel", "kinesisvideo:GetSignalingChannelEndpoint",
                     "kinesisvideo:GetIceServerConfig", "kinesisvideo:ConnectAsMaster"],
            resources=list(channel_arns.values())))
        # kvsplugin reads the stream's metadata even with enable-streaming=false (the streams are owned above)
        control_role.add_to_policy(iam.PolicyStatement(
            sid="LiveViewStreamMetadata",
            actions=["kinesisvideo:DescribeStream", "kinesisvideo:GetDataEndpoint"],
            resources=[f"arn:{self.partition}:kinesisvideo:{self.region}:{self.account}:stream/{n}/*" for n in live_slots]))
        viewer_role = iam.Role(
            self, "LiveViewViewerRole", assumed_by=iam.ArnPrincipal(platform.api_fn.role.role_arn),
            max_session_duration=Duration.hours(1),   # the API requests 15-minute sessions; this is only the ceiling
            description="Browser-facing KVS WebRTC VIEWER session on the robots-sim slot channels; no MASTER actions")
        viewer_role.add_to_policy(iam.PolicyStatement(
            sid="LiveViewConnectAsViewer",
            actions=["kinesisvideo:ConnectAsViewer", "kinesisvideo:DescribeSignalingChannel",
                     "kinesisvideo:GetIceServerConfig", "kinesisvideo:GetSignalingChannelEndpoint"],
            resources=list(channel_arns.values())))
        exec_role = iam.Role(self, "ExecutionRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"), managed_policies=[
            iam.ManagedPolicy.from_aws_managed_policy_name("service-role/AmazonECSTaskExecutionRolePolicy")])
        for r in self.repos.values():
            r.grant_pull(exec_role)
        run_logs = logs.LogGroup(self, "RunLogs", log_group_name="/robots-sim/runs", retention=logs.RetentionDays.ONE_MONTH,
                                 removal_policy=RemovalPolicy.DESTROY)
        task_def = ecs.Ec2TaskDefinition(self, "RunTask", family="robots-sim-run", network_mode=ecs.NetworkMode.AWS_VPC,
                                         task_role=task_role, execution_role=exec_role)
        for v in ("packages", "trace"):
            task_def.add_volume(name=v, docker_volume_configuration=ecs.DockerVolumeConfiguration(scope=ecs.Scope.TASK, driver="local"))
        for d in CACHE_DIRS:
            task_def.add_volume(name=f"isaac-{d}", host=ecs.Host(source_path=f"/var/robots-sim/cache/{d}"))
        # both region variables: the Ubuntu boto3 in the ROS images reads only AWS_DEFAULT_REGION, and the task can't
        # fall back to instance metadata (ECS_AWSVPC_BLOCK_IMDS)
        common = {"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region, "DATA_BUCKET": data_bucket.bucket_name,
                  "RUNS_TABLE": runs_table.table_name,
                  "ROS_DOMAIN_ID": "0", "SIM_CONTROL_DOMAIN_ID": "77", "PACKAGES_DIR": "/packages"}
        img = lambda n: ecs.ContainerImage.from_ecr_repository(self.repos[n], image_tag)  # noqa: E731
        lg = lambda p: ecs.LogDrivers.aws_logs(stream_prefix=p, log_group=run_logs)  # noqa: E731
        mp = lambda c, v, path, ro=False: c.add_mount_points(ecs.MountPoint(container_path=path, source_volume=v, read_only=ro))  # noqa: E731

        init = task_def.add_container("init", image=img("runner"), essential=False, cpu=128, memory_reservation_mib=256,
                                      environment={**common, "RUNNER_MODULE": "robots_sim_runner.fetch"}, logging=lg("init"))
        sim = task_def.add_container(
            "sim", image=img("sim"), essential=True, cpu=4096, memory_reservation_mib=14000, memory_limit_mib=26000,
            gpu_count=1, environment={**common, "SIM_RENDER_EVERY_FRAME": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
                                      "TRACE_DIR": "/trace"},
            linux_parameters=ecs.LinuxParameters(self, "SimLinux", shared_memory_size=4096, init_process_enabled=True),
            logging=lg("sim"), stop_timeout=Duration.seconds(60))
        # ------------------------------------------------------------------ the control tasks (design §3.8)
        # A run's control stack is its own task, started by the runner (control_task.py) on the host family its
        # package asks for (controller.yaml: host; robots_sim_contracts.hosts). It joins the robot's graph only
        # through the bridge pair (Zenoh, TCP 7447 to this task), answers the runner on TCP 8082 (the run's token), and
        # shares no volume, DDS graph or role with the simulation task.
        # (the description is HEAD's: changing it would replace the group under running tasks; the ingress rule below
        # is what the group allows now: the robot-side bridge, from control tasks only)
        task_sg = ec2.SecurityGroup(self, "TaskSg", vpc=vpc, allow_all_outbound=True,
                                    description="simulation tasks: no ingress; the containers talk over the task loopback")
        control_sg = ec2.SecurityGroup(self, "ControlSg", vpc=vpc, allow_all_outbound=True,
                                       description="control tasks: their API from simulation tasks (runner) only")
        task_sg.add_ingress_rule(control_sg, ec2.Port.tcp(BRIDGE_PORT), "plane-1 bridge: control side to robot side")
        control_sg.add_ingress_rule(task_sg, ec2.Port.tcp(CONTROL_PORT), "runner to control API (bearer token)")
        control_env = {"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region, "DATA_BUCKET": data_bucket.bucket_name,
                       "ROS_DOMAIN_ID": str(CONTROL_DOMAIN_ID), "BRIDGE_USER": "robots-sim", "CONTROL_BIND": "0.0.0.0",
                       "CONTROL_PORT": str(CONTROL_PORT), "CONTROL_IDLE_EXIT_S": "900"}
        control_families: dict[str, dict] = {}
        for family, spec in HOST_FAMILIES.items():
            tfam = CONTROL_TASK_FAMILY.format(family=family)
            if not spec["gpu_memory_gb"]:          # cpu (x86-64) and arm64 (Graviton): Fargate
                arm = spec["arch"] == "arm64"
                cid = _cid(family)                 # "Cpu" keeps the existing construct ids
                cdef = ecs.FargateTaskDefinition(
                    self, f"Control{cid}Task", family=tfam, cpu=spec["vcpu"] * 1024, memory_limit_mib=spec["memory_mib"],
                    ephemeral_storage_gib=40, task_role=control_role, execution_role=exec_role,
                    runtime_platform=ecs.RuntimePlatform(
                        cpu_architecture=ecs.CpuArchitecture.ARM64 if arm else ecs.CpuArchitecture.X86_64,
                        operating_system_family=ecs.OperatingSystemFamily.LINUX))
                # arm64 images: the arm64 build project's <tag>-arm64 (design §3.8)
                image = ecs.ContainerImage.from_ecr_repository(self.repos[spec["image"]],
                                                               f"{image_tag}-arm64" if arm else image_tag)
                cdef.add_container("control", image=image, essential=True, environment=control_env,
                                   logging=lg("control"), stop_timeout=Duration.seconds(60),
                                   linux_parameters=ecs.LinuxParameters(self, f"Control{cid}Linux", init_process_enabled=True))
                provider = "FARGATE"
            else:
                cdef = ecs.Ec2TaskDefinition(self, "ControlGpuTask", family=tfam, network_mode=ecs.NetworkMode.AWS_VPC,
                                             task_role=control_role, execution_role=exec_role)
                cdef.add_container("control", image=img(spec["image"]), essential=True, gpu_count=1,
                                   cpu=spec["vcpu"] * 1024 - 512, memory_reservation_mib=8000,
                                   memory_limit_mib=spec["memory_mib"],
                                   environment={**control_env, "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"},
                                   logging=lg("control"), stop_timeout=Duration.seconds(60),
                                   linux_parameters=ecs.LinuxParameters(self, "ControlGpuLinux", init_process_enabled=True))
                provider = ctl_capacity.capacity_provider_name
            control_families[family] = {"taskDefinition": tfam, "capacityProvider": provider, "_def": cdef}
        # the run's policy server: SimVLA's image (training stack's repository) serving the run's model over the openpi
        # protocol on POLICY_SERVER_PORT; it reads the model like a control task does (control role), and only the run's
        # control tasks reach it (the control security group, to itself)
        server_families: dict[str, dict] = {}
        for name, repo_name in POLICY_SERVERS.items():
            tfam = f"robots-sim-policy-{name}"
            sdef = ecs.Ec2TaskDefinition(self, f"PolicyServer{_cid(name)}Task", family=tfam,
                                         network_mode=ecs.NetworkMode.AWS_VPC, task_role=control_role,
                                         execution_role=exec_role)
            sdef.add_container(
                "server", image=ecs.ContainerImage.from_registry(
                    f"{self.account}.dkr.ecr.{self.region}.amazonaws.com/{repo_name}:latest"),
                essential=True, gpu_count=1, cpu=3072, memory_reservation_mib=8000, memory_limit_mib=14000,
                entry_point=["python3", "-m", f"robots_sim_{name}.serve"], command=[],
                environment={"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region,
                             "DATA_BUCKET": data_bucket.bucket_name, "POLICY_SERVER_PORT": str(POLICY_SERVER_PORT),
                             "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"},
                port_mappings=[ecs.PortMapping(container_port=POLICY_SERVER_PORT)], logging=lg("policy"),
                stop_timeout=Duration.seconds(30),
                linux_parameters=ecs.LinuxParameters(self, f"PolicyServer{_cid(name)}Linux", init_process_enabled=True))
            server_families[f"policy-{name}"] = {
                "taskDefinition": tfam, "capacityProvider": ctl_capacity.capacity_provider_name, "container": "server",
                "port": POLICY_SERVER_PORT, "server": True, "forward": ["RUN_ID", "MODEL", "MODEL_PREFIX"]}
        exec_role.add_to_policy(iam.PolicyStatement(
            sid="PullPolicyServerImages",
            actions=["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
            # any robots-sim/* image: a model may name a server image the fleet defines no task for (the runner makes
            # one from the server template, lifecycle.start_policy_server)
            resources=[f"arn:{self.partition}:ecr:{self.region}:{self.account}:repository/robots-sim/*"]))
        control_sg.add_ingress_rule(control_sg, ec2.Port.tcp(POLICY_SERVER_PORT),
                                    "policy server from the run control task")
        control_tasks = {"cluster": self.cluster.cluster_arn, "securityGroups": [control_sg.security_group_id],
                         "subnets": {s.availability_zone: s.subnet_id for s in vpc.private_subnets},
                         "families": {**{k: {kk: vv for kk, vv in v.items() if kk != "_def"} for k, v in control_families.items()},
                                      **server_families},
                         "container": "control", "port": CONTROL_PORT, "bridgePort": BRIDGE_PORT,
                         # the task a server image without a family of its own is run from (its image replaced)
                         "serverTemplate": {**server_families["policy-simvla"], "taskDefinition": "robots-sim-policy-simvla"}}
        # the robot side of the plane-1 bridge, next to the simulator's robot driver: routes the robot's contract
        # between the robot's DDS domain and the control task's bridge (per-run BRIDGE_PASSWORD), on the task's ENI
        bridge = task_def.add_container(
            "bridge", image=img("runner"), essential=True, cpu=128, memory_reservation_mib=256, memory_limit_mib=1024,
            environment={**common, "RUNNER_MODULE": "robots_sim_contracts.bridge", "BRIDGE_SIDE": "robot",
                         "BRIDGE_LISTEN": f"tcp/0.0.0.0:{BRIDGE_PORT}", "BRIDGE_USER": "robots-sim"},
            logging=lg("bridge"), stop_timeout=Duration.seconds(10),
            # the bridge binary would be PID 1 and ignore SIGTERM: an init forwards it
            linux_parameters=ecs.LinuxParameters(self, "BridgeLinux", init_process_enabled=True))
        runner = task_def.add_container(
            "runner", image=img("runner"), essential=True, cpu=512, memory_reservation_mib=512, memory_limit_mib=2048,
            environment={**common, "TRACE_DIR": "/trace", "CONTROL_TASKS": self.to_json_string(control_tasks)},
            logging=lg("runner"), stop_timeout=Duration.seconds(60))
        mp(init, "packages", "/packages"); mp(init, "trace", "/trace")
        mp(sim, "packages", "/packages", True); mp(sim, "trace", "/trace")
        for d, path in CACHE_DIRS.items():
            mp(sim, f"isaac-{d}", path)
        mp(bridge, "packages", "/packages", True)
        mp(runner, "packages", "/packages", True); mp(runner, "trace", "/trace")
        for c in (sim, bridge, runner):
            c.add_container_dependencies(ecs.ContainerDependency(container=init, condition=ecs.ContainerDependencyCondition.SUCCESS))
        # the runner starts, watches and stops its run's control task, and nothing else
        task_role.add_to_policy(iam.PolicyStatement(
            sid="RunControlTask", actions=["ecs:RunTask"],
            resources=[f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{v['taskDefinition']}:*"
                       for v in [*control_families.values(), *server_families.values()]]
                      + [f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/robots-sim-policy-image-*:*"],
            conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}))
        task_role.add_to_policy(iam.PolicyStatement(      # a server image's task definition (control_task.image_family)
            sid="ServerTaskDefinitions", actions=["ecs:DescribeTaskDefinition", "ecs:RegisterTaskDefinition"],
            resources=["*"]))
        task_role.add_to_policy(iam.PolicyStatement(
            sid="WatchControlTask", actions=["ecs:DescribeTasks", "ecs:StopTask"], resources=["*"],
            conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}))
        task_role.add_to_policy(iam.PolicyStatement(
            sid="TagControlTask", actions=["ecs:TagResource"], resources=["*"],
            conditions={"StringEquals": {"ecs:CreateAction": "RunTask"}}))
        task_role.add_to_policy(iam.PolicyStatement(
            sid="PassControlRoles", actions=["iam:PassRole"], resources=[control_role.role_arn, exec_role.role_arn],
            conditions={"StringEquals": {"iam:PassedToService": "ecs-tasks.amazonaws.com"}}))

        # ------------------------------------------------------------------ datasets: LeRobot v3 converter job (Fargate)
        # One task per dataset the API creates (DATASET_ID override). It reads scored episodes (bags, traces, verdicts)
        # and the robot package, writes datasets/<id>/ and updates only dataset items (partition "dataset#...").
        self.cluster.enable_fargate_capacity_providers()
        dataset_role = iam.Role(self, "DatasetTaskRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
                                description="LeRobot datasets: run artefacts + packages in, datasets/ out; Hub checkpoints to models/hub/")
        data_bucket.grant_read(dataset_role, "runs/*")
        data_bucket.grant_read(dataset_role, "packages/*")
        data_bucket.grant_read(dataset_role, "datasets/*")         # the sources of a mixture
        data_bucket.grant_put(dataset_role, "datasets/*")          # writes only: deleting is the API's (and watcher's)
        data_bucket.grant_put(dataset_role, "models/hub/*")        # checkpoints mirrored from the Hub (POST /v1/models)
        dataset_role.add_to_policy(iam.PolicyStatement(
            sid="OwnDatasetItemsOnly", actions=["dynamodb:GetItem", "dynamodb:UpdateItem"], resources=[runs_table.table_arn],
            conditions={"ForAllValues:StringLike": {"dynamodb:LeadingKeys": ["dataset#*", "model#*"]}}))
        dataset_logs = logs.LogGroup(self, "DatasetLogs", log_group_name="/robots-sim/datasets",
                                     retention=logs.RetentionDays.ONE_MONTH, removal_policy=RemovalPolicy.DESTROY)
        dataset_def = ecs.FargateTaskDefinition(
            self, "DatasetTask", family="robots-sim-dataset", cpu=4096, memory_limit_mib=16384,
            ephemeral_storage_gib=100,         # bags are downloaded one at a time; videos are encoded on local disk
            task_role=dataset_role, execution_role=exec_role,
            runtime_platform=ecs.RuntimePlatform(cpu_architecture=ecs.CpuArchitecture.X86_64,
                                                 operating_system_family=ecs.OperatingSystemFamily.LINUX))
        dataset_def.add_container(
            "dataset", image=img("dataset"), essential=True,
            environment={"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region,
                         "DATA_BUCKET": data_bucket.bucket_name, "RUNS_TABLE": runs_table.table_name},
            logging=ecs.LogDrivers.aws_logs(stream_prefix="dataset", log_group=dataset_logs))

        # ------------------------------------------------------------------ the MuJoCo engine (Fargate, no GPU)
        # A run with ENGINE=mujoco is one task of the control-mujoco image (MuJoCo, strands-robots, CPU PyTorch and
        # LeRobot in /opt/vla; OSMesa) that runs the run's episodes and updates the run's items itself
        # (robots_sim_control.mujoco_engine). A run of a LeRobot model infers on the control GPU capacity (the GPU task
        # below), or with ENGINE_HOST=cpu in a larger Fargate task (RunTask override).
        engine_role = iam.Role(self, "MujocoEngineRole", assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
                               description="MuJoCo engine run: packages, components and models in, the run's items out")
        for pattern in ("packages/*", "sources/*", "cache/deps/*", "training/*/published/*", "models/hub/*", "runs/*"):
            data_bucket.grant_read(engine_role, pattern)
        data_bucket.grant_put(engine_role, "cache/deps/*")
        data_bucket.grant_put(engine_role, "runs/*")
        engine_role.add_to_policy(iam.PolicyStatement(
            sid="RunItems", actions=["dynamodb:GetItem", "dynamodb:UpdateItem"], resources=[runs_table.table_arn]))
        engine_def = ecs.FargateTaskDefinition(
            self, "MujocoEngineTask", family="robots-sim-mujoco", cpu=2048, memory_limit_mib=8192,
            ephemeral_storage_gib=30, task_role=engine_role, execution_role=exec_role,
            runtime_platform=ecs.RuntimePlatform(cpu_architecture=ecs.CpuArchitecture.X86_64,
                                                 operating_system_family=ecs.OperatingSystemFamily.LINUX))
        engine_def.add_container(
            "engine", image=img("control-mujoco"), essential=True,
            command=["/opt/vla/bin/python", "-m", "robots_sim_control.mujoco_engine"],
            environment={"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region,
                         "DATA_BUCKET": data_bucket.bucket_name, "RUNS_TABLE": runs_table.table_name},
            logging=ecs.LogDrivers.aws_logs(stream_prefix="mujoco", log_group=run_logs))
        # the same engine on the control GPU capacity (one T4): a LeRobot model infers on the GPU and the cameras render
        # on it (EGL); MuJoCo simulates on the CPU. The control image's /opt/vla has CUDA PyTorch, LeRobot,
        # strands-robots and MuJoCo. API: a run of a model, or one that records a dataset, uses it unless
        # params.ENGINE_HOST=cpu.
        engine_gpu_def = ecs.Ec2TaskDefinition(self, "MujocoEngineGpuTask", family="robots-sim-mujoco-gpu",
                                               network_mode=ecs.NetworkMode.AWS_VPC, task_role=engine_role,
                                               execution_role=exec_role)
        engine_gpu_def.add_container(
            "engine", image=img("control"), essential=True, gpu_count=1, cpu=3584, memory_reservation_mib=8000,
            memory_limit_mib=14336, command=["/opt/vla/bin/python", "-m", "robots_sim_control.mujoco_engine"],
            environment={"AWS_REGION": self.region, "AWS_DEFAULT_REGION": self.region,
                         "DATA_BUCKET": data_bucket.bucket_name, "RUNS_TABLE": runs_table.table_name,
                         # the cameras render on the T4 (EGL): software rendering of two 480x640 cameras at a
                         # dataset's 30 fps took minutes per episode on Fargate
                         "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                         "NVIDIA_DRIVER_CAPABILITIES": "compute,utility,graphics"},
            logging=ecs.LogDrivers.aws_logs(stream_prefix="mujoco", log_group=run_logs))

        # ------------------------------------------------------------------ API wiring (platform reads the config at run time)
        fleet_config = {"cluster": self.cluster.cluster_arn, "taskDefinition": task_def.family,
                        "subnets": [s.subnet_id for s in vpc.private_subnets], "securityGroups": [task_sg.security_group_id],
                        "containers": ["init", "sim", "bridge", "runner"], "controlContainer": "control",
                        "controlFamilies": {k: v["taskDefinition"] for k, v in control_families.items()},
                        "controlAsgName": ctl_asg.auto_scaling_group_name, "instanceTypes": instance_types,
                        "maxInstances": max_instances, "imageTag": image_tag, "nvidiaDriver": NVIDIA_DRIVER_VERSION,
                        "asgName": asg.auto_scaling_group_name,
                        "isaacSim": ISAAC_SIM_IMAGE,
                        "liveView": {"viewerRoleArn": viewer_role.role_arn, "channels": channel_arns},
                        "logGroup": run_logs.log_group_name,
                        "dataset": {"cluster": self.cluster.cluster_arn, "taskDefinition": dataset_def.family,
                                    "subnets": [s.subnet_id for s in vpc.private_subnets],
                                    "securityGroups": [task_sg.security_group_id], "container": "dataset",
                                    "capacityProvider": "FARGATE", "logGroup": dataset_logs.log_group_name},
                        "mujoco": {"taskDefinition": engine_def.family, "container": "engine",
                                   "cpu": 2048, "memory": 8192, "vlaCpu": 8192, "vlaMemory": 16384,
                                   "gpuTaskDefinition": engine_gpu_def.family,
                                   "gpuCapacityProvider": ctl_capacity.capacity_provider_name,
                                   "subnets": [s.subnet_id for s in vpc.private_subnets],
                                   "securityGroups": [task_sg.security_group_id]}}
        ssm.StringParameter(self, "FleetConfig", parameter_name=FLEET_PARAM, string_value=self.to_json_string(fleet_config),
                            description="robots-sim fleet config, read by the platform API")
        api_role = platform.api_fn.role
        iam.Policy(self, "ApiRunsFleetPolicy", roles=[api_role], statements=[
            iam.PolicyStatement(actions=["ecs:RunTask"], resources=[
                f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{task_def.family}:*",
                f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{dataset_def.family}:*",
                f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{engine_def.family}:*",
                f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{engine_gpu_def.family}:*"],
                conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}),
            iam.PolicyStatement(actions=["ecs:TagResource"], resources=["*"],
                                conditions={"StringEquals": {"ecs:CreateAction": "RunTask"}}),
            iam.PolicyStatement(actions=["ecs:StopTask", "ecs:DescribeTasks", "ecs:ListTasks"], resources=["*"],
                                conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}),
            # the run page's launch timeline: which GPU instance type is being launched for a waiting run, whether a
            # launch failed (and why), which instance a run landed on. Auto Scaling's Describe* have no resource scope.
            iam.PolicyStatement(actions=["ecs:ListContainerInstances"], resources=[self.cluster.cluster_arn]),
            iam.PolicyStatement(actions=["ecs:DescribeContainerInstances"], resources=["*"],
                                conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}),
            iam.PolicyStatement(actions=["autoscaling:DescribeAutoScalingGroups", "autoscaling:DescribeScalingActivities"],
                                resources=["*"]),
            iam.PolicyStatement(actions=["iam:PassRole"], resources=[task_role.role_arn, exec_role.role_arn,
                                                                     dataset_role.role_arn, engine_role.role_arn]),
            iam.PolicyStatement(sid="LiveViewAssumeViewerRole", actions=["sts:AssumeRole"], resources=[viewer_role.role_arn]),
        ])
        # deleting a run deletes its tasks' log streams (API for finished runs, the watcher for runs that were running)
        iam.Policy(self, "RunDeletionLogsPolicy", roles=[api_role, platform.watcher_fn.role], statements=[
            iam.PolicyStatement(actions=["logs:DeleteLogStream"], resources=[
                f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:{run_logs.log_group_name}:log-stream:*"]),
        ])
        # the watcher purges a deleted run only once none of its tasks is alive any more, and stops a run's control
        # task when its simulation task stops (the runner normally does)
        iam.Policy(self, "WatcherTasksPolicy", roles=[platform.watcher_fn.role], statements=[
            iam.PolicyStatement(actions=["ecs:ListTasks", "ecs:DescribeTasks", "ecs:StopTask"], resources=["*"],
                                conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}),
            # it also starts runs: a run ECS could not place is launched again, and a finished training job's
            # evaluation run (training request ``evaluate``) is started when the job's event arrives
            iam.PolicyStatement(actions=["ecs:RunTask"], resources=[
                f"arn:{self.partition}:ecs:{self.region}:{self.account}:task-definition/{task_def.family}:*"],
                conditions={"ArnEquals": {"ecs:cluster": self.cluster.cluster_arn}}),
            iam.PolicyStatement(actions=["ecs:TagResource"], resources=["*"],
                                conditions={"StringEquals": {"ecs:CreateAction": "RunTask"}}),
            iam.PolicyStatement(actions=["iam:PassRole"], resources=[task_role.role_arn, exec_role.role_arn]),
        ])
        watcher = lambda_.Function.from_function_attributes(self, "Watcher", function_arn=platform.watcher_fn.function_arn,
                                                            same_environment=True)
        events.Rule(self, "OnRunTaskStopped", description="mark runs failed when their task stops without a verdict",
                    event_pattern=events.EventPattern(source=["aws.ecs"], detail_type=["ECS Task State Change"],
                                                      detail={"clusterArn": [self.cluster.cluster_arn], "lastStatus": ["STOPPED"]}),
                    targets=[targets.LambdaFunction(watcher)])

        CfnOutput(self, "ClusterName", value=self.cluster.cluster_name)
        CfnOutput(self, "GpuAmiId", value=ami_id, description=f"ECS GPU AMI with NVIDIA {NVIDIA_DRIVER_VERSION}")
        CfnOutput(self, "ImageBuildProject", value=self.build_project.project_name)
        CfnOutput(self, "Arm64ImageBuildProject", value=self.arm_build_project.project_name)
        CfnOutput(self, "AssetMirrorProject", value=self.mirror_project.project_name)
        CfnOutput(self, "InstanceTypes", value=", ".join(instance_types))
        CfnOutput(self, "LiveViewChannels", value=", ".join(live_slots))
        for n, r in self.repos.items():
            CfnOutput(self, f"Repo{_cid(n)}Uri", value=r.repository_uri)
