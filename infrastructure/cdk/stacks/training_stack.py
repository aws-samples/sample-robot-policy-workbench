"""Training: fine-tune policies on datasets as SageMaker training jobs (design §5.10).

After the patterns of aws-samples/sample-lerobot-policy-finetuning-on-sagemaker (whose trainer images/train vendors):

  * image        ECR robots-sim/train, built in-account by CodeBuild project robots-sim-train-image from the same source
                 zip as the fleet's images (infrastructure/scripts/build_images.sh, IMAGES=train). The build writes the
                 digest-pinned URI to SSM /robots-sim/training/image; every job pins the image by that digest.
  * role         the SageMaker execution role every job runs under: reads datasets/, training/ and sources/, writes training/
                 only (checkpoints, outputs, staged base weights), pulls the image, writes its logs. No managed policy.
                 Trusted by SageMaker only for this account's resources in this region.
  * config       SSM /robots-sim/training/config: role, bucket, image parameter, instance types. The API and the
                 watcher read it at run time (no deploy-time reference from the platform to this stack).
  * events       "SageMaker Training Job State Change" for robots-sim jobs (rs-*) -> the platform's watcher Lambda,
                 which moves a training job on to its next stage or registers its model.
  * API wiring   the API and the watcher may create, describe and stop rs-* training jobs, pass the role, read and
                 write training/ and read the image parameter.

Jobs run with network isolation, except the CPU staging job that copies base weights from the Hugging Face Hub.
"""
from __future__ import annotations

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_codebuild as codebuild,
    aws_ecr as ecr,
    aws_events as events,
    aws_events_targets as targets,
    aws_iam as iam,
    aws_logs as logs,
    aws_ssm as ssm,
)
from constructs import Construct

DLC_ACCOUNT = "763104351884"            # AWS Deep Learning Containers: the FROM image of images/train/Dockerfile
TRAINING_PARAM = "/robots-sim/training/config"
REGIONAL_ROLE_PREFIX = "RobotsSimTrainingRegional-"      # the SageMaker role of a GPU region (infrastructure/scripts/add_region.py)
IMAGE_PARAM = "/robots-sim/training/image"
RL_IMAGE_PARAM = "/robots-sim/training/rl-image"   # Isaac Lab RL image (design §5.11), digest-pinned
SIMVLA_IMAGE_PARAM = "/robots-sim/training/simvla-image"   # SimVLA trainer + policy server (design §5.9/§5.10)
SIMVLA_REPO = "robots-sim/simvla"                          # also pulled by the fleet's policy-server task
ISAACLAB_TAG, ISAACLAB_COMMIT = "v3.0.0", "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4"
JOB_PREFIX = "rs-"                      # robots_sim_contracts.training.job_name
DEFAULT_INSTANCE_TYPES = ["ml.g7e.2xlarge", "ml.g7e.4xlarge", "ml.g7e.8xlarge", "ml.g6e.4xlarge", "ml.g6e.2xlarge", "ml.g6e.xlarge",
                          "ml.g5.4xlarge", "ml.g6.4xlarge", "ml.g7e.12xlarge", "ml.g6.12xlarge", "ml.g5.12xlarge"]   # the last three: multi-GPU RL
# 1 and 4 GPUs of one type for the scaling demo (D3): ml.g6.4xlarge / ml.g6.12xlarge (L4), ml.g5.4xlarge / ml.g5.12xlarge (A10G)
# SageMaker training does not offer every family in every region (checked with Service Quotas)


class TrainingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, platform, instance_types: list[str] | None = None,
                 gpu_regions: list[str] | None = None, not_offered: tuple[str, ...] = (), **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        bucket, table = platform.data_bucket, platform.runs_table
        region, account, partition = self.region, self.account, self.partition
        jobs_arn = f"arn:{partition}:sagemaker:{region}:{account}:training-job/{JOB_PREFIX}*"
        # GPU regions besides this one (infrastructure/scripts/add_region.py sets a region up: bucket, role, image replicas, config)
        gpu_regions = [r for r in (gpu_regions or []) if r != region]
        regional_jobs = [f"arn:{partition}:sagemaker:{r}:{account}:training-job/{JOB_PREFIX}*" for r in gpu_regions]
        regional_roles = [f"arn:{partition}:iam::{account}:role/{REGIONAL_ROLE_PREFIX}{r}" for r in gpu_regions]
        regional_params = [f"arn:{partition}:ssm:{r}:{account}:parameter{p}" for r in gpu_regions
                           for p in (TRAINING_PARAM, IMAGE_PARAM, RL_IMAGE_PARAM, SIMVLA_IMAGE_PARAM)]
        regional_logs = [f"arn:{partition}:logs:{r}:{account}:log-group:/aws/sagemaker/TrainingJobs{sfx}" for r in gpu_regions
                         for sfx in ("", ":*")]

        # ------------------------------------------------------------------ image: ECR + in-account CodeBuild
        repo = ecr.Repository(self, "TrainRepo", repository_name="robots-sim/train", image_scan_on_push=True,
                              removal_policy=RemovalPolicy.DESTROY, empty_on_delete=True,
                              lifecycle_rules=[ecr.LifecycleRule(description="keep the last 5 images", max_image_count=5)])
        build_logs = logs.LogGroup(self, "TrainImageBuildLogs", retention=logs.RetentionDays.ONE_MONTH,
                                   removal_policy=RemovalPolicy.DESTROY)
        build = codebuild.Project(
            self, "TrainImageBuild", project_name="robots-sim-train-image",
            description="Build robots-sim/train (LeRobot 0.6.1 trainer on the SageMaker PyTorch DLC) and publish its digest",
            source=codebuild.Source.s3(bucket=bucket, path="builds/source.zip"),
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                                                   compute_type=codebuild.ComputeType.LARGE, privileged=True),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=build_logs)),
            environment_variables={k: codebuild.BuildEnvironmentVariable(value=v) for k, v in {
                "REPO_URI": repo.repository_uri, "REPO_NAME": repo.repository_name, "DLC_ACCOUNT": DLC_ACCOUNT,
                "IMAGE_PARAM": IMAGE_PARAM, "LOCK_MODE": "enforce"}.items()},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {"commands": [
                        'aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${REPO_URI%%/*}"',
                        'aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$DLC_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"',
                        # the pinned DLC digest must be published in this region's registry: fail readably otherwise
                        'DLC_REF=$(grep -m1 -E "^FROM " images/train/Dockerfile | sed -E "s#^FROM +[^/]+/##")',
                        'docker manifest inspect "$DLC_ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/$DLC_REF" > /dev/null '
                        '|| { echo "FATAL: $DLC_REF is not published in $AWS_REGION (images/train/Dockerfile FROM)"; exit 1; }',
                        "df -h /",
                    ]},
                    "build": {"commands": [
                        "SRC_HASH=$(cat SOURCE_HASH 2>/dev/null || echo manual)",
                        "docker pull -q $REPO_URI:latest || true",
                        "docker build --cache-from $REPO_URI:latest --build-arg DLC_REGION=$AWS_REGION --build-arg LOCK_MODE=$LOCK_MODE "
                        "-t $REPO_URI:latest -t $REPO_URI:$SRC_HASH -f images/train/Dockerfile .",
                    ]},
                    "post_build": {"commands": [
                        'if [ "$CODEBUILD_BUILD_SUCCEEDING" != "1" ]; then echo "build failed: nothing pushed"; exit 1; fi',
                        "docker push -q $REPO_URI:latest && docker push -q $REPO_URI:$SRC_HASH",
                        'DIGEST=$(aws ecr describe-images --repository-name "$REPO_NAME" --image-ids imageTag=latest '
                        '--query "imageDetails[0].imageDigest" --output text)',
                        'aws ssm put-parameter --name "$IMAGE_PARAM" --type String --overwrite --value "$REPO_URI@$DIGEST"',
                        'echo "published $REPO_URI@$DIGEST to $IMAGE_PARAM"',
                    ]},
                },
            }),
        )
        repo.grant_pull_push(build)
        build.add_to_role_policy(iam.PolicyStatement(actions=["ecr:DescribeImages"], resources=[repo.repository_arn]))
        build.add_to_role_policy(iam.PolicyStatement(
            sid="DlcBaseImagePull",
            actions=["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
            resources=[f"arn:{partition}:ecr:{region}:{DLC_ACCOUNT}:repository/*"]))
        build.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter"], resources=[f"arn:{partition}:ssm:{region}:{account}:parameter{IMAGE_PARAM}"]))
        bucket.grant_read(build, "builds/*")

        # ------------------------------------------------------------------ RL image: Isaac Lab on Isaac Sim
        rl_repo = ecr.Repository(self, "RlRepo", repository_name="robots-sim/rl", image_scan_on_push=True,
                                 removal_policy=RemovalPolicy.DESTROY, empty_on_delete=True,
                                 lifecycle_rules=[
                                     # the cached Isaac Lab base (base-<commit>): a rule of its own, so the image count
                                     # rule below never expires it (an image a higher-priority rule matches is exempt)
                                     ecr.LifecycleRule(rule_priority=1, description="keep the newest 2 Isaac Lab bases",
                                                       tag_prefix_list=["base-"], max_image_count=2),
                                     ecr.LifecycleRule(rule_priority=2, description="keep the mirrored ffmpeg",
                                                       tag_prefix_list=["ffmpeg-"], max_image_count=1),
                                     ecr.LifecycleRule(rule_priority=3, description="keep the last 3 images",
                                                       max_image_count=3)])
        rl_logs = logs.LogGroup(self, "RlImageBuildLogs", retention=logs.RetentionDays.ONE_MONTH,
                                removal_policy=RemovalPolicy.DESTROY)
        rl_build = codebuild.Project(
            self, "RlImageBuild", project_name="robots-sim-rl-image",
            description="Build robots-sim/rl: Isaac Lab (pinned commit) on nvcr.io/nvidia/isaac-sim, plus the job driver",
            source=codebuild.Source.s3(bucket=bucket, path="builds/source.zip"),
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                                                   compute_type=codebuild.ComputeType.LARGE, privileged=True),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=rl_logs)),
            environment_variables={k: codebuild.BuildEnvironmentVariable(value=v) for k, v in {
                "REPO_URI": rl_repo.repository_uri, "REPO_NAME": rl_repo.repository_name,
                "IMAGE_PARAM": RL_IMAGE_PARAM, "ISAACLAB_TAG": ISAACLAB_TAG, "ISAACLAB_COMMIT": ISAACLAB_COMMIT,
                "ISAACSIM_VERSION": "6.2.0", "DOCKER_BUILDKIT": "1"}.items()},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {"commands": [
                        'aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${REPO_URI%%/*}"',
                        "df -h /",
                        # Isaac Lab at the pinned commit (the tag is only informational)
                        "git clone -q --branch $ISAACLAB_TAG https://github.com/isaac-sim/IsaacLab.git /tmp/IsaacLab",
                        '[ "$(git -C /tmp/IsaacLab rev-parse HEAD)" = "$ISAACLAB_COMMIT" ] '
                        '|| { echo "FATAL: $ISAACLAB_TAG is not $ISAACLAB_COMMIT"; exit 1; }',
                        # its apt sources on the in-region EC2 Ubuntu mirror (faster; the main mirrors can time out)
                        'python3 images/rl/apt_regional_mirror.py /tmp/IsaacLab/docker/Dockerfile.base "$AWS_REGION"',
                    ]},
                    "build": {"commands": [
                        "SRC_HASH=$(cat SOURCE_HASH 2>/dev/null || echo manual)",
                        # 1. Isaac Lab's own base image (Isaac Sim + the Isaac Lab venv); RL libraries only. Built once
                        # per Isaac Lab commit and kept in the repository as base-<commit> (about 20 of a build's 25 min)
                        'BASE="$REPO_URI:base-$ISAACLAB_COMMIT"',
                        'if docker pull -q "$BASE"; then docker tag "$BASE" isaaclab-base:local; else '
                        "cd /tmp/IsaacLab && docker build -f docker/Dockerfile.base "
                        "--build-arg ISAACSIM_VERSION_ARG=$ISAACSIM_VERSION --build-arg ISAACSIM_ROOT_PATH_ARG=/isaac-sim "
                        "--build-arg ISAACLAB_PATH_ARG=/workspace/isaaclab --build-arg DOCKER_USER_HOME_ARG=/root "
                        "--build-arg IMAGE_EXTRAS='--extra rsl-rl --extra skrl' -t isaaclab-base:local . && cd - "
                        '&& docker tag isaaclab-base:local "$BASE" && docker push -q "$BASE"; fi',
                        # 2. the static ffmpeg of images/rl/Dockerfile, mirrored once into ECR (Docker Hub rate-limits CodeBuild)
                        'FFSRC=$(sed -n "s/^ARG FFMPEG_IMAGE=//p" images/rl/Dockerfile)',
                        'FF="$REPO_URI:ffmpeg-$(echo "$FFSRC" | sed "s/.*://; s/@.*//")"',
                        'if ! docker pull -q "$FF"; then for i in 1 2 3 4 5; do docker pull -q "$FFSRC" && break || sleep 60; done '
                        '&& docker tag "$FFSRC" "$FF" && docker push -q "$FF"; fi',
                        # 3. the job driver on top
                        "docker build --build-arg BASE_IMAGE=isaaclab-base:local --build-arg FFMPEG_IMAGE=$FF "
                        "-t $REPO_URI:latest -t $REPO_URI:$SRC_HASH -f images/rl/Dockerfile .",
                    ]},
                    "post_build": {"commands": [
                        'if [ "$CODEBUILD_BUILD_SUCCEEDING" != "1" ]; then echo "build failed: nothing pushed"; exit 1; fi',
                        "docker push -q $REPO_URI:latest && docker push -q $REPO_URI:$SRC_HASH",
                        'DIGEST=$(aws ecr describe-images --repository-name "$REPO_NAME" --image-ids imageTag=latest '
                        '--query "imageDetails[0].imageDigest" --output text)',
                        'aws ssm put-parameter --name "$IMAGE_PARAM" --type String --overwrite --value "$REPO_URI@$DIGEST"',
                        'echo "published $REPO_URI@$DIGEST to $IMAGE_PARAM"',
                    ]},
                },
            }),
        )
        rl_repo.grant_pull_push(rl_build)
        rl_build.add_to_role_policy(iam.PolicyStatement(actions=["ecr:DescribeImages"], resources=[rl_repo.repository_arn]))
        rl_build.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter"], resources=[f"arn:{partition}:ssm:{region}:{account}:parameter{RL_IMAGE_PARAM}"]))
        bucket.grant_read(rl_build, "builds/*")

        # ------------------------------------------------------------------ SimVLA image: trainer and policy server
        # FROM the robots-sim/train image's published digest (the CUDA and PyTorch stack in use), plus SimVLA at a
        # pinned commit and its backbone; the build runs the adapter's self-test (images/simvla/Dockerfile)
        simvla_repo = ecr.Repository(self, "SimvlaRepo", repository_name=SIMVLA_REPO, image_scan_on_push=True,
                                     removal_policy=RemovalPolicy.DESTROY, empty_on_delete=True,
                                     lifecycle_rules=[ecr.LifecycleRule(description="keep the last 3 images",
                                                                        max_image_count=3)])
        simvla_build = codebuild.Project(
            self, "SimvlaImageBuild", project_name="robots-sim-simvla-image",
            description="Build robots-sim/simvla (SimVLA, pinned, on robots-sim/train) and publish its digest",
            source=codebuild.Source.s3(bucket=bucket, path="builds/source.zip"),
            environment=codebuild.BuildEnvironment(build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                                                   compute_type=codebuild.ComputeType.LARGE, privileged=True),
            timeout=Duration.hours(2),
            logging=codebuild.LoggingOptions(cloud_watch=codebuild.CloudWatchLoggingOptions(log_group=build_logs)),
            environment_variables={k: codebuild.BuildEnvironmentVariable(value=v) for k, v in {
                "REPO_URI": simvla_repo.repository_uri, "REPO_NAME": simvla_repo.repository_name,
                "IMAGE_PARAM": SIMVLA_IMAGE_PARAM, "TRAIN_IMAGE_PARAM": IMAGE_PARAM}.items()},
            build_spec=codebuild.BuildSpec.from_object({
                "version": "0.2",
                "phases": {
                    "pre_build": {"commands": [
                        'aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${REPO_URI%%/*}"',
                        'BASE=$(aws ssm get-parameter --name "$TRAIN_IMAGE_PARAM" --query Parameter.Value --output text)',
                        'echo "base: $BASE"; docker pull -q "$BASE"', "df -h /",
                    ]},
                    "build": {"commands": [
                        "SRC_HASH=$(cat SOURCE_HASH 2>/dev/null || echo manual)",
                        "docker pull -q $REPO_URI:latest || true",
                        'docker build --cache-from $REPO_URI:latest --build-arg BASE_IMAGE="$BASE" '
                        "-t $REPO_URI:latest -t $REPO_URI:$SRC_HASH -f images/simvla/Dockerfile .",
                    ]},
                    "post_build": {"commands": [
                        'if [ "$CODEBUILD_BUILD_SUCCEEDING" != "1" ]; then echo "build failed: nothing pushed"; exit 1; fi',
                        "docker push -q $REPO_URI:latest && docker push -q $REPO_URI:$SRC_HASH",
                        'DIGEST=$(aws ecr describe-images --repository-name "$REPO_NAME" --image-ids imageTag=latest '
                        '--query "imageDetails[0].imageDigest" --output text)',
                        'aws ssm put-parameter --name "$IMAGE_PARAM" --type String --overwrite --value "$REPO_URI@$DIGEST"',
                        'echo "published $REPO_URI@$DIGEST to $IMAGE_PARAM"',
                    ]},
                },
            }),
        )
        simvla_repo.grant_pull_push(simvla_build)
        repo.grant_pull(simvla_build)
        simvla_build.add_to_role_policy(iam.PolicyStatement(actions=["ecr:DescribeImages"],
                                                            resources=[simvla_repo.repository_arn]))
        simvla_build.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:PutParameter", "ssm:GetParameter"],
            resources=[f"arn:{partition}:ssm:{region}:{account}:parameter{SIMVLA_IMAGE_PARAM}",
                       f"arn:{partition}:ssm:{region}:{account}:parameter{IMAGE_PARAM}"]))
        bucket.grant_read(simvla_build, "builds/*")

        # ------------------------------------------------------------------ SageMaker execution role
        role = iam.Role(self, "SageMakerExecutionRole", assumed_by=iam.ServicePrincipal(
            "sagemaker.amazonaws.com",
            conditions={"StringEquals": {"aws:SourceAccount": account},
                        "ArnLike": {"aws:SourceArn": f"arn:{partition}:sagemaker:{region}:{account}:*"}}),
            description="robots-sim training jobs: datasets in, training/ out")
        bucket.grant_read(role, "datasets/*")
        # RL expert jobs (design §5.11): read the robot package (its cameras), write the recorded demonstrations
        bucket.grant_read(role, "packages/robots/*")
        # the scene and task packages robots-sim's own Isaac Lab tasks read (design §5.11)
        bucket.grant_read(role, "packages/scenes/*")
        bucket.grant_read(role, "packages/tasks/*")
        bucket.grant_put(role, "datasets/*/dataset/*")
        bucket.grant_read(role, "training/*")            # restored checkpoints (Spot), the staged hub channel, initFrom
        bucket.grant_read(role, "packages/models/*")     # initFrom: a catalog model's checkpoint (its init channel)
        bucket.grant_read(role, "models/hub/*")          # initFrom: a model imported from the Hub
        bucket.grant_read(role, "sources/*")             # a recipe component's bundle (its code channel)
        bucket.grant_read(role, "cache/deps/*")
        bucket.grant_put(role, "training/*")
        bucket.grant_delete(role, "training/*")          # the checkpoint sync mirrors pruned checkpoints
        # the dev bench (infrastructure/scripts/dev_job.py): scripts read from dev/<run>/code/, results written to dev/<run>/out/
        bucket.grant_read(role, "dev/*")
        bucket.grant_put(role, "dev/*")
        role.add_to_policy(iam.PolicyStatement(actions=["s3:ListBucket"], resources=[bucket.bucket_arn],
                                               conditions={"StringLike": {"s3:prefix": ["datasets/*", "training/*", "sources/*",
                                                                                        "dev/*"]}}))
        # a dev-bench job started with --remote-debug (RemoteDebugConfig): Session Manager's channels into the container
        role.add_to_policy(iam.PolicyStatement(
            sid="RemoteDebugSessions",
            actions=["ssmmessages:CreateControlChannel", "ssmmessages:CreateDataChannel", "ssmmessages:OpenControlChannel",
                     "ssmmessages:OpenDataChannel"], resources=["*"]))
        repo.grant_pull(role)
        rl_repo.grant_pull(role)
        simvla_repo.grant_pull(role)
        role.add_to_policy(iam.PolicyStatement(
            sid="TrainingJobLogs",
            actions=["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
            resources=[f"arn:{partition}:logs:{region}:{account}:log-group:/aws/sagemaker/*"]))
        role.add_to_policy(iam.PolicyStatement(
            sid="TrainingJobMetrics", actions=["cloudwatch:PutMetricData"], resources=["*"],
            conditions={"StringEquals": {"cloudwatch:namespace": "/aws/sagemaker/TrainingJobs"}}))

        # ------------------------------------------------------------------ config for the API (read at run time)
        config = {"roleArn": role.role_arn, "bucket": bucket.bucket_name, "imageParam": IMAGE_PARAM,
                  "rlImageParam": RL_IMAGE_PARAM, "simvlaImageParam": SIMVLA_IMAGE_PARAM, "repository": repo.repository_uri, "instanceTypes": instance_types or [
                      t for t in DEFAULT_INSTANCE_TYPES if not t.startswith(not_offered)],
                  "volumeGb": 100, "logGroup": "/aws/sagemaker/TrainingJobs", "regions": gpu_regions}
        ssm.StringParameter(self, "TrainingConfig", parameter_name=TRAINING_PARAM,
                            string_value=self.to_json_string(config), description="robots-sim training config, read by the API")

        # ------------------------------------------------------------------ API + watcher: run the jobs
        statements = [
            iam.PolicyStatement(sid="TrainingJobs", resources=[jobs_arn, *regional_jobs],
                                actions=["sagemaker:CreateTrainingJob", "sagemaker:DescribeTrainingJob",
                                         "sagemaker:StopTrainingJob", "sagemaker:AddTags"]),
            iam.PolicyStatement(sid="PassTrainingRole", actions=["iam:PassRole"], resources=[role.role_arn, *regional_roles],
                                conditions={"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}),
            iam.PolicyStatement(sid="TrainingParams", actions=["ssm:GetParameter"], resources=[
                f"arn:{partition}:ssm:{region}:{account}:parameter{TRAINING_PARAM}",
                f"arn:{partition}:ssm:{region}:{account}:parameter{IMAGE_PARAM}",
                f"arn:{partition}:ssm:{region}:{account}:parameter{RL_IMAGE_PARAM}",
                f"arn:{partition}:ssm:{region}:{account}:parameter{SIMVLA_IMAGE_PARAM}", *regional_params]),
            iam.PolicyStatement(sid="TrainingObjects", actions=["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                                resources=[bucket.arn_for_objects("training/*")]),
            # observability (training_monitor.py): checkpoints and evaluations listed, the job's log and host metrics
            iam.PolicyStatement(sid="ListTrainingObjects", actions=["s3:ListBucket"], resources=[bucket.bucket_arn],
                                conditions={"StringLike": {"s3:prefix": ["training/*"]}}),
            iam.PolicyStatement(sid="TrainingJobLogsRead",
                                actions=["logs:FilterLogEvents", "logs:GetLogEvents", "logs:DescribeLogStreams"],
                                resources=[f"arn:{partition}:logs:{region}:{account}:log-group:/aws/sagemaker/TrainingJobs",
                                           f"arn:{partition}:logs:{region}:{account}:log-group:/aws/sagemaker/TrainingJobs:*", *regional_logs]),
            iam.PolicyStatement(sid="TrainingHostMetrics", actions=["cloudwatch:GetMetricData"], resources=["*"]),
        ]
        iam.Policy(self, "ApiTrainingPolicy", roles=[platform.api_fn.role, platform.watcher_fn.role], statements=statements)

        rule = events.Rule(self, "TrainingJobStateChange", description="robots-sim training job state changes -> watcher",
                           event_pattern=events.EventPattern(
                               source=["aws.sagemaker"], detail_type=["SageMaker Training Job State Change"],
                               detail={"TrainingJobName": [{"prefix": JOB_PREFIX}]}))
        rule.add_target(targets.LambdaFunction(platform.watcher_fn, retry_attempts=4))

        CfnOutput(self, "TrainRepositoryUri", value=repo.repository_uri)
        CfnOutput(self, "TrainImageBuildProject", value=build.project_name)
        CfnOutput(self, "RlRepositoryUri", value=rl_repo.repository_uri)
        CfnOutput(self, "RlImageBuildProject", value=rl_build.project_name)
        CfnOutput(self, "SimvlaImageBuildProject", value=simvla_build.project_name)
        CfnOutput(self, "SageMakerRoleArn", value=role.role_arn)
        CfnOutput(self, "TrainingConfigParam", value=TRAINING_PARAM)
        self.config = config
