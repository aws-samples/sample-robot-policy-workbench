"""Platform: sign-in (Cognito), run records (DynamoDB), data bucket (packages + artefacts), the HTTP API and the
web app (private S3 + CloudFront).

Access model
  * Accounts are created by an administrator (self sign-up disabled); there is no anonymous path to any data.
  * Every API route requires a Cognito JWT (HTTP API JWT authorizer); CORS is limited to the web app's origin.
  * The site bucket and the data bucket block all public access; the site is reachable only through CloudFront
    (Origin Access Control), artefacts only through short-lived presigned URLs handed out by the authenticated API.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_apigatewayv2 as apigw,
    aws_apigatewayv2_authorizers as authorizers,
    aws_apigatewayv2_integrations as integrations,
    aws_cloudfront as cloudfront,
    aws_cloudfront_origins as origins,
    aws_cognito as cognito,
    aws_dynamodb as dynamodb,
    aws_iam as iam,
    aws_lambda as lambda_,
    aws_logs as logs,
    aws_s3 as s3,
    aws_s3_deployment as s3deploy,
)
from constructs import Construct

REPO = Path(__file__).resolve().parents[3]
BUILD = Path(__file__).resolve().parents[1] / ".build"
FLEET_PARAM = "/robots-sim/fleet/config"   # written by the fleet stack
TRAINING_PARAM = "/robots-sim/training/config"   # written by the training stack (design §5.10)


def stage_api_bundle() -> Path:
    """The API Lambda bundle: the API package + the dependency-free contracts package (boto3 is in the runtime)."""
    out = BUILD / "api"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "tests")
    shutil.copytree(REPO / "api" / "robots_sim_api", out / "robots_sim_api", ignore=ignore)
    shutil.copytree(REPO / "contracts" / "robots_sim_contracts", out / "robots_sim_contracts", ignore=ignore)
    return out


class PlatformStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, retain_data: bool = True, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)
        removal = RemovalPolicy.RETAIN if retain_data else RemovalPolicy.DESTROY

        # ------------------------------------------------------------------ data
        self.data_bucket = s3.Bucket(
            self, "DataBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL, encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True, versioned=False, removal_policy=removal, auto_delete_objects=not retain_data,
            lifecycle_rules=[s3.LifecycleRule(prefix="runs/", expiration=Duration.days(180))],
        )
        self.runs_table = dynamodb.Table(
            self, "RunsTable",
            partition_key=dynamodb.Attribute(name="runId", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="itemId", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST, encryption=dynamodb.TableEncryption.AWS_MANAGED,
            point_in_time_recovery_specification=dynamodb.PointInTimeRecoverySpecification(point_in_time_recovery_enabled=True),
            removal_policy=removal,
        )

        # ------------------------------------------------------------------ sign-in
        # Plain usernames (any string, an email address included); email is an optional attribute used for recovery.
        # Cognito fixes the username scheme at pool creation, hence the "V2" logical id (the email-as-username pool
        # it replaced had no users).
        self.user_pool = cognito.UserPool(
            self, "UserPoolV2",
            self_sign_up_enabled=False,
            sign_in_aliases=cognito.SignInAliases(username=True),
            sign_in_case_sensitive=False,
            standard_attributes=cognito.StandardAttributes(email=cognito.StandardAttribute(required=False, mutable=True)),
            password_policy=cognito.PasswordPolicy(min_length=12, require_digits=True, require_lowercase=True,
                                                   require_uppercase=True, require_symbols=True,
                                                   temp_password_validity=Duration.days(3)),
            account_recovery=cognito.AccountRecovery.EMAIL_ONLY,
            mfa=cognito.Mfa.OPTIONAL, mfa_second_factor=cognito.MfaSecondFactor(sms=False, otp=True),
            removal_policy=removal,
        )
        self.user_pool_client = self.user_pool.add_client(
            "WebClient",
            auth_flows=cognito.AuthFlow(user_password=True, user_srp=True),
            prevent_user_existence_errors=True, generate_secret=False,
            id_token_validity=Duration.hours(1), access_token_validity=Duration.hours(1),
            refresh_token_validity=Duration.days(30),      # the app keeps the session in localStorage and renews it until this expires
        )

        # automated clients (an AI Researcher's user): may cancel, retry or delete only what they created (api/app.py)
        cognito.CfnUserPoolGroup(self, "AutomationGroup", user_pool_id=self.user_pool.user_pool_id,
                                 group_name="automation",
                                 description="Automated clients: may cancel, retry or delete only what they created")

        # ------------------------------------------------------------------ web app hosting (private bucket + CloudFront)
        site_bucket = s3.Bucket(self, "SiteBucket", block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                                encryption=s3.BucketEncryption.S3_MANAGED, enforce_ssl=True,
                                removal_policy=RemovalPolicy.DESTROY, auto_delete_objects=True)
        headers = cloudfront.ResponseHeadersPolicy(
            self, "SecurityHeaders",
            security_headers_behavior=cloudfront.ResponseSecurityHeadersBehavior(
                strict_transport_security=cloudfront.ResponseHeadersStrictTransportSecurity(
                    access_control_max_age=Duration.days(365), include_subdomains=True, override=True),
                content_type_options=cloudfront.ResponseHeadersContentTypeOptions(override=True),
                frame_options=cloudfront.ResponseHeadersFrameOptions(frame_option=cloudfront.HeadersFrameOption.DENY, override=True),
                referrer_policy=cloudfront.ResponseHeadersReferrerPolicy(
                    referrer_policy=cloudfront.HeadersReferrerPolicy.STRICT_ORIGIN_WHEN_CROSS_ORIGIN, override=True),
            ),
        )
        self.distribution = cloudfront.Distribution(
            self, "Site",
            default_root_object="index.html",
            default_behavior=cloudfront.BehaviorOptions(
                origin=origins.S3BucketOrigin.with_origin_access_control(site_bucket),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                response_headers_policy=headers,
                cache_policy=cloudfront.CachePolicy.CACHING_OPTIMIZED,
            ),
            price_class=cloudfront.PriceClass.PRICE_CLASS_100,
            comment="robots-sim web app",
        )
        origin = f"https://{self.distribution.distribution_domain_name}"
        # the browser loads presigned artefacts (video, images) straight from S3
        self.data_bucket.add_cors_rule(allowed_methods=[s3.HttpMethods.GET, s3.HttpMethods.HEAD], allowed_origins=[origin],
                                       allowed_headers=["*"], max_age=3000)

        # ------------------------------------------------------------------ API
        code = lambda_.Code.from_asset(str(stage_api_bundle()))
        env = {"RUNS_TABLE": self.runs_table.table_name, "DATA_BUCKET": self.data_bucket.bucket_name,
               "PACKAGES_BUCKET": self.data_bucket.bucket_name, "CATALOG_KEY": "packages/catalog.json",
               "ALLOWED_ORIGIN": origin}
        self.api_fn = lambda_.Function(
            self, "ApiFunction", runtime=lambda_.Runtime.PYTHON_3_12, architecture=lambda_.Architecture.ARM_64,
            handler="robots_sim_api.lambda_handler.handler", code=code, timeout=Duration.seconds(29), memory_size=512,
            environment=env,
            log_group=logs.LogGroup(self, "ApiLogs", retention=logs.RetentionDays.ONE_MONTH, removal_policy=RemovalPolicy.DESTROY),
        )
        self.runs_table.grant_read_write_data(self.api_fn)
        self.data_bucket.grant_read(self.api_fn, "packages/*")
        self.data_bucket.grant_read(self.api_fn, "sources/*")      # component bundles: validated when a run names one
        # component uploads through the API (components.py): the presigned PUTs, provenance, manifest, pending marker
        self.data_bucket.grant_put(self.api_fn, "sources/*")
        self.data_bucket.grant_delete(self.api_fn, "sources/*/_pending.json")
        self.data_bucket.grant_read(self.api_fn, "runs/*")
        self.data_bucket.grant_put(self.api_fn, "runs/*")
        self.data_bucket.grant_delete(self.api_fn, "runs/*")          # DELETE /v1/runs/{id}: the run's own prefix
        # LeRobot datasets (the fleet's converter job writes them): presigned downloads, DELETE /v1/datasets/{id}
        self.data_bucket.grant_read(self.api_fn, "datasets/*")
        self.data_bucket.grant_delete(self.api_fn, "datasets/*")
        # models imported from the Hub (the converter job mirrors them): DELETE /v1/models/{name}
        self.data_bucket.grant_read(self.api_fn, "models/hub/*")
        self.data_bucket.grant_delete(self.api_fn, "models/hub/*")
        # the fleet stack (deployed after this one) publishes its config here; the API reads it at run time
        self.api_fn.add_environment("FLEET_CONFIG_PARAM", FLEET_PARAM)
        # ... and the training stack its own (SageMaker role, image parameter, instance types); the training stack
        # grants the API what it needs to run training jobs (design §5.10)
        self.api_fn.add_environment("TRAINING_CONFIG_PARAM", TRAINING_PARAM)
        self.api_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:{self.partition}:ssm:{self.region}:{self.account}:parameter{FLEET_PARAM}"]))

        self.watcher_fn = lambda_.Function(
            self, "TaskStoppedWatcher", runtime=lambda_.Runtime.PYTHON_3_12, architecture=lambda_.Architecture.ARM_64,
            handler="robots_sim_api.watcher.on_task_stopped", code=code, timeout=Duration.seconds(30), memory_size=256,
            environment={"RUNS_TABLE": self.runs_table.table_name, "DATA_BUCKET": self.data_bucket.bucket_name,
                         "FLEET_CONFIG_PARAM": FLEET_PARAM, "TRAINING_CONFIG_PARAM": TRAINING_PARAM,
                         # registering a trained model reads the package catalog (design §5.10)
                         "PACKAGES_BUCKET": self.data_bucket.bucket_name, "CATALOG_KEY": "packages/catalog.json"},
            log_group=logs.LogGroup(self, "WatcherLogs", retention=logs.RetentionDays.ONE_MONTH, removal_policy=RemovalPolicy.DESTROY),
        )
        self.runs_table.grant_read_write_data(self.watcher_fn)
        self.data_bucket.grant_read(self.watcher_fn, "packages/catalog.json")
        # the watcher completes deletions of runs that were still running when deleted
        self.data_bucket.grant_read(self.watcher_fn, "runs/*")
        self.data_bucket.grant_delete(self.watcher_fn, "runs/*")
        self.data_bucket.grant_put(self.watcher_fn, "runs/*")            # the runs it starts (relaunch, evaluation)
        self.data_bucket.grant_read(self.watcher_fn, "datasets/*")       # ... and of datasets deleted while converting
        self.data_bucket.grant_delete(self.watcher_fn, "datasets/*")
        self.watcher_fn.add_to_role_policy(iam.PolicyStatement(
            actions=["ssm:GetParameter"],
            resources=[f"arn:{self.partition}:ssm:{self.region}:{self.account}:parameter{FLEET_PARAM}"]))

        http_api = apigw.HttpApi(
            self, "HttpApi",
            cors_preflight=apigw.CorsPreflightOptions(
                allow_origins=[origin], allow_headers=["Content-Type", "Authorization"],
                allow_methods=[apigw.CorsHttpMethod.GET, apigw.CorsHttpMethod.POST, apigw.CorsHttpMethod.DELETE,
                               apigw.CorsHttpMethod.OPTIONS],
                max_age=Duration.hours(1)),
            default_authorizer=authorizers.HttpUserPoolAuthorizer("CognitoAuthorizer", self.user_pool,
                                                                  user_pool_clients=[self.user_pool_client]),
        )
        integration = integrations.HttpLambdaIntegration("ApiIntegration", handler=self.api_fn)
        # explicit methods, not ANY: a CORS preflight (OPTIONS) carries no token and must reach API Gateway's own handler
        http_api.add_routes(path="/v1/{proxy+}", methods=[apigw.HttpMethod.GET, apigw.HttpMethod.POST, apigw.HttpMethod.DELETE],
                            integration=integration)
        stage = http_api.default_stage.node.default_child
        stage.default_route_settings = apigw.CfnStage.RouteSettingsProperty(throttling_burst_limit=50, throttling_rate_limit=20)
        self.api_url = http_api.api_endpoint

        # ------------------------------------------------------------------ site content + runtime config
        dist_dir = REPO / "web" / "dist"
        if not (dist_dir / "index.html").exists():
            raise RuntimeError("web/dist is missing: run `npm ci && npm run build` in web/ before `cdk deploy`")
        s3deploy.BucketDeployment(
            self, "SiteContent", destination_bucket=site_bucket, distribution=self.distribution, distribution_paths=["/*"],
            sources=[
                s3deploy.Source.asset(str(dist_dir), exclude=["config.json"]),
                s3deploy.Source.json_data("config.json", {"apiUrl": self.api_url, "region": self.region,
                                                          "userPoolId": self.user_pool.user_pool_id,
                                                          "userPoolClientId": self.user_pool_client.user_pool_client_id}),
            ],
            memory_limit=512,
        )

        CfnOutput(self, "WebAppUrl", value=origin)
        CfnOutput(self, "ApiUrl", value=self.api_url)
        CfnOutput(self, "UserPoolId", value=self.user_pool.user_pool_id)
        CfnOutput(self, "UserPoolClientId", value=self.user_pool_client.user_pool_client_id)
        CfnOutput(self, "DataBucketName", value=self.data_bucket.bucket_name)
        CfnOutput(self, "RunsTableName", value=self.runs_table.table_name)
