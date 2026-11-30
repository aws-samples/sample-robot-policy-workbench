"""AWS Solution identity (Valence ID SO0385) and the CDK pieces that stamp it into the deployment.

Three things carry it: the user-agent token every AWS SDK call sends (the ``USER_AGENT_STRING`` variable on every Lambda
function and ECS container, applied by ``UserAgentAspect``), the stack descriptions, and the SageMaker job environment
(set by the API from its own variable). Change the version here at each release.
"""
from __future__ import annotations

import aws_cdk as cdk
import jsii
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_lambda as lambda_
from constructs import IConstruct

SOLUTION_ID = "SO0385"
SOLUTION_VERSION = "v0.1.0"
SOLUTION_NAME = "Sample Robot Policy Workbench"
USER_AGENT = f"AWSSOLUTION/{SOLUTION_ID}/{SOLUTION_VERSION}"


def description(suffix: str = "", component: str = "") -> str:
    """``(SO0385) Name, v0.1.0``. Only the main deployment template has the bare ID; the others carry a suffix
    (``SO0385F``) so they are not counted as separate deployments."""
    name = f"{SOLUTION_NAME} {component}".strip()
    return f"({SOLUTION_ID}{suffix}) {name}, {SOLUTION_VERSION}"


@jsii.implements(cdk.IAspect)
class UserAgentAspect:
    """Sets USER_AGENT_STRING on every Lambda function and every ECS container in the app."""

    def visit(self, node: IConstruct) -> None:
        if isinstance(node, lambda_.Function):
            node.add_environment("USER_AGENT_STRING", USER_AGENT)
        elif isinstance(node, ecs.ContainerDefinition):
            node.add_environment("USER_AGENT_STRING", USER_AGENT)
