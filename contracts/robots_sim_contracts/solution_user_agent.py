"""Tag every AWS SDK call of the solution with its AWS Solution user-agent token.

The token (``AWSSOLUTION/<SOLUTION_ID>/<SOLUTION_VERSION>``) is defined once, in infrastructure/cdk/solution.py, and
reaches every runtime (Lambda, ECS containers, SageMaker jobs) as the environment variable ``USER_AGENT_STRING``.
Importing this module appends it, as its own space-delimited section, to the user agent of every botocore session
created afterwards, so it also covers clients that boto3 and the libraries make internally. Without the variable (unit
tests, a laptop) nothing changes.

Import it before any module that creates an AWS client, and keep the import even when a linter calls it unused:

    from robots_sim_contracts import solution_user_agent  # noqa: F401
"""
from __future__ import annotations

import os

ENV_VAR = "USER_AGENT_STRING"
_PATCHED = "_solution_user_agent_patched"


def install() -> None:
    """Patch ``botocore.session.Session`` once; a no-op without the variable or without botocore."""
    token = os.environ.get(ENV_VAR, "").strip()
    if not token:
        return
    try:
        import botocore.session
    except ImportError:
        return
    cls = botocore.session.Session
    if getattr(cls, _PATCHED, False):
        return
    original = cls.__init__

    def __init__(self, *args, **kwargs):  # noqa: N807
        original(self, *args, **kwargs)
        extra = self.user_agent_extra or ""
        if token not in extra.split():
            self.user_agent_extra = f"{extra} {token}".strip()

    cls.__init__ = __init__
    setattr(cls, _PATCHED, True)


def job_environment() -> dict[str, str]:
    """The variable to pass on to jobs this process starts (SageMaker training jobs), or nothing when unset."""
    token = os.environ.get(ENV_VAR, "").strip()
    return {ENV_VAR: token} if token else {}


install()
