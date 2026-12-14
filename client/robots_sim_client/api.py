"""The HTTP client: sign-in, runs, suites, comparison.

Sign-in, in order:

1. ``ROBOTS_SIM_TOKEN``: a Cognito ID token.
2. ``ROBOTS_SIM_USER`` with ``ROBOTS_SIM_PASSWORD``, or ``ROBOTS_SIM_PASSWORD_PARAM`` (an SSM SecureString parameter):
   a named user, such as an AI Researcher's (design §8 and docs/autoresearch-integration-plan.md). It needs no AWS
   rights on the platform.
3. A throw-away Cognito user created with the caller's AWS credentials (``AWS_PROFILE``; deleted by ``Client.close``).

The ID token lasts an hour; the client signs in again before it expires. The API address and the user-pool client come
from ``ROBOTS_SIM_API_URL`` and ``ROBOTS_SIM_CLIENT_ID`` when set, otherwise from the platform stack's outputs.
"""
from __future__ import annotations

import json
import os
import secrets
import string
import time
import urllib.error
import urllib.request
from typing import Any, Callable

TERMINAL = ("succeeded", "failed", "cancelled")


class RsError(Exception):
    """An API call that did not succeed; ``code`` is the HTTP status."""

    def __init__(self, code: int, body: Any):
        super().__init__(f"HTTP {code}: {json.dumps(body, default=str)[:500]}")
        self.code, self.body = code, body


def _http(api: str, token: str | None, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    req = urllib.request.Request(api + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - our own API
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


class _ApiUploader:
    """``sources.push``'s uploader: the API's upload routes and S3's presigned PUTs."""

    def __init__(self, client: "Client"):
        self.client = client

    def begin(self, body: dict) -> dict:
        return self.client.post("/v1/components/uploads", body)

    def put(self, url: str, headers: dict[str, str], data: bytes) -> None:
        req = urllib.request.Request(url, data=data, method="PUT", headers=headers)
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 - a presigned S3 URL from our own API
            r.read()

    def complete(self, bundle: str) -> dict:
        return self.client.post(f"/v1/components/uploads/{bundle}/complete")


class Client:
    """``Client()`` signs in lazily. ``transport(method, path, body) -> (status, json)`` replaces the network (tests)."""

    def __init__(self, stack: str = "RobotsSimPlatform", region: str | None = None,
                 transport: Callable[[str, str, Any], tuple[int, Any]] | None = None):
        if region is None:
            import boto3  # lazy

            region = os.environ.get("ROBOTS_SIM_REGION") or boto3.Session().region_name
        self.stack, self.region = stack, region
        self._transport = transport
        self._out: dict[str, str] | None = None
        self._user: tuple[str, str] | None = None
        self._token = os.environ.get("ROBOTS_SIM_TOKEN")
        self._named = os.environ.get("ROBOTS_SIM_USER") if not self._token else None
        self._signed_in = 0.0

    # --- auth ---------------------------------------------------------------------------------------------------
    @property
    def outputs(self) -> dict[str, str]:
        if self._out is None:
            if os.environ.get("ROBOTS_SIM_API_URL"):
                self._out = {"ApiUrl": os.environ["ROBOTS_SIM_API_URL"].rstrip("/"),
                             "UserPoolClientId": os.environ.get("ROBOTS_SIM_CLIENT_ID", "")}
            else:
                import boto3
                stacks = boto3.client("cloudformation", region_name=self.region).describe_stacks(
                    StackName=self.stack)["Stacks"]
                self._out = {o["OutputKey"]: o["OutputValue"] for o in stacks[0]["Outputs"]}
        return self._out

    @property
    def user(self) -> str | None:
        """The named or throw-away user this client signs in as (None with a fixed token)."""
        return self._named or (self._user[0] if self._user else None)

    def _named_password(self) -> str:
        if os.environ.get("ROBOTS_SIM_PASSWORD"):
            return os.environ["ROBOTS_SIM_PASSWORD"]
        param = os.environ.get("ROBOTS_SIM_PASSWORD_PARAM")
        if not param:
            raise RsError(401, {"error": "ROBOTS_SIM_USER needs ROBOTS_SIM_PASSWORD or ROBOTS_SIM_PASSWORD_PARAM"})
        import boto3
        region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or self.region
        return boto3.client("ssm", region_name=region).get_parameter(Name=param, WithDecryption=True)["Parameter"]["Value"]

    def _sign_in(self) -> str:
        import boto3
        idp = boto3.client("cognito-idp", region_name=self.region)
        self._signed_in = time.time()
        if self._named:
            try:
                return idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=self.outputs["UserPoolClientId"],
                                         AuthParameters={"USERNAME": self._named, "PASSWORD": self._named_password()}
                                         )["AuthenticationResult"]["IdToken"]
            except idp.exceptions.NotAuthorizedException as e:      # a wrong password or a disabled user
                raise RsError(401, {"error": f"sign-in as {self._named} refused: {e}"}) from e
        if self._user is None:
            user = f"rs-{secrets.token_hex(4)}@example.invalid"
            pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
            idp.admin_create_user(UserPoolId=self.outputs["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                                  UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
            idp.admin_set_user_password(UserPoolId=self.outputs["UserPoolId"], Username=user, Password=pw, Permanent=True)
            self._user = (user, pw)
        user, pw = self._user
        return idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=self.outputs["UserPoolClientId"],
                                 AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]

    def close(self) -> None:
        if self._user is not None:
            import boto3
            boto3.client("cognito-idp", region_name=self.region).admin_delete_user(
                UserPoolId=self.outputs["UserPoolId"], Username=self._user[0])
            self._user = None

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # --- calls --------------------------------------------------------------------------------------------------
    def call(self, method: str, path: str, body: Any = None, *, ok: tuple[int, ...] = (200, 201, 202)) -> Any:
        if self._transport is not None:
            code, data = self._transport(method, path, body)
        else:
            if (self._user is not None or self._named) and time.time() - self._signed_in > 45 * 60:
                self._token = None                       # the id token lasts an hour
            if self._token is None:
                self._token = self._sign_in()
            code, data = _http(self.outputs["ApiUrl"], self._token, method, path, body)
            if code == 401 and (self._user is not None or self._named):     # an expired token: sign in once more
                self._token = self._sign_in()
                code, data = _http(self.outputs["ApiUrl"], self._token, method, path, body)
        if code not in ok:
            raise RsError(code, data)
        return data

    def get(self, path: str) -> Any:
        return self.call("GET", path)

    def post(self, path: str, body: Any = None) -> Any:
        return self.call("POST", path, body)

    # --- components ---------------------------------------------------------------------------------------------
    def push(self, source: str) -> dict:
        """Validate and upload a component folder (or ``git+url#path=dir@ref``) as a bundle; see sources.push."""
        from . import sources
        return sources.push(source, _ApiUploader(self))

    def component(self, source: str, params: dict | None = None) -> dict:
        """What a run's ``component`` field holds for a source: the pushed bundle and where it came from."""
        r = self.push(source)
        return {"bundle": r["bundle"], "git": r["git"], **({"params": params} if params else {})}

    # --- runs and suites ----------------------------------------------------------------------------------------
    def start_run(self, **body: Any) -> dict:
        return self.post("/v1/runs", body)

    def start_suite(self, **body: Any) -> dict:
        return self.post("/v1/suites", body)

    def run(self, run_id: str) -> dict:
        return self.get(f"/v1/runs/{run_id}")

    def suite(self, suite_id: str) -> dict:
        return self.get(f"/v1/suites/{suite_id}")

    def start_dataset(self, **body: Any) -> dict:
        """``POST /v1/datasets``: ``runs`` (ids), ``hub`` (owner/name) or ``mix`` ([{dataset, episodes?}]), ``name``,
        ``onlySuccess``, ``fps``."""
        return self.post("/v1/datasets", body)

    def dataset(self, dataset_id: str) -> dict:
        return self.get(f"/v1/datasets/{dataset_id}")

    def import_model(self, **body: Any) -> dict:
        """``POST /v1/models``: a LeRobot checkpoint from the Hub (``hub``, ``revision``, ``robot``, ``name``, ``task``)."""
        return self.post("/v1/models", body)

    def model_import(self, name: str) -> dict:
        return self.get(f"/v1/models/{name}")

    def start_training(self, **body: Any) -> dict:
        """``POST /v1/trainings``: ``recipe``, ``dataset`` (VLA recipes), ``modelName``, overrides (``steps``...)."""
        return self.post("/v1/trainings", body)

    def training(self, training_id: str) -> dict:
        return self.get(f"/v1/trainings/{training_id}")

    def recipes(self) -> list:
        return self.get("/v1/training/recipes")["items"]

    def wait_for(self, fetch: Callable[[], dict], *, done=("succeeded", "failed", "cancelled"), timeout_s: float = 6 * 3600,
                 poll_s: float = 60, on_update: Callable[[dict], None] | None = None) -> dict:
        """Poll ``fetch()`` until its ``status`` is terminal (a dataset or a training job)."""
        deadline = time.time() + timeout_s
        while True:
            d = fetch()
            if on_update:
                on_update(d)
            if d.get("status") in done:
                return d
            if time.time() > deadline:
                raise TimeoutError(f"still {d.get('status')} after {timeout_s:.0f} s")
            time.sleep(poll_s)

    def compare(self, a: str, b: str) -> dict:
        return self.get(f"/v1/compare?runs={a},{b}")

    def wait_suite(self, suite_id: str, *, timeout_s: float = 5400, poll_s: float = 30,
                   on_update: Callable[[dict], None] | None = None) -> dict:
        deadline = time.time() + timeout_s
        while True:
            s = self.suite(suite_id)
            if on_update:
                on_update(s)
            if s.get("status") == "done":
                return s
            if time.time() > deadline:
                raise TimeoutError(f"suite {suite_id} still running after {timeout_s:.0f} s")
            time.sleep(poll_s)

    def wait_run(self, run_id: str, *, timeout_s: float = 5400, poll_s: float = 30,
                 on_update: Callable[[dict], None] | None = None) -> dict:
        deadline = time.time() + timeout_s
        while True:
            r = self.run(run_id)
            if on_update:
                on_update(r)
            if r.get("status") in TERMINAL:
                return r
            if time.time() > deadline:
                raise TimeoutError(f"run {run_id} still running after {timeout_s:.0f} s")
            time.sleep(poll_s)


def parse_variant(spec: str) -> dict:
    """``robot[:model][@controller][+K=V,K=V][=label]``, the same grammar as run_compare.py."""
    own: dict = {}
    if "+" in spec:
        spec, _, rest = spec.partition("+")
        kv, label = rest, ""
        if rest.count("=") > rest.count(",") + 1:
            kv, _, label = rest.rpartition("=")
        for p in kv.split(","):
            k, _, v = p.partition("=")
            own[k] = v
        spec += f"={label}" if label else ""
    spec, _, label = spec.partition("=")
    spec, _, ctl = spec.partition("@")
    robot, _, model = spec.partition(":")
    v: dict = {"robot": robot}
    for k, val in (("model", model), ("controller", ctl), ("label", label)):
        if val:
            v[k] = val
    if own:
        v["params"] = own
    return v
